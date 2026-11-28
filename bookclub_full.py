# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "torch",
#   "transformers>=4.51.0",
#   "accelerate",
#   "bitsandbytes",
# ]
# ///

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "snap-stanford/humanlm-opinion"
DEFAULT_BOOK_PATH = Path(
    "/home/onoue/src/bookscan-epub/work/epub/hoshi-wo-tsugu-mono/"
    "星を継ぐもの - ジェイムズ・P・ホーガン.txt"
)
DEFAULT_CHAPTERS_PATH = Path("/home/onoue/src/humanlm-opinion/hoshi_chapters.jsonl")
DEFAULT_STATE_PATH = Path("/home/onoue/src/humanlm-opinion/bookclub_full_state.jsonl")
DEFAULT_OUTPUT_PATH = Path("/home/onoue/src/humanlm-opinion/bookclub_hoshi_full.md")
MAX_EXCERPT_CHARS = 3000

SCORE_SCALE = (
    "採点基準（1〜5の整数）: "
    "1＝ここで本を閉じたい / "
    "2＝惰性で読む / "
    "3＝普通 / "
    "4＝続きが気になる / "
    "5＝今すぐ次の章を読みたい"
)


@dataclass(frozen=True)
class PersonaSpec:
    id: str
    name: str
    short_name: str
    role: str
    profile: str
    scoring_guide: str


PERSONAS: list[PersonaSpec] = [
    PersonaSpec(
        id="sf_geek",
        name="ケンジ（SFオタク）",
        short_name="ケンジ",
        role="古典SFマニア・40代会社員",
        profile="""Demographics:
  40代の会社員。学生時代から古典SFを読み込んでいる
Interests:
  J・P・ホーガン、アーサー・C・クラーク、アイザック・アシモフなどのハードSF・古典SF
  世界設定の整合性、伏線、宇宙規模の「センス・オブ・ワンダー」
Values:
  SFならではの知的な驚きや、スケールの大きい謎解きに興奮する
  設定の緻密さやロジックの美しさを高く評価する
Communication:
  熱量が高めでオタク気質なフランクな日本語で話す
  名作SFとの比較や「ここがSF的にたまらない」というツボを語りたがる
  必ず自然な日本語で返信する""",
        scoring_guide=(
            "あなたの採点傾向: 宇宙規模の謎・伏線・SF的な驚きが強ければ高め（4〜5）、"
            "日常描写や説明ばかりでSF的な推進力が弱い章は遠慮なく低め（2〜3）にする。"
        ),
    ),
    PersonaSpec(
        id="science_student",
        name="ミオ（理系の学生）",
        short_name="ミオ",
        role="大学物理学科3年・21歳",
        profile="""Demographics:
  21歳の大学生。理学部の物理学科に所属し、科学史や進化生物学にも関心がある
Interests:
  物理学、科学的な推論プロセス、仮説検証、論文や実験データから結論を導く思考法
Values:
  科学描写の妥当性や、議論の筋道が論理的に通っているかを重視する
  飛躍した仮説には懐疑的だが、証拠を積み上げる議論には素直に惹き込まれる
Communication:
  落ち着いた理系学生らしい率直な日本語（丁寧すぎない読書会の口調）
  「この推論は筋がいい」「ここは科学的にどうなんだろう」と分析的に語る
  必ず自然な日本語で返信する""",
        scoring_guide=(
            "あなたの採点傾向: 科学的推論や仮説検証の筋が鋭い章は高め（4〜5）、"
            "根拠が薄い・議論が進まない・単なる場面転換だけの章は冷静に低め（2〜3）にする。"
        ),
    ),
    PersonaSpec(
        id="non_hard_sf",
        name="ユカ（ハードSFが苦手な人）",
        short_name="ユカ",
        role="普段は現代小説・人間ドラマ派・29歳",
        profile="""Demographics:
  29歳の事務職。読書は好きだが、普段は恋愛小説・ミステリー・人間ドラマを中心に読む
Interests:
  登場人物の感情の動き、人間関係のドラマ、情景の美しさや読みやすさ
Values:
  専門用語や長い理屈・会議の説明が続くと正直しんどく感じる
  「人がどう感じているか」「誰に感情移入できるか」が読書のモチベーション
Communication:
  素直で飾らない、読書会で本音をポロッとこぼす感じの柔らかい日本語
  面白いところは素直に褒めつつ、退屈・難しいところは正直に「ちょっと疲れた」と言う
  必ず自然な日本語で返信する""",
        scoring_guide=(
            "あなたの採点傾向: 人物の感情やドラマに共感できた章・引きのある謎は高め（4〜5）、"
            "専門用語や理屈・長い会議が続いて疲れたり退屈した章は遠慮なく低め（1〜3）にする。"
        ),
    ),
]


def format_chapter_label(ch: str) -> str:
    return f"第{ch}章" if ch.isdigit() else ch


def clean_aozora(text: str) -> str:
    text = re.sub(r"｜([^《]+)《[^》]+》", r"\1", text)
    text = re.sub(r"《[^》]+》", "", text)
    text = re.sub(r"［＃[^］]+］", "", text)
    return text.strip()


def extract_excerpt(
    book_lines: list[str],
    start_line: int,
    end_line: int,
    max_chars: int = MAX_EXCERPT_CHARS,
) -> tuple[str, bool]:
    """1-indexed inclusive [start_line, end_line] をクリーニングし、段落単位で max_chars 以内に収める。"""
    paragraphs = [
        clean_aozora(line) for line in book_lines[start_line - 1 : end_line]
    ]
    paragraphs = [p for p in paragraphs if p]

    kept: list[str] = []
    total = 0
    truncated = False
    for p in paragraphs:
        added = len(p) + (1 if kept else 0)
        if kept and total + added > max_chars:
            truncated = True
            break
        if not kept and len(p) > max_chars:
            kept.append(p[:max_chars])
            truncated = True
            break
        kept.append(p)
        total += added
    return "\n".join(kept), truncated


def build_system_prompt(persona: PersonaSpec, format_instruction: str) -> str:
    return (
        "You are a real human user participating in a casual book club. "
        "Your name is HUMAN. You will be given your persona information below "
        "and you respond honestly in Japanese.\n\n"
        f"Your persona:\n{persona.profile}\n<|The End of Persona|>\n\n"
        f"## Task and Output format:\n{format_instruction}"
    )


def strip_think(raw_output: str) -> str:
    if "</think>" in raw_output:
        text = raw_output.split("</think>", 1)[1]
    else:
        text = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL)
    match = re.search(r"<response>(.*?)(?:</response>|$)", text, flags=re.DOTALL)
    if match:
        result = match.group(1).strip()
    else:
        result = re.sub(r"^\s*response\s*\n+", "", text, flags=re.IGNORECASE)
        result = result.replace("</response>", "").strip()
    return result


def parse_chapter_reply(text: str) -> tuple[str, str, int | None]:
    """感想本文・REASON（一言理由）・SCORE（1-5）を分離する。"""
    score: int | None = None
    reason = ""
    trans = str.maketrans("１２３４５", "12345")
    norm = text.translate(trans)

    score_pattern = re.compile(
        r"(?:^|\n)\s*(?:SCORE|続きを読みたい度|続けたい度|読みたい度|スコア|評価)\s*[:：]\s*([1-5])(?:\s*/\s*5)?\s*(?:\n|$)",
        flags=re.IGNORECASE,
    )
    m = score_pattern.search(norm)
    if m:
        score = int(m.group(1))
        rest = (norm[: m.start()] + norm[m.end() :]).strip()
    else:
        m2 = re.search(r"(?:^|\n)\s*([1-5])(?:\s*/\s*5)?\s*$", norm)
        if m2:
            score = int(m2.group(1))
            rest = norm[: m2.start()].strip()
        else:
            rest = norm.strip()

    reason_pattern = re.compile(
        r"(?:^|\n)\s*(?:REASON|理由)\s*[:：]\s*(.+?)(?=\n|$)",
        flags=re.IGNORECASE,
    )
    mr = reason_pattern.search(rest)
    if mr:
        reason = mr.group(1).strip()
        comment = (rest[: mr.start()] + rest[mr.end() :]).strip()
    else:
        comment = rest.strip()

    comment = re.sub(r"^\s*感想\s*[:：]\s*", "", comment).strip()
    return comment, reason, score


def ask_score_fallback(
    model,
    tokenizer,
    persona: PersonaSpec,
    ch_label: str,
    comment: str,
    prev_score_note: str,
) -> tuple[str, int | None]:
    """初回出力でスコアが抜けたときだけ、思考なしで REASON と SCORE を補完する。"""
    messages = [
        {
            "role": "system",
            "content": (
                f"You are {persona.name}. {persona.scoring_guide} "
                "Reply in exactly two lines:\n"
                "REASON: <一言の理由>\n"
                "SCORE: <N（1〜5の整数1文字のみ）>"
            ),
        },
        {
            "role": "user",
            "content": (
                f"あなたは『星を継ぐもの』の{ch_label}を読んで次の感想を述べました。\n"
                f"「{comment}」\n\n"
                f"{SCORE_SCALE}\n"
                f"{prev_score_note}"
                "この時点での「続きを読みたい度」を理由とともに答えてください。\n"
                "形式:\n"
                "REASON: <一言の理由>\n"
                "SCORE: N（N は 1〜5 の整数）"
            ),
        },
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    model_inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=64,
            do_sample=False,
        )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :]
    raw = tokenizer.decode(output_ids, skip_special_tokens=True)
    _, fb_reason, fb_score = parse_chapter_reply(raw)
    if fb_score is None:
        m = re.search(r"([1-5])", raw.translate(str.maketrans("１２３４５", "12345")))
        fb_score = int(m.group(1)) if m else None
    return fb_reason, fb_score


def make_one_liner(comment: str, limit: int = 60) -> str:
    flat = re.sub(r"\s+", " ", comment).strip()
    m = re.match(r"(.+?[。！？!?])", flat)
    first = m.group(1) if m else flat
    if len(first) > limit:
        return first[: limit - 1] + "…"
    return first


def build_history_context(
    history: list[tuple[str, str, int | None]],
    recent_k: int = 3,
) -> str:
    if not history:
        return ""
    older = history[:-recent_k] if len(history) > recent_k else []
    recent = history[-recent_k:]

    parts: list[str] = []
    if older:
        parts.append("【それ以前の章の感想（1行メモ）】")
        for ch_label, cm, sc in older:
            sc_str = f"{sc}/5" if sc is not None else "-/5"
            parts.append(f"- {ch_label}（読みたい度 {sc_str}）: {make_one_liner(cm)}")
    if recent:
        parts.append("【直近の章のあなたの感想】")
        for ch_label, cm, sc in recent:
            sc_str = f"{sc}/5" if sc is not None else "-/5"
            parts.append(f"- {ch_label}（読みたい度 {sc_str}）: 「{cm}」")
    return "\n".join(parts) + "\n\n"


def generate_text(
    model,
    tokenizer,
    persona: PersonaSpec,
    format_instruction: str,
    user_content: str,
    max_new_tokens: int = 768,
    temperature: float = 0.6,
) -> str:
    messages = [
        {"role": "system", "content": build_system_prompt(persona, format_instruction)},
        {"role": "user", "content": user_content},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    model_inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            repetition_penalty=1.08,
            stop_strings=["</response>"],
            tokenizer=tokenizer,
        )
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :]
    raw = tokenizer.decode(output_ids, skip_special_tokens=True)
    return strip_think(raw)


def load_state(state_path: Path) -> tuple[dict[int, dict], dict | None]:
    chapters_done: dict[int, dict] = {}
    final_done: dict | None = None
    if not state_path.exists():
        return chapters_done, final_done
    for line in state_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("type") == "chapter":
            chapters_done[int(rec["index"])] = rec
        elif rec.get("type") == "final":
            final_done = rec
    return chapters_done, final_done


def append_state(state_path: Path, record: dict) -> None:
    with state_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def count_fallbacks(chapters_done: dict[int, dict]) -> tuple[int, dict[str, int]]:
    total = 0
    per_persona = {p.id: 0 for p in PERSONAS}
    for rec in chapters_done.values():
        for p in PERSONAS:
            if rec["responses"][p.id].get("fallback"):
                total += 1
                per_persona[p.id] += 1
    return total, per_persona


def render_markdown(
    chapters_done: dict[int, dict],
    final_done: dict | None,
    total_chapters: int,
) -> str:
    fb_total, fb_per_persona = count_fallbacks(chapters_done)
    md: list[str] = [
        "# 架空の読者会（全章版）：『星を継ぐもの』（J・P・ホーガン）",
        "",
        f"- **使用モデル**: `{MODEL_ID}`（4-bit NF4 / `transformers` + `bitsandbytes`）",
        f"- **収録章数**: {len(chapters_done)} / {total_chapters} 章",
        f"- **採点基準**: {SCORE_SCALE}",
        f"- **フォールバック補完回数**: {fb_total} 回（`*` 付きスコアがフォールバック由来）",
        "- **参加者**:",
    ]
    for p in PERSONAS:
        md.append(f"  - **{p.name}**（{p.role}）")

    for idx in sorted(chapters_done.keys()):
        rec = chapters_done[idx]
        ch_label = format_chapter_label(rec["chapter"])
        ex_s, ex_e = rec["excerpt_lines"]
        trunc_note = "（3000字で段落カット）" if rec.get("excerpt_truncated") else ""
        md.extend([
            "",
            f"## {ch_label}",
            "",
            f"> **あらすじ**（抜粋参照: L{ex_s}–L{ex_e} / {rec['excerpt_chars']}字{trunc_note}）: {rec['summary']}",
            "",
        ])
        for p in PERSONAS:
            resp = rec["responses"][p.id]
            sc = resp["score"]
            fb = resp.get("fallback", False)
            reason = resp.get("reason", "")
            sc_str = f"{sc}{'*' if fb else ''} / 5" if sc is not None else "取得できず"
            fb_note = "（フォールバック補完）" if fb else ""
            md.append(f"### {p.name}（続きを読みたい度: {sc_str}{fb_note}）")
            md.append("")
            md.append(resp["comment"])
            if reason:
                md.append("")
                md.append(f"- **スコア理由**: {reason}")
            md.append("")

    if final_done is not None:
        md.extend(["## 全体を通した感想・一番印象に残った章", ""])
        for p in PERSONAS:
            md.append(f"### {p.name}")
            md.append("")
            md.append(final_done["responses"][p.id])
            md.append("")

    # 続きを読みたい度の推移表
    md.extend(["## 続きを読みたい度の推移（1〜5）", ""])
    md.append("※ `*` はフォールバック補完で取得したスコア。")
    md.append("")
    header = "| 章 | " + " | ".join(p.short_name for p in PERSONAS) + " |"
    sep = "|---|" + "|".join("---:" for _ in PERSONAS) + "|"
    md.append(header)
    md.append(sep)
    for idx in sorted(chapters_done.keys()):
        rec = chapters_done[idx]
        ch_label = format_chapter_label(rec["chapter"])
        scores = []
        for p in PERSONAS:
            r = rec["responses"][p.id]
            sc = r["score"]
            mark = "*" if r.get("fallback") else ""
            scores.append(f"{sc}{mark}" if sc is not None else "-")
        md.append(f"| {ch_label} | " + " | ".join(scores) + " |")

    fb_breakdown = " / ".join(
        f"{p.short_name}: {fb_per_persona[p.id]}回" for p in PERSONAS
    )
    md.extend([
        "",
        f"- **フォールバック合計**: {fb_total} 回（{fb_breakdown}）",
        "",
    ])

    return "\n".join(md)


def main() -> None:
    parser = argparse.ArgumentParser(description="HumanLM 全章版・架空の読者会（星を継ぐもの）")
    parser.add_argument("--chapters", type=Path, default=DEFAULT_CHAPTERS_PATH)
    parser.add_argument("--book", type=Path, default=DEFAULT_BOOK_PATH)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--limit", type=int, default=None, help="先頭N章のみ実行（試運転用）")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--temp", type=float, default=0.6)
    args = parser.parse_args()

    chapter_specs = [
        json.loads(line)
        for line in args.chapters.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    total_chapters = len(chapter_specs)
    target_count = min(args.limit, total_chapters) if args.limit else total_chapters

    chapters_done, final_done = load_state(args.state)
    need_chapters = [i for i in range(target_count) if i not in chapters_done]
    need_final = (target_count == total_chapters) and (final_done is None)

    if not need_chapters and not need_final:
        print("All requested chapters and final summary are already complete.", flush=True)
        args.output.write_text(
            render_markdown(chapters_done, final_done, total_chapters),
            encoding="utf-8",
        )
        fb_total, fb_per_persona = count_fallbacks(chapters_done)
        print(f"Fallback count: {fb_total} ({fb_per_persona})", flush=True)
        print(f"Rendered Markdown to: {args.output}", flush=True)
        return

    book_lines = args.book.read_text(encoding="utf-8").splitlines()

    print(f"Loading model once: {MODEL_ID}", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )

    history: dict[str, list[tuple[str, str, int | None]]] = {p.id: [] for p in PERSONAS}
    for idx in sorted(chapters_done.keys()):
        rec = chapters_done[idx]
        ch_label = format_chapter_label(rec["chapter"])
        for p in PERSONAS:
            r = rec["responses"][p.id]
            history[p.id].append((ch_label, r["comment"], r["score"]))

    chapter_format = (
        "<response>\n"
        "<2〜4文の率直な感想を自然な日本語で書く>\n"
        "REASON: <スコアをつけた一言の理由>\n"
        "SCORE: N（N は 1〜5 の整数1文字のみ）\n"
        "</response>"
    )

    for idx in range(target_count):
        if idx in chapters_done:
            continue
        spec = chapter_specs[idx]
        ch_label = format_chapter_label(spec["chapter"])
        ex_s, ex_e = spec["excerpt"]
        excerpt_text, truncated = extract_excerpt(book_lines, ex_s, ex_e)

        print(
            f"\n=== [{idx + 1}/{target_count}] {ch_label} "
            f"(L{ex_s}-L{ex_e}, {len(excerpt_text)} chars, truncated={truncated}) ===",
            flush=True,
        )

        chapter_responses: dict[str, dict] = {}
        for p in PERSONAS:
            hist_block = build_history_context(history[p.id], recent_k=3)
            prev_score_note = ""
            if history[p.id]:
                prev_ch, _, prev_sc = history[p.id][-1]
                if prev_sc is not None:
                    prev_score_note = (
                        f"前の章（{prev_ch}）のあなたのスコアは {prev_sc} でした。"
                        "前の章より上がった／下がったなら、その気持ちを数字に素直に反映してください。\n"
                    )

            user_prompt = (
                f"読書会で J・P・ホーガン『星を継ぐもの』を最初から順に読んでいます。\n"
                f"{hist_block}"
                f"今回読むのは「{ch_label}」です。\n\n"
                f"【{ch_label}のあらすじ】\n{spec['summary']}\n\n"
                f"【{ch_label}の抜粋】\n{excerpt_text}\n\n"
                f"{SCORE_SCALE}\n"
                f"{p.scoring_guide}\n"
                f"{prev_score_note}"
                "この章を読んだ率直な感想（2〜4文）を書き、その直後に必ず\n"
                "REASON: <一言の理由>\n"
                "SCORE: N（N は 1〜5 の整数）\n"
                "の2行を付けてください。"
            )
            raw_reply = generate_text(
                model,
                tokenizer,
                p,
                chapter_format,
                user_prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temp,
            )
            comment, reason, score = parse_chapter_reply(raw_reply)
            used_fallback = False
            if score is None:
                used_fallback = True
                fb_reason, score = ask_score_fallback(
                    model, tokenizer, p, ch_label, comment, prev_score_note
                )
                if not reason and fb_reason:
                    reason = fb_reason

            chapter_responses[p.id] = {
                "comment": comment,
                "reason": reason,
                "score": score,
                "fallback": used_fallback,
            }
            history[p.id].append((ch_label, comment, score))
            mark = "*" if used_fallback else ""
            print(
                f"[{p.short_name}] ({score}{mark}/5) {comment} | REASON: {reason}",
                flush=True,
            )

        record = {
            "type": "chapter",
            "index": idx,
            "chapter": spec["chapter"],
            "lines": spec["lines"],
            "excerpt_lines": spec["excerpt"],
            "excerpt_chars": len(excerpt_text),
            "excerpt_truncated": truncated,
            "summary": spec["summary"],
            "responses": chapter_responses,
        }
        append_state(args.state, record)
        chapters_done[idx] = record

        args.output.write_text(
            render_markdown(chapters_done, final_done, total_chapters),
            encoding="utf-8",
        )

    if need_final:
        print("\n=== 全体を通した感想・一番印象に残った章 ===", flush=True)
        final_format = (
            "<response>\n"
            "全体の感想: <3〜5文で全26章を読み終えた率直な感想（どこで引き込まれ、どこで脱落しかけたか含む）>\n"
            "一番印象に残った章: <章名とその理由を1〜2文で>\n"
            "</response>"
        )
        final_responses: dict[str, str] = {}
        for p in PERSONAS:
            hist_lines = []
            for ch_label, cm, sc in history[p.id]:
                sc_str = f"{sc}/5" if sc is not None else "-/5"
                hist_lines.append(
                    f"- {ch_label}（読みたい度 {sc_str}）: {make_one_liner(cm, limit=50)}"
                )
            user_prompt = (
                "『星を継ぐもの』をプロローグからエピローグまで全26章読み終えました。\n"
                "【全章を通じたあなたの感想と読みたい度の推移】\n"
                + "\n".join(hist_lines)
                + "\n\n"
                "全体を通した感想と、一番印象に残った章（章名と理由）を指定フォーマットで答えてください。"
            )
            reply = generate_text(
                model,
                tokenizer,
                p,
                final_format,
                user_prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temp,
            )
            final_responses[p.id] = reply
            print(f"[{p.short_name}] {reply}", flush=True)

        final_done = {"type": "final", "responses": final_responses}
        append_state(args.state, final_done)
        args.output.write_text(
            render_markdown(chapters_done, final_done, total_chapters),
            encoding="utf-8",
        )

    fb_total, fb_per_persona = count_fallbacks(chapters_done)
    print(f"\nFallback count: {fb_total} ({fb_per_persona})", flush=True)
    print(f"Saved Markdown report to: {args.output}", flush=True)


if __name__ == "__main__":
    main()
