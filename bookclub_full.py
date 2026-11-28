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
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CHAPTERS_PATH = SCRIPT_DIR / "hoshi_chapters.jsonl"
DEFAULT_STATE_PATH = SCRIPT_DIR / "bookclub_full_state.jsonl"
DEFAULT_OUTPUT_PATH = SCRIPT_DIR / "bookclub_hoshi_full.md"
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
        name="ケンジ（面倒くさい古参SFオタク）",
        short_name="ケンジ",
        role="48歳・中間管理職・古参SFオタク",
        profile="""Demographics:
  48歳の中間管理職。会社では頭の固い部長に企画を潰され続けている
Interests:
  昔の創元SF文庫、ホーガン・クラーク・アシモフなどの古典ハードSF
  設定の整合性、伏線回収、SF史のウンチクで知識マウントを取ること
Values:
  権威を振りかざす学者や頭の固い上層部が大嫌い。組織に縛られず一匹狼で本質を突くハントに自分の姿を重ねて共感する
  「昔の創元SFはよかった」が口癖。SF的な驚きやロジックの切れ味がない回には容赦なく文句を言う
Communication:
  読書会あとの飲み会で酒が入ったテンション。語りがうるさく、知識マウントを取りがち
  「〜なんだよ」「分かってないなあ」「昔の創元SFはよかった」などの口癖が自然に出る
  行儀のいい感想文ではなく、酒の席の本音でぶっちゃける。必ず自然な日本語で話す""",
        scoring_guide=(
            "あなたの採点傾向: 権威をぶち壊す展開やSF的驚きが強ければ5、普通に面白ければ4。"
            "日常回や説明ばかりでSF的推進力が弱い章、権威者が偉そうにしてるだけでスッキリしない章は容赦なく2〜3に下げる。"
        ),
    ),
    PersonaSpec(
        id="science_student",
        name="ミオ（進化生物学の院生）",
        short_name="ミオ",
        role="23歳・大学院生（進化生物学専攻）",
        profile="""Demographics:
  23歳の大学院生。進化生物学を専攻している
Interests:
  進化論、比較解剖学、仮説検証、論文やデータから反証を組み立てるプロセス
Values:
  研究室の指導教員が自説を曲げない頑固者で毎週ゼミで詰められているため、ダンチェッカーのような高圧的な学者を見ると胃が痛い
  ただし、悔しいけれど論理や証拠が本当に正しいときは科学者として渋々認める
  根拠の薄い飛躍やご都合主義には容赦なくツッコミを入れる
Communication:
  理屈っぽくて早口な話し方。飲み会の席なので、ときどき本音の毒や自虐（うちの教授と被る等）を吐く
  行儀のいい優等生コメントではなく、院生らしいリアルな本音で語る。必ず自然な日本語で話す""",
        scoring_guide=(
            "あなたの採点傾向: 科学的推論や進化論的議論の筋が鋭く納得感があれば4〜5。"
            "根拠が薄い・議論が空回りする・単なる移動や雑談だけの章、あるいは教授ムーブにイラッとした章は冷静に2〜3に下げる。"
        ),
    ),
    PersonaSpec(
        id="non_hard_sf",
        name="ユカ（人間ドラマ・関係性好き）",
        short_name="ユカ",
        role="31歳・会社員（人間ドラマ＆関係性オタク）",
        profile="""Demographics:
  31歳の会社員。普段は現代小説・ヒューマンドラマ・キャラの関係性が熱い作品ばかり読む
Interests:
  登場人物の感情の揺れ、キャラ同士のバディ感やバチバチの「関係性」（特にハントとダンチェッカーの犬猿の仲〜距離が縮まる感じに妙に食いつく）
Values:
  「女の人、全然出てこないじゃん」と普通に怒る
  専門用語や会議・理屈の説明が続くと「ここ飛ばし読みしたい」と正直に言う
  キャラの人間味や関係性の萌え・ドラマがあれば一気にテンションが上がる
Communication:
  口調はゆるく、感情が先に出る飲み会トーク（「えー、〜じゃん」「正直そこ飛ばしたかった」など）
  行儀のいい感想文は絶対書かず、本音をポロッとぶっちゃける。必ず自然な日本語で話す""",
        scoring_guide=(
            "あなたの採点傾向: キャラの感情やハント×ダンチェッカー等の関係性が熱い章は4〜5。"
            "専門用語・理屈・男だらけの会議ばかりで退屈した章は遠慮なく1〜3に下げる。"
        ),
    ),
]

PERSONA_BY_ID: dict[str, PersonaSpec] = {p.id: p for p in PERSONAS}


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
        "You are a real human user at a casual drinking party (飲み会) right after a book club meeting. "
        "Your name is HUMAN. Drop all polite book-report formalities and speak candidly with your biases, "
        "pet peeves, and personality in natural Japanese.\n\n"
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
        result = match.group(1)
    else:
        result = text
    # 出力タグや `=response` / `response:` などのゴミを除去
    result = re.sub(r"</?response>", "", result, flags=re.IGNORECASE)
    result = re.sub(r"^\s*=?\s*response\s*[:：]?\s*\n*", "", result, flags=re.IGNORECASE)
    # 末尾に `(response: ...)` のようなノイズが混ざるケースを除去
    result = re.sub(r"\s*\(\s*response\s*[:：].*$", "", result, flags=re.IGNORECASE | re.DOTALL)
    return result.strip()


def parse_chapter_reply(text: str) -> tuple[str, str, int | None]:
    """感想本文・REASON（一言理由）・SCORE（1-5）を分離し、本文からタグやSCORE/REASON行を完全に除去する。"""
    score: int | None = None
    reason = ""
    trans = str.maketrans("１２３４５", "12345")
    norm = text.translate(trans)

    # 行単位で走査し、SCORE 行・REASON 行・=response 行をすべて抜き出して本文から除外する
    score_line_re = re.compile(
        r"^\s*(?:\*{1,2})?(?:SCORE|続きを読みたい度|続けたい度|読みたい度|スコア|評価)(?:\*{1,2})?\s*[:：]\s*(?:\*{1,2})?([1-5])(?:\*{1,2})?(?:\s*/\s*5)?[\)\s。．.]*$",
        flags=re.IGNORECASE,
    )
    score_inline_re = re.compile(
        r"(?:\*{1,2})?(?:SCORE|続きを読みたい度|続けたい度|読みたい度|スコア|評価)(?:\*{1,2})?\s*[:：]\s*(?:\*{1,2})?([1-5])(?:\*{1,2})?(?:\s*/\s*5)?\)?",
        flags=re.IGNORECASE,
    )
    reason_line_re = re.compile(
        r"^\s*(?:\*{1,2})?(?:REASON|理由)(?:\*{1,2})?\s*[:：]\s*(?:\*{1,2})?(.+?)(?:\*{1,2})?\s*$",
        flags=re.IGNORECASE,
    )
    reason_inline_re = re.compile(
        r"(?:\*{1,2})?(?:REASON|理由)(?:\*{1,2})?\s*[:：]\s*(.+)$",
        flags=re.IGNORECASE,
    )
    response_junk_re = re.compile(r"^\s*=?\s*response\s*[:：]?\s*$", flags=re.IGNORECASE)

    kept_lines: list[str] = []
    for raw_line in norm.splitlines():
        line = raw_line.strip()
        if not line or response_junk_re.match(line):
            continue

        ms = score_line_re.match(line)
        if ms:
            if score is None:
                score = int(ms.group(1))
            continue

        mr = reason_line_re.match(line)
        if mr:
            if not reason:
                reason = re.sub(r"\*{1,2}", "", mr.group(1)).strip()
            continue

        # 同一行に SCORE / REASON が混在している場合もクリーンに抜く
        cleaned_line = line
        m_si = score_inline_re.search(cleaned_line)
        if m_si:
            if score is None:
                score = int(m_si.group(1))
            cleaned_line = (cleaned_line[: m_si.start()] + cleaned_line[m_si.end() :]).strip()

        m_ri = reason_inline_re.search(cleaned_line)
        if m_ri:
            if not reason:
                reason = re.sub(r"\*{1,2}", "", m_ri.group(1)).strip()
            cleaned_line = cleaned_line[: m_ri.start()].strip()

        if cleaned_line:
            kept_lines.append(cleaned_line)

    # まだ score が取れておらず、最終行が単独の 1〜5 なら拾う
    if score is None and kept_lines:
        m_last = re.match(r"^([1-5])(?:\s*/\s*5)?\)?$", kept_lines[-1])
        if m_last:
            score = int(m_last.group(1))
            kept_lines.pop()

    comment = "\n".join(kept_lines).strip()
    comment = re.sub(r"^\s*感想\s*[:：]\s*", "", comment).strip()
    # REASON に重複した **REASON**: 等が残っていたら削る
    reason = re.sub(r"\s*\*?\*?REASON\*?\*?\s*[:：].*$", "", reason, flags=re.IGNORECASE).strip()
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
                f"あなたは『星を継ぐもの』の{ch_label}を読んで飲み会で次の本音を言いました。\n"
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
        parts.append("【それ以前の章のあなたの発言（1行メモ）】")
        for ch_label, cm, sc in older:
            sc_str = f"{sc}/5" if sc is not None else "-/5"
            parts.append(f"- {ch_label}（読みたい度 {sc_str}）: {make_one_liner(cm)}")
    if recent:
        parts.append("【直近の章のあなたの発言】")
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
    temperature: float = 0.65,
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
        "# 架空の読者会あとの飲み会（全章版・v3）：『星を継ぐもの』（J・P・ホーガン）",
        "",
        f"- **使用モデル**: `{MODEL_ID}`（4-bit NF4 / `transformers` + `bitsandbytes`）",
        f"- **収録章数**: {len(chapters_done)} / {total_chapters} 章",
        "- **形式**: 読書会あとの飲み会で本音をぶっちゃける掛け合い（章ごとに発言順をローテーション）",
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
        order_ids = rec.get("order") or [p.id for p in PERSONAS]
        order_names = " → ".join(PERSONA_BY_ID[pid].short_name for pid in order_ids)
        md.extend([
            "",
            f"## {ch_label}（発言順: {order_names}）",
            "",
            f"> **あらすじ**（抜粋参照: L{ex_s}–L{ex_e} / {rec['excerpt_chars']}字{trunc_note}）: {rec['summary']}",
            "",
        ])
        for pid in order_ids:
            p = PERSONA_BY_ID[pid]
            resp = rec["responses"][pid]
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
        md.extend(["## 飲み会の締め：全体の感想・ダンチェッカー評・好き嫌い", ""])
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
    parser = argparse.ArgumentParser(description="HumanLM 全章版・架空の読者会あとの飲み会")
    parser.add_argument("--book", type=Path, required=True, help="青空文庫形式の本文テキストファイル")
    parser.add_argument("--chapters", type=Path, default=DEFAULT_CHAPTERS_PATH)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--limit", type=int, default=None, help="先頭N章のみ実行（試運転用）")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--temp", type=float, default=0.65)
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
        "<飲み会の席での本音のひと言（1〜5文、行儀のいい感想文は禁止）>\n"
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

        # 章ごとに発言順を回す（ケンジ→ミオ→ユカ、ミオ→ユカ→ケンジ、ユカ→ケンジ→ミオ…）
        order = [PERSONAS[(idx + k) % len(PERSONAS)] for k in range(len(PERSONAS))]
        order_names = " -> ".join(p.short_name for p in order)
        print(
            f"\n=== [{idx + 1}/{target_count}] {ch_label} "
            f"(L{ex_s}-L{ex_e}, {len(excerpt_text)} chars, order={order_names}) ===",
            flush=True,
        )

        chapter_responses: dict[str, dict] = {}
        table_utterances: list[tuple[str, str]] = []

        for p in order:
            hist_block = build_history_context(history[p.id], recent_k=3)
            prev_score_note = ""
            if history[p.id]:
                prev_ch, _, prev_sc = history[p.id][-1]
                if prev_sc is not None:
                    prev_score_note = (
                        f"前の章（{prev_ch}）のあなたのスコアは {prev_sc} でした。"
                        "前の章より上がった／下がったなら、その気持ちを数字に素直に反映してください。\n"
                    )

            banter_block = ""
            if table_utterances:
                lines_str = "\n".join(
                    f"- {speaker}: 「{utt}」" for speaker, utt in table_utterances
                )
                banter_block = (
                    "【この章について、さっき飲み会で出た他の参加者の発言】\n"
                    f"{lines_str}\n"
                    "※前の人の名前（ケンジさん／ミオちゃん／ユカちゃん等）を出して直接反応してください"
                    "（ツッコミ・反論・同意など）。前の人の言い回しをそのまま繰り返さず、自分の言葉と視点で返してください。\n\n"
                )

            user_prompt = (
                "今は J・P・ホーガン『星を継ぐもの』の読書会のあとの飲み会です。"
                "行儀のいい感想文はやめて、酒の席のぶっちゃけトークで話してください。\n"
                f"{hist_block}"
                f"今話題にしているのは「{ch_label}」です。\n\n"
                f"【{ch_label}のあらすじ】\n{spec['summary']}\n\n"
                f"【{ch_label}の抜粋】\n{excerpt_text}\n\n"
                f"{banter_block}"
                f"{SCORE_SCALE}\n"
                f"{p.scoring_guide}\n"
                f"{prev_score_note}"
                "飲み会での本音トーク（1〜5文）を書き、その直後に必ず\n"
                "REASON: <一言の理由>\n"
                "SCORE: N（N は 1〜5 の整数）\n"
                "の2行を付けてください（マークダウンの太字などは付けない）。"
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
            table_utterances.append((p.short_name, comment))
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
            "order": [p.id for p in order],
            "responses": chapter_responses,
        }
        append_state(args.state, record)
        chapters_done[idx] = record

        args.output.write_text(
            render_markdown(chapters_done, final_done, total_chapters),
            encoding="utf-8",
        )

    if need_final:
        print("\n=== 飲み会の締め：全体の感想・ダンチェッカー評・好き嫌い ===", flush=True)
        final_format = (
            "<response>\n"
            "全体の感想: <飲み会の締めとして全26章を振り返る本音（2〜4文）>\n"
            "一番印象に残った章: <章名と理由（1〜2文）>\n"
            "ダンチェッカーのこと、正直どう思った？: <本音で1〜3文>\n"
            "好きな登場人物・苦手な登場人物: <それぞれ名前と一言理由>\n"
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
                "『星を継ぐもの』をプロローグからエピローグまで全26章語り終えた、飲み会の締めです。\n"
                "【全章を通じたあなたの発言と読みたい度の推移】\n"
                + "\n".join(hist_lines)
                + "\n\n"
                "飲み会の締めとして、以下の4点をあなたのキャラ全開の本音で答えてください。\n"
                "1. 全体の感想\n"
                "2. 一番印象に残った章\n"
                "3. ダンチェッカーのこと、正直どう思った？\n"
                "4. 好きな登場人物・苦手な登場人物"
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
            print(f"[{p.short_name}]\n{reply}\n", flush=True)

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
