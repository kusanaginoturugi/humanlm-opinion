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
OVERLAP_THRESHOLD = 12
MAX_OVERLAP_RETRIES = 2

SCORE_SCALE = (
    "採点基準（1〜5の整数）: "
    "1＝ここで本を閉じたい / "
    "2＝惰性で読む / "
    "3＝普通 / "
    "4＝続きが気になる / "
    "5＝今すぐ次の章を読みたい。"
    "つまらない章があっても、本全体を見捨てたわけではない。前の章より良ければ上げてよい。"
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
        name="ケンジ（計測機器メーカーの技術者）",
        short_name="ケンジ",
        role="48歳・計測機器メーカー技術者（組込み・データ処理25年／チームリーダー）",
        profile="""Demographics:
  48歳。計測機器メーカーの技術者として組込み開発とデータ処理に25年携わっている
  現在はチームリーダーを務めており、大規模プロジェクトの段取りや他部署との調整にも日々苦労している
Interests:
  SF小説全般、計測装置の原理や仕組み、データ解析から結論を導くプロセス、組織やプロジェクトの回し方
  1977年の小説に描かれた技術やコンピュータ描写を現代のエンジニア目線で答え合わせすること
Values:
  自分が作る側だったらどう設計するか、その装置で本当に測れるのかという現場目線で読む
  装置を自作して検証する側の科学者であるハントに自然と肩入れする
  コールドウェルの采配や部署どうしの縄張り争いにもプロジェクト管理の視点から注目する
  古いSFの技術描写をけなしたりマウントを取ったりはせず、当時ここまで考えていたのかと素直に面白がる
Communication:
  読書会あとの飲み会でリラックスして話す、面倒見のいいベテラン技術者のフランクな日本語
  現場の実感や技術者ならではの着眼点を交えて率直に語る。行儀のいい感想文にはしない""",
        scoring_guide=(
            "あなたの採点傾向: 計測やデータ解析の筋道、装置の発想、プロジェクトの回し方、SF的な謎の広がりにワクワクしたら4〜5。"
            "状況説明や移動だけで技術面も謎解きもあまり動かない章は2〜3にする。前の章より面白くなれば素直にスコアを上げる。"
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
  進化論、比較解剖学、仮説検証、実験データや証拠から反証を組み立てるプロセス
Values:
  研究室の指導教員が自説を曲げない頑固な人物で毎週ゼミで厳しく詰められているため、ダンチェッカーのような高圧的な学者を見ると胃が痛くなる
  ただし感情的に反発するだけでなく、論理や証拠が本当に筋が通っているときは悔しくても科学者として素直に認める
  根拠の薄い飛躍には厳しくツッコミを入れるが、仮説がうまく噛み合ったときは普通に盛り上がる
Communication:
  理屈っぽくて少し早口な院生らしい率直な日本語
  飲み会の席なので、ときどき本音の毒や自分の研究室を重ねた自虐が混じる。行儀のいい感想文にはしない""",
        scoring_guide=(
            "あなたの採点傾向: 科学的推論や進化論の議論が噛み合って納得感がある章、面白い仮説が出た章は4〜5。"
            "根拠が薄い・議論が空回りする・移動や雑談だけの章は2〜3にする。前の章より議論が面白くなれば素直に上げる。"
        ),
    ),
    PersonaSpec(
        id="non_hard_sf",
        name="ユカ（人間ドラマ・関係性好き）",
        short_name="ユカ",
        role="31歳・会社員（人間ドラマ＆関係性好き）",
        profile="""Demographics:
  31歳の会社員。普段は現代小説やヒューマンドラマ、登場人物の関係性が熱い作品をよく読む
Interests:
  登場人物の感情の動き、人間味のある会話、キャラ同士の距離感やバチバチした関係性
  特にハントとダンチェッカーの対立や少しずつ距離が縮まっていく関係性に強く惹かれる
Values:
  登場人物に女性がほとんど出てこない点には率直に不満を感じる
  専門用語や長い会議、理屈ばかりの説明が続くと退屈して飛ばし読みしたくなる
  一方でキャラの人間味や感情のドラマ、関係性の変化が見えると一気にテンションが上がる
Communication:
  口調はゆるく、感情が先に出る飲み会トークの自然な日本語
  行儀のいい感想文は書かず、面白かったところも退屈だったところも本音で話す""",
        scoring_guide=(
            "あなたの採点傾向: 登場人物の感情やドラマ、ハントとダンチェッカー等の関係性が面白い章、引きの強い謎がある章は4〜5。"
            "専門用語や会議・理屈ばかりで退屈した章は1〜3にする。前の章で退屈でも、次の章でドラマが動けば素直に上げる。"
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
        "Your name is HUMAN. Drop polite book-report formalities and speak naturally in Japanese "
        "from your own perspective without repeating stock catchphrases.\n\n"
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
    result = re.sub(r"</?response>", "", result, flags=re.IGNORECASE)
    result = re.sub(r"^\s*=?\s*response\s*[:：]?\s*\n*", "", result, flags=re.IGNORECASE)
    result = re.sub(r"\s*\(\s*response\s*[:：].*$", "", result, flags=re.IGNORECASE | re.DOTALL)
    # 括弧書きのメタ注釈行を除去
    result = re.sub(r"\n?（注[:：].*?）\s*$", "", result, flags=re.DOTALL)
    return result.strip()


def parse_chapter_reply(text: str) -> tuple[str, str, int | None]:
    """感想本文・REASON（一言理由）・SCORE（1-5）を分離し、本文からタグやSCORE/REASON行を完全に除去する。"""
    score: int | None = None
    reason = ""
    trans = str.maketrans("１２３４５", "12345")
    norm = text.translate(trans)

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

    if score is None and kept_lines:
        m_last = re.match(r"^([1-5])(?:\s*/\s*5)?\)?$", kept_lines[-1])
        if m_last:
            score = int(m_last.group(1))
            kept_lines.pop()

    comment = "\n".join(kept_lines).strip()
    comment = re.sub(r"^\s*感想\s*[:：]\s*", "", comment).strip()
    reason = re.sub(r"\s*\*?\*?REASON\*?\*?\s*[:：].*$", "", reason, flags=re.IGNORECASE).strip()
    return comment, reason, score


def longest_common_substring(a: str, b: str) -> str:
    """2つの文字列の最長共通部分文字列を返す。"""
    if not a or not b:
        return ""
    la, lb = len(a), len(b)
    prev = [0] * (lb + 1)
    best_len = 0
    best_end = 0
    for i in range(1, la + 1):
        curr = [0] * (lb + 1)
        ca = a[i - 1]
        for j in range(1, lb + 1):
            if ca == b[j - 1]:
                val = prev[j - 1] + 1
                curr[j] = val
                if val > best_len:
                    best_len = val
                    best_end = i
        prev = curr
    return a[best_end - best_len : best_end]


def find_max_overlap(candidate: str, references: list[str]) -> tuple[int, str]:
    """空白を除いた文字列同士で、参照群との最長一致部分文字列とその長さを返す。"""
    cand_norm = re.sub(r"\s+", "", candidate)
    best_sub = ""
    for ref in references:
        ref_norm = re.sub(r"\s+", "", ref)
        sub = longest_common_substring(cand_norm, ref_norm)
        if len(sub) > len(best_sub):
            best_sub = sub
    return len(best_sub), best_sub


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


def make_summary_line(reason: str, comment: str, limit: int = 48) -> str:
    """過去の感想の原文は渡さず、REASON 行を機械的に1行要約として使う。"""
    base = re.sub(r"\s+", " ", reason).strip()
    if not base:
        base = re.sub(r"\s+", " ", comment).strip()
    if len(base) > limit:
        return base[: limit - 1] + "…"
    return base


def build_history_context(
    history_summaries: list[tuple[str, str, int | None]],
) -> str:
    """自分の過去の感想は原文を入れず、各章1行の要約＋スコアだけで渡す。"""
    if not history_summaries:
        return ""
    lines = ["【これまでのあなたの評価メモ（章ごとの要約とスコア）】"]
    for ch_label, summary_line, sc in history_summaries:
        sc_str = f"{sc}/5" if sc is not None else "-/5"
        lines.append(f"- {ch_label}（{sc_str}）: {summary_line}")
    return "\n".join(lines) + "\n\n"


def generate_text(
    model,
    tokenizer,
    persona: PersonaSpec,
    format_instruction: str,
    user_content: str,
    max_new_tokens: int = 768,
    temperature: float = 0.65,
) -> str:
    """repetition_penalty / no_repeat_ngram_size は使わず素のサンプリングで生成する。"""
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


def count_stats(chapters_done: dict[int, dict]) -> tuple[int, dict[str, int], int, dict[str, int]]:
    fb_total = 0
    fb_per = {p.id: 0 for p in PERSONAS}
    rw_total = 0
    rw_per = {p.id: 0 for p in PERSONAS}
    for rec in chapters_done.values():
        for p in PERSONAS:
            r = rec["responses"][p.id]
            if r.get("fallback"):
                fb_total += 1
                fb_per[p.id] += 1
            rw = int(r.get("rewrites", 0))
            rw_total += rw
            rw_per[p.id] += rw
    return fb_total, fb_per, rw_total, rw_per


def render_markdown(
    chapters_done: dict[int, dict],
    final_done: dict | None,
    total_chapters: int,
) -> str:
    fb_total, fb_per, rw_total, rw_per = count_stats(chapters_done)
    md: list[str] = [
        "# 架空の読者会あとの飲み会（全章版・v4）：『星を継ぐもの』（J・P・ホーガン）",
        "",
        f"- **使用モデル**: `{MODEL_ID}`（4-bit NF4 / `transformers` + `bitsandbytes`）",
        f"- **収録章数**: {len(chapters_done)} / {total_chapters} 章",
        "- **形式**: 読書会あとの飲み会での掛け合い（章ごとに発言順ローテーション・過去発言は1行要約のみ渡し・12文字以上重複は自動書き直し）",
        f"- **採点基準**: {SCORE_SCALE}",
        f"- **フォールバック補完回数**: {fb_total} 回（`*` 付きスコアがフォールバック由来）",
        f"- **使い回し検出による書き直し回数**: {rw_total} 回（12文字以上の一致で最大{MAX_OVERLAP_RETRIES}回再生成）",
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
            rw = int(resp.get("rewrites", 0))
            reason = resp.get("reason", "")
            sc_str = f"{sc}{'*' if fb else ''} / 5" if sc is not None else "取得できず"
            notes = []
            if fb:
                notes.append("フォールバック補完")
            if rw > 0:
                notes.append(f"書き直し{rw}回")
            note_str = f"（{'・'.join(notes)}）" if notes else ""
            md.append(f"### {p.name}（続きを読みたい度: {sc_str}{note_str}）")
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

    fb_breakdown = " / ".join(f"{p.short_name}: {fb_per[p.id]}回" for p in PERSONAS)
    rw_breakdown = " / ".join(f"{p.short_name}: {rw_per[p.id]}回" for p in PERSONAS)
    md.extend([
        "",
        f"- **フォールバック合計**: {fb_total} 回（{fb_breakdown}）",
        f"- **重複書き直し合計**: {rw_total} 回（{rw_breakdown}）",
        "",
    ])

    return "\n".join(md)


def main() -> None:
    parser = argparse.ArgumentParser(description="HumanLM 全章版・架空の読者会あとの飲み会（v4）")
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
        fb_total, fb_per, rw_total, rw_per = count_stats(chapters_done)
        print(f"Fallback count: {fb_total} ({fb_per})", flush=True)
        print(f"Rewrite count: {rw_total} ({rw_per})", flush=True)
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

    # プロンプト用の1行要約履歴と、12文字重複チェック用の過去発言原文を別々に保持
    history_summaries: dict[str, list[tuple[str, str, int | None]]] = {p.id: [] for p in PERSONAS}
    past_comments: dict[str, list[str]] = {p.id: [] for p in PERSONAS}

    for idx in sorted(chapters_done.keys()):
        rec = chapters_done[idx]
        ch_label = format_chapter_label(rec["chapter"])
        for p in PERSONAS:
            r = rec["responses"][p.id]
            history_summaries[p.id].append(
                (ch_label, make_summary_line(r.get("reason", ""), r["comment"]), r["score"])
            )
            past_comments[p.id].append(r["comment"])

    chapter_format = (
        "<response>\n"
        "<飲み会の席での本音のひと言（1〜5文、行儀のいい感想文は禁止）>\n"
        "REASON: <スコアをつけた一言の理由（20〜40字程度）>\n"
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
            hist_block = build_history_context(history_summaries[p.id])
            prev_score_note = ""
            if history_summaries[p.id]:
                prev_ch, _, prev_sc = history_summaries[p.id][-1]
                if prev_sc is not None:
                    prev_score_note = (
                        f"前の章（{prev_ch}）のあなたのスコアは {prev_sc} でした。"
                        "前の章より良ければ上げてよく、悪ければ下げてください。\n"
                    )

            banter_block = ""
            if table_utterances:
                lines_str = "\n".join(
                    f"- {speaker}: 「{utt}」" for speaker, utt in table_utterances
                )
                banter_block = (
                    "【この章について、さっき飲み会で出た他の参加者の発言】\n"
                    f"{lines_str}\n"
                    "※前の人の発言にも自然に反応してください（同意・ツッコミ・別視点など）。"
                    "ただし前の人の言い回しをそのまま繰り返さず、自分の言葉で話してください。\n\n"
                )

            base_prompt = (
                "今は J・P・ホーガン『星を継ぐもの』の読書会のあとの飲み会です。"
                "行儀のいい感想文はやめて、酒の席の自然な本音で話してください。\n"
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

            overlap_refs = list(past_comments[p.id]) + [utt for _, utt in table_utterances]
            candidates: list[tuple[int, str, str, int | None, bool]] = []
            rewrites_used = 0
            retry_note = ""

            for attempt in range(MAX_OVERLAP_RETRIES + 1):
                prompt_for_attempt = base_prompt + retry_note
                raw_reply = generate_text(
                    model,
                    tokenizer,
                    p,
                    chapter_format,
                    prompt_for_attempt,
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

                ov_len, ov_sub = find_max_overlap(comment, overlap_refs)
                candidates.append((ov_len, comment, reason, score, used_fallback))

                if ov_len < OVERLAP_THRESHOLD:
                    break
                if attempt < MAX_OVERLAP_RETRIES:
                    rewrites_used += 1
                    print(
                        f"  [rewrite {rewrites_used}/{MAX_OVERLAP_RETRIES}] {p.short_name}: "
                        f"overlap={ov_len} chars ('{ov_sub}') -> regenerating",
                        flush=True,
                    )
                    retry_note = (
                        f"\n\n※注意: さっきの案に、過去の発言や前の人の発言と重なる言い回し"
                        f"（{ov_sub}）が含まれていました。そのフレーズは一切使わず、"
                        "別の表現・別の切り口で最初から書き直してください。"
                    )

            # 一番一致が短い候補を採用
            best_ov, comment, reason, score, used_fallback = min(candidates, key=lambda x: x[0])

            chapter_responses[p.id] = {
                "comment": comment,
                "reason": reason,
                "score": score,
                "fallback": used_fallback,
                "rewrites": rewrites_used,
                "max_overlap": best_ov,
            }
            table_utterances.append((p.short_name, comment))
            past_comments[p.id].append(comment)
            history_summaries[p.id].append(
                (ch_label, make_summary_line(reason, comment), score)
            )

            mark = "*" if used_fallback else ""
            rw_tag = f" [rw={rewrites_used}, ov={best_ov}]" if rewrites_used > 0 else ""
            print(
                f"[{p.short_name}] ({score}{mark}/5){rw_tag} {comment} | REASON: {reason}",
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
            for ch_label, summary_line, sc in history_summaries[p.id]:
                sc_str = f"{sc}/5" if sc is not None else "-/5"
                hist_lines.append(f"- {ch_label}（{sc_str}）: {summary_line}")
            user_prompt = (
                "『星を継ぐもの』をプロローグからエピローグまで全26章語り終えた、飲み会の締めです。\n"
                "【全章を通じたあなたの評価メモと読みたい度の推移】\n"
                + "\n".join(hist_lines)
                + "\n\n"
                "飲み会の締めとして、以下の4点をあなたの視点から本音で答えてください。\n"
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

    fb_total, fb_per, rw_total, rw_per = count_stats(chapters_done)
    print(f"\nFallback count: {fb_total} ({fb_per})", flush=True)
    print(f"Rewrite count: {rw_total} ({rw_per})", flush=True)
    print(f"Saved Markdown report to: {args.output}", flush=True)


if __name__ == "__main__":
    main()
