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
MAX_RETRIES = 2

SCORE_SCALE = (
    "採点基準（1〜5の整数・厳しめ基準）: "
    "1＝ここで本を閉じたい / "
    "2＝退屈・引っかかる・惰性で読む / "
    "3＝標準（普通に面白い・まずまず。迷ったら3） / "
    "4＝特に良かった・先がかなり気になる / "
    "5＝全26章の中でもトップ3に入る衝撃の神回（めったに出さない）。"
    "必ず良かった点と物足りなかった点の両方を考え、前の章と比べて良ければ上げ、退屈なら遠慮なく下げる。"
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
  自分が作る側だったらどう設計するか、その装置で本当に測れるのかという実務の視点で読む
  装置を自作して検証する側の科学者であるハントに自然と肩入れする
  コールドウェルの采配や部署どうしの縄張り争いにもプロジェクト管理の視点から注目する
  古いSFの技術描写をけなしたりマウントを取ったりはせず、当時ここまで考えていたのかと素直に面白がる
Communication:
  読書会あとの飲み会でリラックスして話す、面倒見のいいベテラン技術者のフランクな日本語
  開発者の実感や技術者ならではの着眼点を交えて率直に語る。行儀のいい感想文にはしない
  必ず日本語で話し、仲間の名前はケンジ・ミオ・ユカとカタカナで呼ぶ""",
        scoring_guide=(
            "あなたの採点傾向: 測定やデータ解析の筋道・装置の発想・プロジェクトの回し方が光る章は4、本当に今すぐ次を読みたい回だけ5。"
            "測定や根拠がない飛躍がある章、状況説明や移動ばかりで技術面も謎も動かない章は遠慮なく2〜3に下げる。"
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
  飲み会の席なので、ときどき本音の毒や自分の研究室を重ねた自虐が混じる。行儀のいい感想文にはしない
  必ず日本語で話し、仲間の名前はケンジ・ミオ・ユカとカタカナで呼ぶ""",
        scoring_guide=(
            "あなたの採点傾向: 科学的推論や進化論の議論が鋭く納得感がある章は4、本当に今すぐ次を読みたい回だけ5。"
            "権威で押し切る議論・根拠の薄い飛躍・移動や雑談だけの章は遠慮なく2〜3に下げる。"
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
  行儀のいい感想文は書かず、面白かったところも退屈だったところも本音で話す
  必ず日本語で話し、仲間の名前はケンジ・ミオ・ユカとカタカナで呼ぶ""",
        scoring_guide=(
            "あなたの採点傾向: 登場人物の感情やドラマ、ハントとダンチェッカー等の関係性が面白い章は4、本当に胸に刺さって今すぐ次を読みたい回だけ5。"
            "専門用語の説明や長い会議が続く章は遠慮なく1〜3に下げる。"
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
        "from your own perspective without repeating stock catchphrases. "
        "Always write your final response and REASON in Japanese (never write English sentences or romaji names like Kenji/Mio/Yuka).\n\n"
        f"Your persona:\n{persona.profile}\n<|The End of Persona|>\n\n"
        f"## Task and Output format:\n{format_instruction}"
    )


def strip_think(raw_output: str) -> tuple[str, bool]:
    """
    <think>...</think> を取り除く。
    enable_thinking=True ではプロンプト末尾に <think> が入るため、
    </think> も <response> も存在しない場合は「思考が閉じずにトークン上限に達した」とみなして
    think_leaked=True を返し、生の英語思考が本文に漏れるのを防ぐ。
    """
    if "</think>" in raw_output:
        text = raw_output.split("</think>", 1)[1]
    elif "<response>" in raw_output:
        text = raw_output.split("<response>", 1)[1]
    else:
        # </think> も <response> も無い場合、英語思考の漏れかどうかを判定
        stripped = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL).strip()
        if re.match(r"^(?:Okay|Let'?s|First|The user|Looking at|Alright|Hmm|Wait|So,)\b", stripped, flags=re.IGNORECASE):
            return "", True
        text = stripped

    match = re.search(r"<response>(.*?)(?:</response>|$)", text, flags=re.DOTALL)
    if match:
        result = match.group(1)
    else:
        result = text
    result = re.sub(r"</?response>", "", result, flags=re.IGNORECASE)
    result = re.sub(r"^\s*=?\s*response\s*[:：]?\s*\n*", "", result, flags=re.IGNORECASE)
    result = re.sub(r"\s*\(\s*response\s*[:：].*$", "", result, flags=re.IGNORECASE | re.DOTALL)
    result = re.sub(r"\n?（注[:：].*?）\s*$", "", result, flags=re.DOTALL)
    return result.strip(), False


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


def check_english_issue(comment: str, reason: str) -> str | None:
    """感想本文と REASON について英語混入・ローマ字名を検出する。問題なければ None。"""
    full = f"{comment}\n{reason}".strip()
    if not full:
        return "空出力"

    # 1. 参加者名のローマ字表記（Yukaちゃん、Kenjiさん 等）
    m_name = re.search(r"(?<![A-Za-z])(?:Kenji|Mio|Yuka)(?![A-Za-z])", full, flags=re.IGNORECASE)
    if m_name:
        return f"ローマ字名（{m_name.group(0)}）"

    # 2. 英字の単語が4つ以上連続する部分（UNSA / SF / VISAR などの単発略語は対象外）
    m_eng = re.search(r"[A-Za-z]+(?:[\s,.;:!?\'\"/\-]+[A-Za-z]+){3,}", full)
    if m_eng:
        snippet = m_eng.group(0)[:30]
        return f"英単語4語以上連続（{snippet}）"

    # 3. かな・漢字の割合が6割未満（空白・記号は除外し、英数字＋かな漢字で比率計算）
    jp_chars = len(re.findall(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]", full))
    total_chars = len(re.findall(r"[A-Za-z0-9\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]", full))
    if total_chars > 0 and (jp_chars / total_chars) < 0.60:
        return f"かな・漢字割合が6割未満（{jp_chars}/{total_chars}={jp_chars/total_chars:.0%}）"

    return None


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


BOOK_PROPER_NOUNS = (
    "チャーリー",
    "ダンチェッカー",
    "ルナリアン",
    "ミネルヴァ",
    "ガニメデ",
    "ガニメアン",
    "コールドウェル",
    "コリエル",
    "トライマグニスコープ",
    "プロローグ",
    "エピローグ",
    "ハント",
    "グレイ",
    "ボーラン",
    "マドスン",
    "ケンジ",
    "ミオ",
    "ユカ",
    "教授",
    "博士",
)


def find_streak_phrase(
    candidate: str,
    past_comments: list[str],
    min_len: int = 4,
) -> str | None:
    """
    同じ人の直近2章の感想（計3章連続）すべてに出現する4文字以上の語句を検出する。
    作品の固有名詞やひらがなだけの言い回しは除外し、漢字・カタカナを2文字以上含む語句のみ対象とする。
    """
    if len(past_comments) < 2:
        return None
    c_norm = re.sub(r"[\s、。！？「」『』（）()・….,!?]+", "", candidate)
    p1 = re.sub(r"[\s、。！？「」『』（）()・….,!?]+", "", past_comments[-1])
    p2 = re.sub(r"[\s、。！？「」『』（）()・….,!?]+", "", past_comments[-2])

    # 固有名詞を区切り文字に置換して誤爆を防ぐ
    for noun in BOOK_PROPER_NOUNS:
        c_norm = c_norm.replace(noun, "|")
        p1 = p1.replace(noun, "|")
        p2 = p2.replace(noun, "|")

    n = len(c_norm)
    best = ""
    for i in range(n - min_len + 1):
        sub = c_norm[i : i + min_len]
        if "|" in sub:
            continue
        if sub in p1 and sub in p2:
            # 漢字・カタカナを2文字以上含む実質語句のみ
            if len(re.findall(r"[\u30a0-\u30ff\u4e00-\u9fff]", sub)) >= 2:
                # 伸ばせるだけ伸ばす
                end = i + min_len
                while end < n and "|" not in c_norm[i : end + 1]:
                    ext = c_norm[i : end + 1]
                    if ext in p1 and ext in p2:
                        end += 1
                    else:
                        break
                found = c_norm[i:end]
                if len(found) > len(best):
                    best = found
    return best or None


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


def silent_pre_score(
    model,
    tokenizer,
    persona: PersonaSpec,
    ch_label: str,
    summary: str,
    excerpt_text: str,
    hist_block: str,
    prev_score_note: str,
    temperature: float = 0.65,
) -> tuple[str, int]:
    """他人の発言を見ずに、思考ありで良かった点・物足りなかった点を吟味して1次採点する（発言順決定用）。"""
    messages = [
        {
            "role": "system",
            "content": (
                f"You are {persona.name}. {persona.profile}\n\n"
                "Think briefly about both what worked and what felt weak/boring in this chapter, "
                "then output in Japanese ONLY in this format:\n"
                "<response>\n"
                "REASON: <この章への率直な一言（15〜35字の日本語）>\n"
                "SCORE: N（N は 1〜5 の整数1文字のみ）\n"
                "</response>"
            ),
        },
        {
            "role": "user",
            "content": (
                f"{hist_block}"
                f"『星を継ぐもの』の「{ch_label}」を読み終えた直後の第一印象を黙って採点してください。\n\n"
                f"【{ch_label}のあらすじ】\n{summary}\n\n"
                f"【{ch_label}の抜粋】\n{excerpt_text}\n\n"
                f"{SCORE_SCALE}\n"
                f"{persona.scoring_guide}\n"
                f"{prev_score_note}"
                "良かった点と、引っかかった点・物足りなかった点の両方を考えてからシビアに採点してください。"
                "普通に面白いだけなら3、めったに出さない神回だけ5にしてください。\n"
                "出力形式:\n"
                "REASON: <一言の理由（日本語）>\n"
                "SCORE: N（N は 1〜5 の整数）"
            ),
        },
    ]

    def _run(enable_thinking: bool, max_tokens: int) -> tuple[str, bool]:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        model_inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.9,
                stop_strings=["</response>"],
                tokenizer=tokenizer,
            )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :]
        raw = tokenizer.decode(output_ids, skip_special_tokens=True)
        return strip_think(raw)

    cleaned, leaked = _run(enable_thinking=True, max_tokens=512)
    if leaked or not cleaned:
        cleaned, _ = _run(enable_thinking=False, max_tokens=96)

    comment, reason, score = parse_chapter_reply(cleaned)
    if not reason:
        reason = make_summary_line("", comment, limit=35)
    if score is None:
        m = re.search(r"([1-5])", cleaned.translate(str.maketrans("１２３４５", "12345")))
        score = int(m.group(1)) if m else 3
    return reason, score


def decide_speaking_order(
    chapter_idx: int,
    pre_scores: dict[str, int],
    prev_final_scores: dict[str, int | None],
) -> tuple[list[PersonaSpec], str]:
    """
    発言順を決める:
    1. 前章スコアからの変化（絶対値）が大きい順（プロローグは前章なしなのでスキップ）
    2. 同点なら点数が極端な人（1や5に近い = |score - 3| が大きい）
    3. それでも同点なら順送り
    """
    def sort_key(p: PersonaSpec) -> tuple[int, int, int]:
        rot_pos = (PERSONAS.index(p) - chapter_idx) % len(PERSONAS)
        sc = pre_scores[p.id]
        extremity = abs(sc - 3)
        prev_sc = prev_final_scores.get(p.id)
        if chapter_idx == 0 or prev_sc is None:
            return (0, -extremity, rot_pos)
        delta_abs = abs(sc - prev_sc)
        return (-delta_abs, -extremity, rot_pos)

    ordered = sorted(PERSONAS, key=sort_key)
    lead = ordered[0]
    lead_sc = pre_scores[lead.id]
    lead_prev = prev_final_scores.get(lead.id)

    if chapter_idx == 0 or lead_prev is None:
        lead_reason = f"{lead.short_name} 初回スコア {lead_sc}（極端度 {abs(lead_sc - 3)}）"
    else:
        diff = lead_sc - lead_prev
        sign = f"+{diff}" if diff > 0 else (str(diff) if diff < 0 else "±0")
        lead_reason = f"{lead.short_name} {lead_prev}→{lead_sc} で {sign}"
    return ordered, lead_reason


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
                "Reply in Japanese in exactly two lines:\n"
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
                "この時点での「続きを読みたい度」を日本語の理由とともに答えてください。\n"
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
    max_new_tokens: int = 1024,
    temperature: float = 0.65,
    enable_thinking: bool = True,
) -> tuple[str, bool]:
    """repetition_penalty / no_repeat_ngram_size は使わず素のサンプリングで生成する。"""
    messages = [
        {"role": "system", "content": build_system_prompt(persona, format_instruction)},
        {"role": "user", "content": user_content},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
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


def count_stats(chapters_done: dict[int, dict]) -> dict:
    fb_per = {p.id: 0 for p in PERSONAS}
    rw_ov_per = {p.id: 0 for p in PERSONAS}
    rw_en_per = {p.id: 0 for p in PERSONAS}
    rw_tot_per = {p.id: 0 for p in PERSONAS}
    lead_per = {p.id: 0 for p in PERSONAS}
    for rec in chapters_done.values():
        order = rec.get("order") or [p.id for p in PERSONAS]
        if order:
            lead_per[order[0]] += 1
        for p in PERSONAS:
            r = rec["responses"][p.id]
            if r.get("fallback"):
                fb_per[p.id] += 1
            rw_ov_per[p.id] += int(r.get("rewrites_overlap", 0))
            rw_en_per[p.id] += int(r.get("rewrites_english", 0))
            rw_tot_per[p.id] += int(r.get("rewrites", 0))
    return {
        "fb_total": sum(fb_per.values()),
        "fb_per": fb_per,
        "rw_ov_total": sum(rw_ov_per.values()),
        "rw_ov_per": rw_ov_per,
        "rw_en_total": sum(rw_en_per.values()),
        "rw_en_per": rw_en_per,
        "rw_total": sum(rw_tot_per.values()),
        "rw_per": rw_tot_per,
        "lead_per": lead_per,
    }


def render_markdown(
    chapters_done: dict[int, dict],
    final_done: dict | None,
    total_chapters: int,
) -> str:
    st = count_stats(chapters_done)
    md: list[str] = [
        "# 架空の読者会あとの飲み会（全章版・v6）：『星を継ぐもの』（J・P・ホーガン）",
        "",
        f"- **使用モデル**: `{MODEL_ID}`（4-bit NF4 / `transformers` + `bitsandbytes`）",
        f"- **収録章数**: {len(chapters_done)} / {total_chapters} 章",
        "- **形式**: まず黙って1次採点 → 前章からの変化幅が最大の人が口火を切って掛け合い（12文字重複・英語混入は自動書き直し）",
        f"- **採点基準**: {SCORE_SCALE}",
        f"- **フォールバック補完回数**: {st['fb_total']} 回（`*` 付きスコアがフォールバック由来）",
        f"- **書き直し回数**: 計 {st['rw_total']} 回（一致検出: {st['rw_ov_total']} 回 / 英語・ローマ字検出: {st['rw_en_total']} 回）",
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
        lead_reason = rec.get("lead_reason", "")
        lead_suffix = f" / 口火: {lead_reason}" if lead_reason else ""
        md.extend([
            "",
            f"## {ch_label}（発言順: {order_names}{lead_suffix}）",
            "",
            f"> **あらすじ**（抜粋参照: L{ex_s}–L{ex_e} / {rec['excerpt_chars']}字{trunc_note}）: {rec['summary']}",
            "",
        ])
        for pid in order_ids:
            p = PERSONA_BY_ID[pid]
            resp = rec["responses"][pid]
            sc = resp["score"]
            pre_sc = resp.get("pre_score")
            fb = resp.get("fallback", False)
            rw = int(resp.get("rewrites", 0))
            reason = resp.get("reason", "")
            sc_str = f"{sc}{'*' if fb else ''} / 5" if sc is not None else "取得できず"
            notes = []
            if pre_sc is not None and pre_sc != sc:
                notes.append(f"1次採点 {pre_sc}→{sc}")
            elif pre_sc is not None:
                notes.append(f"1次採点 {pre_sc}")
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

    md.extend(["## 続きを読みたい度の推移と口火（1〜5）", ""])
    md.append("※ `*` はフォールバック補完で取得したスコア。")
    md.append("")
    header = "| 章 | 口火 | " + " | ".join(p.short_name for p in PERSONAS) + " |"
    sep = "|---|---|" + "|".join("---:" for _ in PERSONAS) + "|"
    md.append(header)
    md.append(sep)
    for idx in sorted(chapters_done.keys()):
        rec = chapters_done[idx]
        ch_label = format_chapter_label(rec["chapter"])
        lead_reason = rec.get("lead_reason", "-")
        scores = []
        for p in PERSONAS:
            r = rec["responses"][p.id]
            sc = r["score"]
            mark = "*" if r.get("fallback") else ""
            scores.append(f"{sc}{mark}" if sc is not None else "-")
        md.append(f"| {ch_label} | {lead_reason} | " + " | ".join(scores) + " |")

    lead_breakdown = " / ".join(f"{p.short_name}: {st['lead_per'][p.id]}回" for p in PERSONAS)
    fb_breakdown = " / ".join(f"{p.short_name}: {st['fb_per'][p.id]}回" for p in PERSONAS)
    rw_ov_breakdown = " / ".join(f"{p.short_name}: {st['rw_ov_per'][p.id]}回" for p in PERSONAS)
    rw_en_breakdown = " / ".join(f"{p.short_name}: {st['rw_en_per'][p.id]}回" for p in PERSONAS)
    md.extend([
        "",
        f"- **口火の内訳**: {lead_breakdown}",
        f"- **フォールバック合計**: {st['fb_total']} 回（{fb_breakdown}）",
        f"- **書き直し合計**: {st['rw_total']} 回（一致検出: {st['rw_ov_total']} 回 [{rw_ov_breakdown}] / 英語・ローマ字検出: {st['rw_en_total']} 回 [{rw_en_breakdown}]）",
        "",
    ])

    return "\n".join(md)


def main() -> None:
    parser = argparse.ArgumentParser(description="HumanLM 全章版・架空の読者会あとの飲み会（v5）")
    parser.add_argument("--book", type=Path, required=True, help="青空文庫形式の本文テキストファイル")
    parser.add_argument("--chapters", type=Path, default=DEFAULT_CHAPTERS_PATH)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--limit", type=int, default=None, help="先頭N章のみ実行（試運転用）")
    parser.add_argument("--max-tokens", type=int, default=1024)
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
        print(f"Stats: {count_stats(chapters_done)}", flush=True)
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
        "<飲み会の席での本音のひと言（1〜5文の自然な日本語。行儀のいい感想文や英語・ローマ字名は禁止）>\n"
        "REASON: <スコアをつけた一言の理由（20〜40字程度の日本語）>\n"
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

        # Phase 1: 他の人の発言を見ずに、3人それぞれ黙って1次採点（スコア＋一言）
        pre_scores: dict[str, int] = {}
        pre_reasons: dict[str, str] = {}
        prev_final_scores: dict[str, int | None] = {}

        for p in PERSONAS:
            hist_block = build_history_context(history_summaries[p.id])
            prev_sc = history_summaries[p.id][-1][2] if history_summaries[p.id] else None
            prev_final_scores[p.id] = prev_sc
            prev_score_note = ""
            if history_summaries[p.id] and prev_sc is not None:
                prev_ch = history_summaries[p.id][-1][0]
                prev_score_note = (
                    f"前の章（{prev_ch}）のあなたのスコアは {prev_sc} でした。"
                    "前の章より良ければ上げてよく、悪ければ下げてください。\n"
                )
            pr, ps = silent_pre_score(
                model,
                tokenizer,
                p,
                ch_label,
                spec["summary"],
                excerpt_text,
                hist_block,
                prev_score_note,
            )
            pre_reasons[p.id] = pr
            pre_scores[p.id] = ps

        order, lead_reason = decide_speaking_order(idx, pre_scores, prev_final_scores)
        order_names = " -> ".join(p.short_name for p in order)
        pre_summary = ", ".join(f"{p.short_name}={pre_scores[p.id]}" for p in PERSONAS)
        print(
            f"\n=== [{idx + 1}/{target_count}] {ch_label} "
            f"(L{ex_s}-L{ex_e}, {len(excerpt_text)} chars, pre=[{pre_summary}], "
            f"order={order_names}, lead={lead_reason}) ===",
            flush=True,
        )

        # Phase 2: 決まった発言順で飲み会の掛け合い
        chapter_responses: dict[str, dict] = {}
        table_utterances: list[tuple[str, str]] = []

        for p in order:
            hist_block = build_history_context(history_summaries[p.id])
            prev_sc = prev_final_scores[p.id]
            prev_score_note = ""
            if history_summaries[p.id] and prev_sc is not None:
                prev_ch = history_summaries[p.id][-1][0]
                prev_score_note = (
                    f"前の章（{prev_ch}）のあなたのスコアは {prev_sc} でした。"
                    "前の章より良ければ上げてよく、悪ければ下げてください。\n"
                )

            own_pre_note = (
                f"【あなた自身の最初の直感メモ（他の人には見せていない）】\n"
                f"「{pre_reasons[p.id]}」\n"
                "※このメモにとらわれず、他の人の話を聞いて改めてシビアに1〜5を付け直してください（普通に面白いだけなら3、神回だけ5）。\n\n"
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
                "行儀のいい感想文はやめて、酒の席の自然な本音で日本語で話してください。\n"
                f"{hist_block}"
                f"今話題にしているのは「{ch_label}」です。\n\n"
                f"【{ch_label}のあらすじ】\n{spec['summary']}\n\n"
                f"【{ch_label}の抜粋】\n{excerpt_text}\n\n"
                f"{own_pre_note}"
                f"{banter_block}"
                f"{SCORE_SCALE}\n"
                f"{p.scoring_guide}\n"
                f"{prev_score_note}"
                "飲み会での本音トーク（1〜5文の日本語。英語の文やローマ字の人名は使わない）を書き、その直後に必ず\n"
                "REASON: <一言の理由（日本語）>\n"
                "SCORE: N（N は 1〜5 の整数）\n"
                "の2行を付けてください（マークダウンの太字などは付けない）。"
            )

            overlap_refs = list(past_comments[p.id]) + [utt for _, utt in table_utterances]
            # (is_bad_think_or_eng, has_streak, overlap_len, comment, reason, score, used_fallback)
            candidates: list[tuple[int, int, int, str, str, int | None, bool]] = []
            rewrites_used = 0
            rewrites_ov = 0
            rewrites_en = 0
            retry_note = ""
            use_thinking = True

            for attempt in range(MAX_RETRIES + 1):
                prompt_for_attempt = base_prompt + retry_note
                raw_reply, think_leaked = generate_text(
                    model,
                    tokenizer,
                    p,
                    chapter_format,
                    prompt_for_attempt,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temp,
                    enable_thinking=use_thinking,
                )
                comment, reason, score = parse_chapter_reply(raw_reply)
                used_fallback = False
                if score is None and not think_leaked:
                    used_fallback = True
                    fb_reason, score = ask_score_fallback(
                        model, tokenizer, p, ch_label, comment, prev_score_note
                    )
                    if not reason and fb_reason:
                        reason = fb_reason

                eng_issue = "思考漏れ（</think>未出力）" if think_leaked else check_english_issue(comment, reason)
                ov_len, ov_sub = find_max_overlap(comment, overlap_refs)
                streak_sub = find_streak_phrase(comment, past_comments[p.id], min_len=4)
                is_eng_bad = 1 if eng_issue is not None else 0
                has_streak = 1 if streak_sub is not None else 0

                if not think_leaked:
                    candidates.append(
                        (is_eng_bad, has_streak, ov_len, comment, reason, score, used_fallback)
                    )

                if eng_issue is None and ov_len < OVERLAP_THRESHOLD and streak_sub is None:
                    break

                if attempt < MAX_RETRIES:
                    rewrites_used += 1
                    reasons_list = []
                    if think_leaked:
                        rewrites_en += 1
                        use_thinking = False  # 思考漏れ時は思考なしで確実に日本語本文を出す
                        reasons_list.append(
                            "思考が長すぎて本文が出ませんでした。考え込まずにすぐ日本語で本音トーク・REASON・SCORE を出力してください。"
                        )
                    elif eng_issue is not None:
                        rewrites_en += 1
                        reasons_list.append(
                            f"英語・ローマ字混入（{eng_issue}）がありました。すべて自然な日本語で書き、仲間はケンジ・ミオ・ユカとカタカナで書いてください。"
                        )
                    if ov_len >= OVERLAP_THRESHOLD or streak_sub is not None:
                        rewrites_ov += 1
                        if ov_len >= OVERLAP_THRESHOLD:
                            reasons_list.append(
                                f"過去の発言や前の人の発言と重なる言い回し（{ov_sub}）がありました。そのフレーズは使わず別の表現で書いてください。"
                            )
                        if streak_sub is not None:
                            reasons_list.append(
                                f"3章連続で同じ語句（{streak_sub}）を使っています。口癖にならないよう別の言い回しに変えてください。"
                            )
                    print(
                        f"  [rewrite {rewrites_used}/{MAX_RETRIES}] {p.short_name}: "
                        f"eng={eng_issue}, ov={ov_len}, streak={streak_sub} -> regenerating",
                        flush=True,
                    )
                    retry_note = "\n\n※注意: " + " ".join(reasons_list)

            if not candidates:
                # 念のため思考なしで1回取得
                raw_reply, _ = generate_text(
                    model,
                    tokenizer,
                    p,
                    chapter_format,
                    base_prompt,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temp,
                    enable_thinking=False,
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
                ov_len, _ = find_max_overlap(comment, overlap_refs)
                candidates.append((0, 0, ov_len, comment, reason, score, used_fallback))

            # 英語・思考問題なし ＞ 3章連続語句なし ＞ 一致長が短い順 で最良候補を採用
            _, _, best_ov, comment, reason, score, used_fallback = min(
                candidates, key=lambda x: (x[0], x[1], x[2])
            )

            chapter_responses[p.id] = {
                "pre_score": pre_scores[p.id],
                "pre_reason": pre_reasons[p.id],
                "comment": comment,
                "reason": reason,
                "score": score,
                "fallback": used_fallback,
                "rewrites": rewrites_used,
                "rewrites_overlap": rewrites_ov,
                "rewrites_english": rewrites_en,
                "max_overlap": best_ov,
            }
            table_utterances.append((p.short_name, comment))
            past_comments[p.id].append(comment)
            history_summaries[p.id].append(
                (ch_label, make_summary_line(reason, comment), score)
            )

            mark = "*" if used_fallback else ""
            rw_tag = f" [rw={rewrites_used}(ov:{rewrites_ov},en:{rewrites_en}), ov={best_ov}]" if rewrites_used > 0 else ""
            print(
                f"[{p.short_name}] (pre:{pre_scores[p.id]}->{score}{mark}/5){rw_tag} "
                f"{comment} | REASON: {reason}",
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
            "lead_reason": lead_reason,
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
            "全体の感想: <飲み会の締めとして全26章を振り返る本音（2〜4文の日本語）>\n"
            "一番印象に残った章: <章名と理由（1〜2文の日本語）>\n"
            "ダンチェッカーのこと、正直どう思った？: <本音で1〜3文の日本語>\n"
            "好きな登場人物・苦手な登場人物: <それぞれ名前と一言理由（日本語）>\n"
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
                "飲み会の締めとして、以下の4点をあなたの視点から本音の日本語で答えてください。\n"
                "1. 全体の感想\n"
                "2. 一番印象に残った章\n"
                "3. ダンチェッカーのこと、正直どう思った？\n"
                "4. 好きな登場人物・苦手な登場人物"
            )
            reply, think_leaked = generate_text(
                model,
                tokenizer,
                p,
                final_format,
                user_prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temp,
            )
            if think_leaked or not reply:
                reply, _ = generate_text(
                    model,
                    tokenizer,
                    p,
                    final_format,
                    user_prompt,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temp,
                    enable_thinking=False,
                )
            final_responses[p.id] = reply
            print(f"[{p.short_name}]\n{reply}\n", flush=True)

        final_done = {"type": "final", "responses": final_responses}
        append_state(args.state, final_done)
        args.output.write_text(
            render_markdown(chapters_done, final_done, total_chapters),
            encoding="utf-8",
        )

    st = count_stats(chapters_done)
    print(f"\nStats: {st}", flush=True)
    print(f"Saved Markdown report to: {args.output}", flush=True)


if __name__ == "__main__":
    main()
