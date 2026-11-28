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

PRESCORE_SCALE = (
    "採点基準（1〜5の整数）: "
    "1＝ここで本を閉じたい / "
    "2＝退屈・引っかかる・惰性で読む / "
    "3＝普通（まずまず） / "
    "4＝続きが気になる / "
    "5＝今すぐ次の章を読みたい"
)

BANTER_SCORE_SCALE = (
    "採点基準（1〜5の整数）: "
    "1＝ここで本を閉じたい / "
    "2＝退屈・引っかかる・惰性で読む / "
    "3＝普通（まずまず） / "
    "4＝続きが気になる / "
    "5＝今すぐ次の章を読みたい。"
    "前の章と比べて、良ければ上げ、退屈なら遠慮なく下げる。"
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
            "あなたの採点傾向: 測定やデータ解析の筋道・装置の発想・プロジェクトの回し方が光る章は4〜5。"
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
            "あなたの採点傾向: 科学的推論や進化論の議論が鋭く納得感がある章は4〜5。"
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
            "あなたの採点傾向: 登場人物の感情やドラマ、ハントとダンチェッカー等の関係性が面白い章は4〜5。"
            "専門用語の説明や長い会議が続く章は遠慮なく1〜3に下げる。"
        ),
    ),
]

PERSONA_BY_ID: dict[str, PersonaSpec] = {p.id: p for p in PERSONAS}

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
    </think> も <response> も存在せず英語の思考で始まっている場合は think_leaked=True を返す。
    """
    if "</think>" in raw_output:
        text = raw_output.split("</think>", 1)[1]
    elif "<response>" in raw_output:
        text = raw_output.split("<response>", 1)[1]
    else:
        stripped = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL).strip()
        if re.match(
            r"^(?:Okay|Let'?s|First|The user|Looking at|Alright|Hmm|Wait|So,)\b",
            stripped,
            flags=re.IGNORECASE,
        ):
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

    m_name = re.search(r"(?<![A-Za-z])(?:Kenji|Mio|Yuka)(?![A-Za-z])", full, flags=re.IGNORECASE)
    if m_name:
        return f"ローマ字名（{m_name.group(0)}）"

    m_eng = re.search(r"[A-Za-z]+(?:[\s,.;:!?\'\"/\-]+[A-Za-z]+){3,}", full)
    if m_eng:
        snippet = m_eng.group(0)[:30]
        return f"英単語4語以上連続（{snippet}）"

    jp_chars = len(re.findall(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]", full))
    total_chars = len(re.findall(r"[A-Za-z0-9\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]", full))
    if total_chars > 0 and (jp_chars / total_chars) < 0.60:
        return f"かな・漢字割合が6割未満（{jp_chars}/{total_chars}={jp_chars/total_chars:.0%}）"

    return None


def longest_common_substring(a: str, b: str) -> str:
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


def find_streak_phrase(
    candidate: str,
    past_comments: list[str],
    min_len: int = 4,
) -> str | None:
    """同じ人の直近2章の感想（計3章連続）すべてに出現する4文字以上の語句を検出する。"""
    if len(past_comments) < 2:
        return None
    c_norm = re.sub(r"[\s、。！？「」『』（）()・….,!?]+", "", candidate)
    p1 = re.sub(r"[\s、。！？「」『』（）()・….,!?]+", "", past_comments[-1])
    p2 = re.sub(r"[\s、。！？「」『』（）()・….,!?]+", "", past_comments[-2])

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
            if len(re.findall(r"[\u30a0-\u30ff\u4e00-\u9fff]", sub)) >= 2:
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
    cand_norm = re.sub(r"\s+", "", candidate)
    best_sub = ""
    for ref in references:
        ref_norm = re.sub(r"\s+", "", ref)
        sub = longest_common_substring(cand_norm, ref_norm)
        if len(sub) > len(best_sub):
            best_sub = sub
    return len(best_sub), best_sub


def get_digit_token_ids(tokenizer) -> dict[int, list[int]]:
    """'1'〜'5'（先頭スペース付きや全角の単一トークン変種を含む）のトークンID集合を返す。"""
    fullwidth = {1: "１", 2: "２", 3: "３", 4: "４", 5: "５"}
    mapping: dict[int, list[int]] = {}
    for i in range(1, 6):
        s = str(i)
        ids: set[int] = set()
        for variant in (s, f" {s}", fullwidth[i]):
            toks = tokenizer.encode(variant, add_special_tokens=False)
            if len(toks) == 1:
                ids.add(toks[0])
        mapping[i] = sorted(ids)
    return mapping


def score_from_logits(
    model,
    tokenizer,
    prefix_text: str,
    digit_token_ids: dict[int, list[int]],
) -> tuple[float, int, dict[str, float]]:
    """
    prefix_text（末尾が 'SCORE: '）に対して 1 回 forward し、
    次トークン logits から '1'〜'5' の確率を正規化して期待値 E と argmax と p_1〜p_5 を返す。
    """
    inputs = tokenizer([prefix_text], return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
    next_logits = outputs.logits[0, -1, :].float()
    probs_all = torch.softmax(next_logits, dim=-1)

    raw_p: dict[int, float] = {}
    for i in range(1, 6):
        raw_p[i] = sum(probs_all[tid].item() for tid in digit_token_ids[i])

    z = sum(raw_p.values())
    if z <= 0.0:
        norm_p = {i: 0.2 for i in range(1, 6)}
    else:
        norm_p = {i: raw_p[i] / z for i in range(1, 6)}

    expected = round(sum(i * norm_p[i] for i in range(1, 6)), 2)
    argmax_sc = max(range(1, 6), key=lambda i: norm_p[i])
    probs_dict = {str(i): round(norm_p[i], 4) for i in range(1, 6)}
    return expected, argmax_sc, probs_dict


def silent_pre_score(
    model,
    tokenizer,
    digit_token_ids: dict[int, list[int]],
    persona: PersonaSpec,
    ch_label: str,
    summary: str,
    excerpt_text: str,
    temperature: float = 0.65,
    dump_prompt_path: Path | None = None,
) -> tuple[str, float, int, dict[str, float]]:
    """
    完全に独立した 1 次採点（過去の感想・前章スコア・他人の発言は一切渡さない）。
    1) 思考ありで REASON を生成し 'SCORE:' の直前で止める
    2) 'SCORE: ' を末尾に付けて 1 回 forward し、logits から 1〜5 の期待値 E と p_1〜p_5 を計算する
    """
    messages = [
        {
            "role": "system",
            "content": (
                f"You are {persona.name}.\n"
                f"{persona.profile}\n\n"
                "Think briefly about this chapter on its own, then output in Japanese ONLY:\n"
                "<response>\n"
                "REASON: <この章への率直な一言（15〜35字の日本語）>\n"
                "SCORE: <1〜5の整数1文字>\n"
                "</response>"
            ),
        },
        {
            "role": "user",
            "content": (
                f"『星を継ぐもの』の「{ch_label}」を読んだ直後の、この章単体への率直な第一印象をメモしてください。\n\n"
                f"【{ch_label}のあらすじ】\n{summary}\n\n"
                f"【{ch_label}の抜粋】\n{excerpt_text}\n\n"
                f"{PRESCORE_SCALE}\n"
                f"{persona.scoring_guide}\n"
                "以下の形式で出力してください：\n"
                "REASON: <一言の理由（日本語）>\n"
                "SCORE: N（N は 1〜5 の整数）"
            ),
        },
    ]

    prompt_think = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if dump_prompt_path is not None:
        dump_prompt_path.write_text(prompt_think, encoding="utf-8")

    def _gen_until_score(enable_thinking: bool, max_tokens: int) -> tuple[str, str, bool]:
        pt = (
            prompt_think
            if enable_thinking
            else tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        inputs = tokenizer([pt], return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.9,
                stop_strings=["SCORE:", "SCORE："],
                tokenizer=tokenizer,
            )
        out_ids = gen_ids[0][len(inputs.input_ids[0]) :]
        raw = tokenizer.decode(out_ids, skip_special_tokens=True)
        cleaned, leaked = strip_think(raw)
        return pt, raw, leaked or not cleaned

    used_prompt, raw_gen, failed = _gen_until_score(enable_thinking=True, max_tokens=512)
    if failed:
        used_prompt, raw_gen, _ = _gen_until_score(enable_thinking=False, max_tokens=96)

    # raw_gen の末尾にある SCORE: / SCORE： 以降を整形し、必ず "SCORE: " で終わるプレフィックスを作る
    cut = re.split(r"SCORE\s*[:：]", raw_gen, maxsplit=1, flags=re.IGNORECASE)[0].rstrip()
    prefix_for_logits = used_prompt + cut + "\nSCORE: "

    expected, argmax_sc, probs_dict = score_from_logits(
        model, tokenizer, prefix_for_logits, digit_token_ids
    )

    cleaned_for_reason, _ = strip_think(cut)
    comment_part, reason, _ = parse_chapter_reply(cleaned_for_reason)
    if not reason:
        reason = make_summary_line("", comment_part, limit=35)

    return reason, expected, argmax_sc, probs_dict


def decide_speaking_order(
    chapter_idx: int,
    pre_expected: dict[str, float],
    running_avgs: dict[str, float | None],
) -> tuple[list[PersonaSpec], str]:
    """
    発言順を決める:
    - プロローグ（前章なし）: 3.0 からいちばん離れている人（|E - 3.0| が大きい順）、同点は順送り
    - 第1章以降: それまでの章の自分の期待値平均との差の絶対値 |E - avg| が大きい順、
      同点なら |E - 3.0| が大きい順、それでも同点なら順送り
    """
    def sort_key(p: PersonaSpec) -> tuple[float, float, int]:
        rot_pos = (PERSONAS.index(p) - chapter_idx) % len(PERSONAS)
        e = pre_expected[p.id]
        extremity = abs(e - 3.0)
        avg = running_avgs.get(p.id)
        if chapter_idx == 0 or avg is None:
            return (0.0, -round(extremity, 4), rot_pos)
        delta_abs = abs(e - avg)
        return (-round(delta_abs, 4), -round(extremity, 4), rot_pos)

    ordered = sorted(PERSONAS, key=sort_key)
    lead = ordered[0]
    lead_e = pre_expected[lead.id]
    lead_avg = running_avgs.get(lead.id)

    if chapter_idx == 0 or lead_avg is None:
        diff3 = lead_e - 3.0
        sign = f"+{diff3:.2f}" if diff3 >= 0 else f"{diff3:.2f}"
        lead_reason = f"{lead.short_name} {lead_e:.2f}（初回・3との差 {sign}）"
    else:
        diff = lead_e - lead_avg
        sign = f"+{diff:.2f}" if diff >= 0 else f"{diff:.2f}"
        lead_reason = f"{lead.short_name} {lead_e:.2f}（いつもより {sign}）"
    return ordered, lead_reason


def ask_score_fallback(
    model,
    tokenizer,
    persona: PersonaSpec,
    ch_label: str,
    comment: str,
    prev_score_note: str,
) -> tuple[str, int | None]:
    """本番感想でスコアが抜けたときだけ、思考なしで REASON と SCORE を補完する。"""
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
                f"{BANTER_SCORE_SCALE}\n"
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
    base = re.sub(r"\s+", " ", reason).strip()
    if not base:
        base = re.sub(r"\s+", " ", comment).strip()
    if len(base) > limit:
        return base[: limit - 1] + "…"
    return base


def build_history_context(
    history_summaries: list[tuple[str, str, float]],
) -> str:
    """本番感想用：自分の過去の感想は原文を入れず、各章1行の要約＋期待値スコアだけで渡す。"""
    if not history_summaries:
        return ""
    lines = ["【これまでのあなたの評価メモ（章ごとの要約とスコア）】"]
    for ch_label, summary_line, sc in history_summaries:
        lines.append(f"- {ch_label}（{sc:.2f}/5）: {summary_line}")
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


def collect_conformity_events(chapters_done: dict[int, dict]) -> list[dict]:
    events: list[dict] = []
    for idx in sorted(chapters_done.keys()):
        rec = chapters_done[idx]
        ch_label = format_chapter_label(rec["chapter"])
        order = rec.get("order") or [p.id for p in PERSONAS]
        for pos, pid in enumerate(order):
            r = rec["responses"][pid]
            pre_arg = r.get("pre_argmax")
            spoken = r.get("spoken_score")
            if pre_arg is not None and spoken is not None and spoken != pre_arg:
                prior = [
                    f"{PERSONA_BY_ID[prev_pid].short_name}({rec['responses'][prev_pid].get('spoken_score')})"
                    for prev_pid in order[:pos]
                ]
                events.append({
                    "chapter": ch_label,
                    "persona": PERSONA_BY_ID[pid].short_name,
                    "persona_id": pid,
                    "position": pos + 1,
                    "after": "・".join(prior) if prior else "（口火・1番目）",
                    "pre_argmax": pre_arg,
                    "spoken_score": spoken,
                    "direction": "↑" if spoken > pre_arg else "↓",
                    "delta": spoken - pre_arg,
                })
    return events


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
    conf_events = collect_conformity_events(chapters_done)
    conf_per = {p.id: 0 for p in PERSONAS}
    for ev in conf_events:
        conf_per[ev["persona_id"]] += 1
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
        "conf_total": len(conf_events),
        "conf_per": conf_per,
        "conf_events": conf_events,
    }


def render_markdown(
    chapters_done: dict[int, dict],
    final_done: dict | None,
    total_chapters: int,
) -> str:
    st = count_stats(chapters_done)
    md: list[str] = [
        "# 架空の読者会あとの飲み会（全章版・v7）：『星を継ぐもの』（J・P・ホーガン）",
        "",
        f"- **使用モデル**: `{MODEL_ID}`（4-bit NF4 / `transformers` + `bitsandbytes`）",
        f"- **収録章数**: {len(chapters_done)} / {total_chapters} 章",
        "- **形式**: 完全独立の1次採点（logits から 1〜5 の期待値 E を算出）→ 自分の平均からの乖離が最大の人が口火を切って掛け合い",
        f"- **1次採点基準**: {PRESCORE_SCALE}",
        f"- **本番スコア・フォールバック回数**: {st['fb_total']} 回",
        f"- **書き直し回数**: 計 {st['rw_total']} 回（一致・3章連発: {st['rw_ov_total']} 回 / 英語・ローマ字: {st['rw_en_total']} 回）",
        f"- **掛け合いでの同調（1次最頻 ≠ 本番口頭スコア）**: {st['conf_total']} 回",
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
            e_val = resp["score"]
            pre_arg = resp.get("pre_argmax")
            spoken = resp.get("spoken_score")
            fb = resp.get("fallback", False)
            rw = int(resp.get("rewrites", 0))
            pre_reason = resp.get("pre_reason", "")
            reason = resp.get("reason", "")
            probs = resp.get("pre_probs", {})
            probs_str = " ".join(f"{k}:{probs.get(k, 0):.2f}" for k in ("1", "2", "3", "4", "5"))

            notes = [f"1次最頻 {pre_arg}", f"本番口頭 {spoken}{'*' if fb else ''}"]
            if pre_arg is not None and spoken is not None and spoken != pre_arg:
                notes.append(f"同調変化 {pre_arg}→{spoken}")
            if rw > 0:
                notes.append(f"書き直し{rw}回")
            md.append(f"### {p.name}（期待値: {e_val:.2f} / {'・'.join(notes)}）")
            md.append("")
            md.append(resp["comment"])
            md.append("")
            if pre_reason:
                md.append(f"- **1次採点メモ**（{probs_str}）: {pre_reason}")
            if reason:
                md.append(f"- **本番スコア理由**: {reason}")
            md.append("")

    if final_done is not None:
        md.extend(["## 飲み会の締め：全体の感想・ダンチェッカー評・好き嫌い", ""])
        for p in PERSONAS:
            md.append(f"### {p.name}")
            md.append("")
            md.append(final_done["responses"][p.id])
            md.append("")

    # 1. 期待値の推移表（最終スコア）
    md.extend(["## 続きを読みたい度の推移：1次採点の期待値（最終スコア）", ""])
    header = "| 章 | 口火 | " + " | ".join(p.short_name for p in PERSONAS) + " |"
    sep = "|---|---|" + "|".join("---:" for _ in PERSONAS) + "|"
    md.append(header)
    md.append(sep)
    for idx in sorted(chapters_done.keys()):
        rec = chapters_done[idx]
        ch_label = format_chapter_label(rec["chapter"])
        lead_reason = rec.get("lead_reason", "-")
        vals = [f"{rec['responses'][p.id]['score']:.2f}" for p in PERSONAS]
        md.append(f"| {ch_label} | {lead_reason} | " + " | ".join(vals) + " |")

    # 2. 本番で口にした点数の表（1次最頻との比較）
    md.extend(["", "## 本番で口にした点数（1次最頻 → 本番）", ""])
    md.append("※ 1次最頻（argmax）と変わった箇所は `A→B` で表記。")
    md.append("")
    md.append("| 章 | " + " | ".join(p.short_name for p in PERSONAS) + " |")
    md.append("|---|" + "|".join("---:" for _ in PERSONAS) + "|")
    for idx in sorted(chapters_done.keys()):
        rec = chapters_done[idx]
        ch_label = format_chapter_label(rec["chapter"])
        cells = []
        for p in PERSONAS:
            r = rec["responses"][p.id]
            pa = r.get("pre_argmax")
            sp = r.get("spoken_score")
            if pa is not None and sp is not None and sp != pa:
                cells.append(f"**{pa}→{sp}**")
            else:
                cells.append(str(sp) if sp is not None else "-")
        md.append(f"| {ch_label} | " + " | ".join(cells) + " |")

    # 3. 同調の一覧と回数
    md.extend(["", "## 同調の一覧（掛け合いで点数を変えたケース）", ""])
    conf_breakdown = " / ".join(f"{p.short_name}: {st['conf_per'][p.id]}回" for p in PERSONAS)
    md.append(f"- **同調合計**: {st['conf_total']} 回（{conf_breakdown}）")
    md.append("")
    if st["conf_events"]:
        md.append("| 章 | 変更した人 | 発言順 | 直前の発言者（口頭スコア） | 1次最頻 → 本番 |")
        md.append("|---|---|---:|---|---:|")
        for ev in st["conf_events"]:
            sign = f"+{ev['delta']}" if ev["delta"] > 0 else str(ev["delta"])
            md.append(
                f"| {ev['chapter']} | {ev['persona']} | {ev['position']}番目 | {ev['after']} | "
                f"{ev['pre_argmax']} → {ev['spoken_score']} ({sign}) |"
            )
    else:
        md.append("（該当なし）")

    lead_breakdown = " / ".join(f"{p.short_name}: {st['lead_per'][p.id]}回" for p in PERSONAS)
    fb_breakdown = " / ".join(f"{p.short_name}: {st['fb_per'][p.id]}回" for p in PERSONAS)
    rw_ov_breakdown = " / ".join(f"{p.short_name}: {st['rw_ov_per'][p.id]}回" for p in PERSONAS)
    rw_en_breakdown = " / ".join(f"{p.short_name}: {st['rw_en_per'][p.id]}回" for p in PERSONAS)
    md.extend([
        "",
        "## 統計サマリー",
        "",
        f"- **口火の内訳**: {lead_breakdown}",
        f"- **本番フォールバック合計**: {st['fb_total']} 回（{fb_breakdown}）",
        f"- **書き直し合計**: {st['rw_total']} 回（一致・3章連発: {st['rw_ov_total']} 回 [{rw_ov_breakdown}] / 英語・ローマ字: {st['rw_en_total']} 回 [{rw_en_breakdown}]）",
        "",
    ])

    return "\n".join(md)


def main() -> None:
    parser = argparse.ArgumentParser(description="HumanLM 全章版・架空の読者会あとの飲み会（v7）")
    parser.add_argument("--book", type=Path, required=True, help="青空文庫形式の本文テキストファイル")
    parser.add_argument("--chapters", type=Path, default=DEFAULT_CHAPTERS_PATH)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--limit", type=int, default=None, help="先頭N章のみ実行（試運転用）")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temp", type=float, default=0.65)
    parser.add_argument(
        "--dump-prescore-ch",
        type=int,
        default=None,
        help="指定インデックス章（0始まり、例: 第2章=2）の1次採点プロンプト全文をファイルに書き出す（検証用）",
    )
    parser.add_argument(
        "--dump-prescore-path",
        type=Path,
        default=SCRIPT_DIR / "debug_prescore_prompt.txt",
        help="--dump-prescore-ch の出力先ファイル",
    )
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
    digit_token_ids = get_digit_token_ids(tokenizer)
    print(f"Digit token IDs: {digit_token_ids}", flush=True)

    # history_summaries[pid] = list of (ch_label, summary_line, expected_score)
    history_summaries: dict[str, list[tuple[str, str, float]]] = {p.id: [] for p in PERSONAS}
    past_comments: dict[str, list[str]] = {p.id: [] for p in PERSONAS}

    for idx in sorted(chapters_done.keys()):
        rec = chapters_done[idx]
        ch_label = format_chapter_label(rec["chapter"])
        for p in PERSONAS:
            r = rec["responses"][p.id]
            history_summaries[p.id].append(
                (ch_label, make_summary_line(r.get("reason", ""), r["comment"]), float(r["score"]))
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

        # Phase 1: 完全独立の 1 次採点（過去履歴・前章スコア・他人の発言は一切渡さない）
        pre_expected: dict[str, float] = {}
        pre_argmax: dict[str, int] = {}
        pre_probs: dict[str, dict[str, float]] = {}
        pre_reasons: dict[str, str] = {}
        running_avgs: dict[str, float | None] = {}

        for p_i, p in enumerate(PERSONAS):
            prev_es = [item[2] for item in history_summaries[p.id]]
            running_avgs[p.id] = (sum(prev_es) / len(prev_es)) if prev_es else None

            dump_path = None
            if args.dump_prescore_ch is not None and idx == args.dump_prescore_ch and p_i == 0:
                dump_path = args.dump_prescore_path

            pr, pe, pa, pp = silent_pre_score(
                model,
                tokenizer,
                digit_token_ids,
                p,
                ch_label,
                spec["summary"],
                excerpt_text,
                temperature=args.temp,
                dump_prompt_path=dump_path,
            )
            pre_reasons[p.id] = pr
            pre_expected[p.id] = pe
            pre_argmax[p.id] = pa
            pre_probs[p.id] = pp

        order, lead_reason = decide_speaking_order(idx, pre_expected, running_avgs)
        order_names = " -> ".join(p.short_name for p in order)
        pre_summary = ", ".join(
            f"{p.short_name}={pre_expected[p.id]:.2f}(arg={pre_argmax[p.id]})" for p in PERSONAS
        )
        print(
            f"\n=== [{idx + 1}/{target_count}] {ch_label} "
            f"(L{ex_s}-L{ex_e}, {len(excerpt_text)} chars, pre=[{pre_summary}], "
            f"order={order_names}, lead={lead_reason}) ===",
            flush=True,
        )

        # Phase 2: 決まった発言順で飲み会の掛け合い（最終スコアは 1 次期待値 pre_expected を採用）
        chapter_responses: dict[str, dict] = {}
        table_utterances: list[tuple[str, str]] = []

        for p in order:
            hist_block = build_history_context(history_summaries[p.id])
            prev_score_note = ""
            if history_summaries[p.id]:
                prev_ch, _, prev_e = history_summaries[p.id][-1]
                prev_score_note = (
                    f"前の章（{prev_ch}）のあなたのスコアは {prev_e:.2f} でした。\n"
                )

            own_pre_note = (
                "【あなた自身の最初の直感メモ（他の人には見せていない）】\n"
                f"「{pre_reasons[p.id]}」\n\n"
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
                f"{BANTER_SCORE_SCALE}\n"
                f"{p.scoring_guide}\n"
                f"{prev_score_note}"
                "飲み会での本音トーク（1〜5文の日本語。英語の文やローマ字の人名は使わない）を書き、その直後に必ず\n"
                "REASON: <一言の理由（日本語）>\n"
                "SCORE: N（N は 1〜5 の整数）\n"
                "の2行を付けてください（マークダウンの太字などは付けない）。"
            )

            overlap_refs = list(past_comments[p.id]) + [utt for _, utt in table_utterances]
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
                comment, reason, spoken_score = parse_chapter_reply(raw_reply)
                used_fallback = False
                if spoken_score is None and not think_leaked:
                    used_fallback = True
                    fb_reason, spoken_score = ask_score_fallback(
                        model, tokenizer, p, ch_label, comment, prev_score_note
                    )
                    if not reason and fb_reason:
                        reason = fb_reason

                eng_issue = (
                    "思考漏れ（</think>未出力）"
                    if think_leaked
                    else check_english_issue(comment, reason)
                )
                ov_len, ov_sub = find_max_overlap(comment, overlap_refs)
                streak_sub = find_streak_phrase(comment, past_comments[p.id], min_len=4)
                is_eng_bad = 1 if eng_issue is not None else 0
                has_streak = 1 if streak_sub is not None else 0

                if not think_leaked:
                    candidates.append(
                        (is_eng_bad, has_streak, ov_len, comment, reason, spoken_score, used_fallback)
                    )

                if eng_issue is None and ov_len < OVERLAP_THRESHOLD and streak_sub is None:
                    break

                if attempt < MAX_RETRIES:
                    rewrites_used += 1
                    reasons_list = []
                    if think_leaked:
                        rewrites_en += 1
                        use_thinking = False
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
                comment, reason, spoken_score = parse_chapter_reply(raw_reply)
                used_fallback = False
                if spoken_score is None:
                    used_fallback = True
                    fb_reason, spoken_score = ask_score_fallback(
                        model, tokenizer, p, ch_label, comment, prev_score_note
                    )
                    if not reason and fb_reason:
                        reason = fb_reason
                ov_len, _ = find_max_overlap(comment, overlap_refs)
                candidates.append((0, 0, ov_len, comment, reason, spoken_score, used_fallback))

            _, _, best_ov, comment, reason, spoken_score, used_fallback = min(
                candidates, key=lambda x: (x[0], x[1], x[2])
            )

            # 最終スコアは 1 次採点の期待値（pre_expected）を採用
            chapter_responses[p.id] = {
                "score": pre_expected[p.id],
                "pre_expected": pre_expected[p.id],
                "pre_argmax": pre_argmax[p.id],
                "pre_probs": pre_probs[p.id],
                "pre_reason": pre_reasons[p.id],
                "spoken_score": spoken_score,
                "comment": comment,
                "reason": reason,
                "fallback": used_fallback,
                "rewrites": rewrites_used,
                "rewrites_overlap": rewrites_ov,
                "rewrites_english": rewrites_en,
                "max_overlap": best_ov,
            }
            table_utterances.append((p.short_name, comment))
            past_comments[p.id].append(comment)
            history_summaries[p.id].append(
                (ch_label, make_summary_line(reason, comment), pre_expected[p.id])
            )

            conf_tag = (
                f" [同調:{pre_argmax[p.id]}->{spoken_score}]"
                if spoken_score is not None and spoken_score != pre_argmax[p.id]
                else ""
            )
            rw_tag = f" [rw={rewrites_used}(ov:{rewrites_ov},en:{rewrites_en})]" if rewrites_used > 0 else ""
            print(
                f"[{p.short_name}] (E={pre_expected[p.id]:.2f}, arg={pre_argmax[p.id]}, spoken={spoken_score}){conf_tag}{rw_tag} "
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
                hist_lines.append(f"- {ch_label}（{sc:.2f}/5）: {summary_line}")
            user_prompt = (
                "『星を継ぐもの』をプロローグからエピローグまで全26章語り終えた、飲み会の締めです。\n"
                "【全章を通じたあなたの評価メモと期待値スコアの推移】\n"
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
    print(f"\nStats: fb={st['fb_total']}, rw={st['rw_total']}(ov:{st['rw_ov_total']},en:{st['rw_en_total']}), conf={st['conf_total']}, lead={st['lead_per']}", flush=True)
    print(f"Saved Markdown report to: {args.output}", flush=True)


if __name__ == "__main__":
    main()
