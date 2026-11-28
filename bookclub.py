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
DEFAULT_OUTPUT_PATH = Path("/home/onoue/src/humanlm-opinion/bookclub_hoshi.md")


@dataclass(frozen=True)
class SceneSpec:
    id: str
    title: str
    chapter: str
    start_line: int  # 1-indexed inclusive
    end_line: int    # 1-indexed inclusive
    summary: str


@dataclass(frozen=True)
class PersonaSpec:
    id: str
    name: str
    role: str
    profile: str


SCENES: list[SceneSpec] = [
    SceneSpec(
        id="scene1",
        title="場面1：プロローグ（月面の荒野で巨人コリエルと歩く場面）",
        chapter="プロローグ",
        start_line=7,
        end_line=38,
        summary=(
            "意識を取り戻した主人公が、真っ暗な星々の下の荒廃した岩場で、"
            "青い宇宙服の巨人コリエルに励まされ支えられながら「ゴーダ」を目指して歩き続ける冒頭シーン。"
        ),
    ),
    SceneSpec(
        id="scene2",
        title="場面2：第5章後半（月面の洞窟で見つかった5万年前の死体「チャーリー」）",
        chapter="第5章",
        start_line=236,
        end_line=255,
        summary=(
            "コールドウェルがハント博士とグレイに、月面の絶壁の洞窟で発見された宇宙服姿の死体"
            "「チャーリー」の写真を見せ、彼が5万年以上前に死んでいたという衝撃の事実を告げるシーン。"
        ),
    ),
    SceneSpec(
        id="scene3",
        title="場面3：第8章中盤（進行会議：ダンチェッカー教授 vs ハント博士の進化論・比較解剖学の激論）",
        chapter="第8章",
        start_line=466,
        end_line=485,
        summary=(
            "ナヴコム司令部の進行会議で、生物学者ダンチェッカー教授が臼歯や内臓構造の比較解剖学から"
            "「収斂進化はあり得ず、チャーリーは地球人だ」と断言し、物理学者ハントが反論を仕掛ける議論シーン。"
        ),
    ),
]


PERSONAS: list[PersonaSpec] = [
    PersonaSpec(
        id="sf_geek",
        name="ケンジ（SFオタク）",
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
  必ず自然な日本語で返信する（3〜5文程度）""",
    ),
    PersonaSpec(
        id="science_student",
        name="ミオ（理系の学生）",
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
  必ず自然な日本語で返信する（3〜5文程度）""",
    ),
    PersonaSpec(
        id="non_hard_sf",
        name="ユカ（ハードSFが苦手な人）",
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
  必ず自然な日本語で返信する（3〜5文程度）""",
    ),
]


def clean_aozora(text: str) -> str:
    # ｜親文字《ルビ》 -> 親文字
    text = re.sub(r"｜([^《]+)《[^》]+》", r"\1", text)
    # 念のため｜なしの《ルビ》も除去
    text = re.sub(r"《[^》]+》", "", text)
    # ［＃注記］を除去
    text = re.sub(r"［＃[^］]+］", "", text)
    return text.strip()


def extract_scene_text(lines: list[str], spec: SceneSpec) -> str:
    chunk = lines[spec.start_line - 1 : spec.end_line]
    cleaned = [clean_aozora(line) for line in chunk]
    return "\n".join(line for line in cleaned if line)


def build_system_prompt(persona: PersonaSpec) -> str:
    return (
        "You are a real human user participating in a casual book club. "
        "Your name is HUMAN. You will be given your persona information below "
        "and you respond honestly in Japanese to the book excerpt or question.\n\n"
        f"Your persona:\n{persona.profile}\n<|The End of Persona|>\n\n"
        "## Task and Output format:\n"
        "<response>\n"
        "<HUMAN's actual written comment in Japanese, without meta-explanations.>\n"
        "</response>"
    )


def extract_response(raw_output: str) -> str:
    # enable_thinking=True ではプロンプト末尾に <think> が入るため、
    # 出力側には </think> のみが現れる
    if "</think>" in raw_output:
        text = raw_output.split("</think>", 1)[1]
    else:
        text = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL)
    match = re.search(r"<response>(.*?)(?:</response>|$)", text, flags=re.DOTALL)
    if match:
        result = match.group(1).strip()
    else:
        result = re.sub(r"^\s*response\s*\n+", "", text, flags=re.IGNORECASE).strip()
    return result


def generate_comment(
    model,
    tokenizer,
    persona: PersonaSpec,
    user_content: str,
    max_new_tokens: int = 1024,
    temperature: float = 0.6,
) -> str:
    messages = [
        {"role": "system", "content": build_system_prompt(persona)},
        {"role": "user", "content": user_content},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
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
    return extract_response(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="HumanLM 架空の読者会（星を継ぐもの）")
    parser.add_argument("--book", type=Path, default=DEFAULT_BOOK_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temp", type=float, default=0.6)
    args = parser.parse_args()

    lines = args.book.read_text(encoding="utf-8").splitlines()
    scene_texts: dict[str, str] = {
        s.id: extract_scene_text(lines, s) for s in SCENES
    }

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

    # history[persona.id] = list of (scene_title, comment)
    history: dict[str, list[tuple[str, str]]] = {p.id: [] for p in PERSONAS}
    scene_results: dict[str, dict[str, str]] = {s.id: {} for s in SCENES}

    for scene in SCENES:
        excerpt = scene_texts[scene.id]
        print(f"\n=== {scene.title} ({len(excerpt)} chars) ===", flush=True)
        for persona in PERSONAS:
            prev_block = ""
            if history[persona.id]:
                prev_lines = [
                    f"- {st}: 「{cm}」" for st, cm in history[persona.id]
                ]
                prev_block = (
                    "【ここまでの場面を読んだあなたの感想】\n"
                    + "\n".join(prev_lines)
                    + "\n\n"
                )

            prompt = (
                f"読書会の課題図書は J・P・ホーガン『星を継ぐもの』です。\n"
                f"{prev_block}"
                f"今回読むのは「{scene.title}」です。\n"
                f"以下の本文を読んで、あなたの率直な感想を日本語で述べてください。"
                f"前の場面から気持ちや印象が変わった点があれば、それも自然に触れてください。\n\n"
                f"--- 本文 ---\n{excerpt}\n--- 本文ここまで ---"
            )
            comment = generate_comment(
                model, tokenizer, persona, prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temp,
            )
            history[persona.id].append((scene.title, comment))
            scene_results[scene.id][persona.id] = comment
            print(f"[{persona.name}] {comment}", flush=True)

    print("\n=== 全体を通した感想 ===", flush=True)
    final_results: dict[str, str] = {}
    for persona in PERSONAS:
        prev_lines = [f"- {st}: 「{cm}」" for st, cm in history[persona.id]]
        prompt = (
            "『星を継ぐもの』の3つの場面を読み終えました。\n"
            "【これまでのあなたの感想】\n"
            + "\n".join(prev_lines)
            + "\n\n"
            "全体を通しての感想を一言（2〜4文程度）で述べてください。\n"
            "「この先も続きを読みたいか」「どの場面で引き込まれたか、あるいは脱落しかけたか」に触れてください。"
        )
        final_comment = generate_comment(
            model, tokenizer, persona, prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temp,
        )
        final_results[persona.id] = final_comment
        print(f"[{persona.name}] {final_comment}", flush=True)

    # Markdown 出力（本文抜粋は含めない）
    md_lines = [
        "# 架空の読者会：『星を継ぐもの』（J・P・ホーガン）",
        "",
        f"- **使用モデル**: `{MODEL_ID}`（4-bit NF4 / `transformers` + `bitsandbytes`）",
        "- **参加者**:",
    ]
    for p in PERSONAS:
        md_lines.append(f"  - **{p.name}**（{p.role}）")

    md_lines.extend(["", "## 抜粋した3場面の記録", ""])
    md_lines.append("| 場面 | 章 | 行範囲（元テキスト） | クリーニング後文字数 |")
    md_lines.append("|---|---|---|---|")
    for s in SCENES:
        md_lines.append(
            f"| {s.title} | {s.chapter} | L{s.start_line}–L{s.end_line} | {len(scene_texts[s.id])}字 |"
        )

    for s in SCENES:
        md_lines.extend([
            "",
            f"## {s.title}",
            "",
            f"> **場面の要約**（{s.chapter} L{s.start_line}–L{s.end_line} / {len(scene_texts[s.id])}字）: {s.summary}",
            "",
        ])
        for p in PERSONAS:
            md_lines.append(f"### {p.name}")
            md_lines.append("")
            md_lines.append(scene_results[s.id][p.id])
            md_lines.append("")

    md_lines.extend(["## 全体を通した感想（まとめ）", ""])
    for p in PERSONAS:
        md_lines.append(f"### {p.name}")
        md_lines.append("")
        md_lines.append(final_results[p.id])
        md_lines.append("")

    args.output.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nSaved report to: {args.output}", flush=True)


if __name__ == "__main__":
    main()
