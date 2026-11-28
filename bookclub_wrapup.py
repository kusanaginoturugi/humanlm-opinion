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
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import bookclub_full as bf  # noqa: E402

DEFAULT_STATE_PATH = SCRIPT_DIR / "bookclub_full_state_v7.jsonl"
DEFAULT_OUTPUT_PATH = SCRIPT_DIR / "bookclub_wrapup_v7.md"

CHARACTER_CANDIDATES = (
    "ハント、ダンチェッカー、コールドウェル、グレイ、"
    "リン・ガーランド、ショーン、ヴァレリヤ、コリエル、チャーリー"
)


def build_wrapup_system_prompt(persona: bf.PersonaSpec, format_instruction: str) -> str:
    return (
        "You are a real human user at the very end of a late-night drinking party (飲み会の終盤) "
        "after finishing a book club. You have had a few drinks and are completely done being polite or diplomatic. "
        "Speak with blunt, unfiltered honesty in natural Japanese. "
        "NEVER give wishy-washy balanced takes (do not say 〜だけど〜, バランスが良い, まあ認める, etc.). "
        "Commit clearly to whether you liked or hated something first, then explain why with a concrete scene. "
        "Always write in Japanese and never use English sentences or romaji names like Kenji/Mio/Yuka.\n\n"
        f"Your persona:\n{persona.profile}\n<|The End of Persona|>\n\n"
        f"## Task and Output format:\n{format_instruction}"
    )


def generate_wrapup(
    model,
    tokenizer,
    persona: bf.PersonaSpec,
    format_instruction: str,
    user_content: str,
    max_new_tokens: int = 1024,
    temperature: float = 0.75,
    enable_thinking: bool = True,
) -> tuple[str, bool]:
    messages = [
        {"role": "system", "content": build_wrapup_system_prompt(persona, format_instruction)},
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
    return bf.strip_think(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="HumanLM 飲み会の締め・本音タイム（v7 state 読み込み）")
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--takes", type=int, default=3, help="1人あたりの生成回数")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temp", type=float, default=0.75)
    args = parser.parse_args()

    chapters_done, _ = bf.load_state(args.state)
    if not chapters_done:
        raise SystemExit(f"No chapter records found in {args.state}")

    # 各人の v7 各章1行要約＋期待値スコアを構築
    history_lines_by_persona: dict[str, list[str]] = {p.id: [] for p in bf.PERSONAS}
    for idx in sorted(chapters_done.keys()):
        rec = chapters_done[idx]
        ch_label = bf.format_chapter_label(rec["chapter"])
        for p in bf.PERSONAS:
            r = rec["responses"][p.id]
            e_val = float(r["score"])
            summary_line = bf.make_summary_line(
                r.get("pre_reason") or r.get("reason", ""),
                r["comment"],
                limit=48,
            )
            history_lines_by_persona[p.id].append(f"- {ch_label}（{e_val:.2f}/5）: {summary_line}")

    print(f"Loading model once: {bf.MODEL_ID}", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(bf.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        bf.MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )

    wrapup_format = (
        "<response>\n"
        "①全体の感想: <酔いが回った本音で2〜4文。どっちつかず禁止、具体的な場面を一つ挙げる>\n"
        "②一番印象に残った章: <章名と具体的な場面・理由を1〜2文>\n"
        "③ダンチェッカーのこと、正直どう思った？: <まず好きか嫌いか／ムカついたかを言い切ってから、具体的な場面を挙げて本音で2〜3文>\n"
        "④好きな登場人物と苦手な登場人物: <必ず登場人物の名前を1人ずつ挙げ、それぞれ一言理由>\n"
        "</response>"
    )

    results: dict[str, list[dict]] = {p.id: [] for p in bf.PERSONAS}

    for p in bf.PERSONAS:
        print(f"\n================ {p.name} ================", flush=True)
        hist_str = "\n".join(history_lines_by_persona[p.id])
        base_prompt = (
            "『星を継ぐもの』を全26章語り終えた飲み会の終盤です。酔いも回って、もう取り繕わない本音タイムです。\n\n"
            "【あなたが各章でつけた期待値スコアと一言メモ】\n"
            f"{hist_str}\n\n"
            "以下の4つの質問に、遠慮ゼロの本音で答えてください。\n"
            "①全体の感想\n"
            "②一番印象に残った章\n"
            "③ダンチェッカーのこと、正直どう思った？\n"
            "④好きな登場人物と苦手な登場人物\n\n"
            "【厳守ルール】\n"
            "- どっちつかずのまとめ（〜だけど〜、バランスが良い、まあ認める、一長一短など）は禁止。好きか嫌いか、面白かったかムカついたかをまず言い切ってから理由を述べること。\n"
            "- 具体的な場面を最低一つ挙げること。\n"
            f"- 好き・苦手な登場人物は必ず人間・登場人物から選ぶこと（候補: {CHARACTER_CANDIDATES}。ほかの登場人物を挙げてもよいが、文字・装置・説明などの物や概念は不可）。\n"
            "- すべて自然な日本語で書き、英語の文やローマ字名は使わないこと。"
        )

        prev_takes_text: list[str] = []
        for take_idx in range(1, args.takes + 1):
            candidates: list[tuple[int, int, str]] = []
            rewrites_ov = 0
            rewrites_en = 0
            retry_note = ""
            use_thinking = True

            for attempt in range(bf.MAX_RETRIES + 1):
                raw_reply, think_leaked = generate_wrapup(
                    model,
                    tokenizer,
                    p,
                    wrapup_format,
                    base_prompt + retry_note,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temp,
                    enable_thinking=use_thinking,
                )
                eng_issue = (
                    "思考漏れ（</think>未出力）"
                    if think_leaked
                    else bf.check_english_issue(raw_reply, "")
                )
                ov_len, ov_sub = bf.find_max_overlap(raw_reply, prev_takes_text)
                is_eng_bad = 1 if eng_issue is not None else 0

                if not think_leaked and raw_reply:
                    candidates.append((is_eng_bad, ov_len, raw_reply))

                if eng_issue is None and ov_len < bf.OVERLAP_THRESHOLD:
                    break

                if attempt < bf.MAX_RETRIES:
                    reasons = []
                    if think_leaked:
                        rewrites_en += 1
                        use_thinking = False
                        reasons.append("思考が長すぎました。考え込まずすぐ日本語で4項目を出力してください。")
                    elif eng_issue is not None:
                        rewrites_en += 1
                        reasons.append(f"英語・ローマ字混入（{eng_issue}）がありました。すべて自然な日本語で書いてください。")
                    if ov_len >= bf.OVERLAP_THRESHOLD:
                        rewrites_ov += 1
                        reasons.append(f"前のテイクと重なる言い回し（{ov_sub}）がありました。別の切り口・表現で書き直してください。")
                    print(
                        f"  [take {take_idx} rewrite {attempt + 1}/{bf.MAX_RETRIES}] "
                        f"eng={eng_issue}, ov={ov_len} -> regenerating",
                        flush=True,
                    )
                    retry_note = "\n\n※注意: " + " ".join(reasons)

            if not candidates:
                raw_reply, _ = generate_wrapup(
                    model,
                    tokenizer,
                    p,
                    wrapup_format,
                    base_prompt,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temp,
                    enable_thinking=False,
                )
                ov_len, _ = bf.find_max_overlap(raw_reply, prev_takes_text)
                candidates.append((0, ov_len, raw_reply))

            _, best_ov, best_reply = min(candidates, key=lambda x: (x[0], x[1]))
            prev_takes_text.append(best_reply)
            results[p.id].append({
                "take": take_idx,
                "text": best_reply,
                "rewrites_overlap": rewrites_ov,
                "rewrites_english": rewrites_en,
                "max_overlap": best_ov,
            })
            print(f"\n--- Take {take_idx} (rw_ov={rewrites_ov}, rw_en={rewrites_en}, ov={best_ov}) ---", flush=True)
            print(best_reply, flush=True)

    # Markdown 出力
    md: list[str] = [
        "# 飲み会の締め・本音タイム（v7 ベース／各3テイク）：『星を継ぐもの』",
        "",
        f"- **使用モデル**: `{bf.MODEL_ID}`（4-bit NF4）",
        f"- **参照 state**: `{args.state.name}`（全{len(chapters_done)}章の期待値スコア・1行メモを使用）",
        f"- **生成設定**: 1人 {args.takes} テイク / `temperature={args.temp}` / どっちつかず禁止・具体的な場面必須・登場人物候補明示",
        "",
    ]
    for p in bf.PERSONAS:
        md.append(f"## {p.name}（{p.role}）")
        md.append("")
        for item in results[p.id]:
            rw_note = f"（書き直し: 一致{item['rewrites_overlap']} / 英語{item['rewrites_english']}）"
            md.append(f"### Take {item['take']} {rw_note}")
            md.append("")
            md.append(item["text"])
            md.append("")

    args.output.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved wrap-up report to: {args.output}", flush=True)


if __name__ == "__main__":
    main()
