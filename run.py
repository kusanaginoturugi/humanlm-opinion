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
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "snap-stanford/humanlm-opinion"

PRESETS = {
    "en": {
        "persona": """Demographics:
  age group: 30s-40s software engineer living in Tokyo
Interests:
  Linux, CLI tools, custom keyboards, practical workflows
Values:
  Prioritizes quiet focus time and practical efficiency over office politics
  Dislikes unnecessary meetings and performative work culture
Communication:
  Direct, concise, pragmatic, slightly dry humor
  Avoids corporate buzzwords and overly polite filler""",
        "context": (
            "My company just announced a strict 5-day return-to-office mandate starting next month, "
            "saying it's for 'culture and collaboration', even though our team has been fully remote "
            "for 3 years with higher output than ever. Am I overreacting for immediately updating my resume?"
        ),
    },
    "ja": {
        "persona": """Demographics:
  30〜40代のエンジニア、東京在住
Interests:
  Linux、CLI ツール、自作キーボード、実用的な道具づくり
Values:
  形式だけの会議や同調圧力より、静かに集中できる時間と実用性を重視する
  理屈に合わないルールには冷めている
Communication:
  結論ファーストで簡潔、フランクで率直な口調
  過剰な敬語や建前を嫌う。日本語で返信する""",
        "context": (
            "うちの会社、フルリモートで3年間ずっと業績も良かったのに、"
            "来月から『カルチャーと連携強化のため』って理由で原則週5出社に戻すって言い出した。"
            "すぐ転職活動始めようとしてるのってやりすぎかな？"
        ),
    },
}


def build_system_prompt(persona: str) -> str:
    return (
        "You are a real human user. Your name is HUMAN. "
        "You will be given your persona information below and you respond to any given context "
        "such as posts and messages.\n\n"
        f"Your persona:\n{persona}\n<|The End of Persona|>\n\n"
        "## Task and Output format:\n"
        "<response>\n"
        "<HUMAN's actual written comment or reply text.>\n"
        "</response>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HumanLM-Opinion (4-bit) locally.")
    parser.add_argument("--preset", choices=PRESETS.keys(), default="ja")
    parser.add_argument("--persona", type=str, help="Override persona text")
    parser.add_argument("--context", type=str, help="Override context/post text")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temp", type=float, default=0.4)
    args = parser.parse_args()

    persona = args.persona or PRESETS[args.preset]["persona"]
    context = args.context or PRESETS[args.preset]["context"]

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

    messages = [
        {"role": "system", "content": build_system_prompt(persona)},
        {"role": "user", "content": context},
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
            max_new_tokens=args.max_tokens,
            do_sample=True,
            temperature=args.temp,
            no_repeat_ngram_size=4,
            stop_strings=["</response>"],
            tokenizer=tokenizer,
        )

    output_ids = generated_ids[0][len(model_inputs.input_ids[0]) :]
    print(tokenizer.decode(output_ids, skip_special_tokens=True))


if __name__ == "__main__":
    main()
