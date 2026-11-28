# humanlm-opinion 実験スクリプト集

スタンフォード大学（SNAP / Zou Lab）のユーザーシミュレータモデル [`snap-stanford/humanlm-opinion`](https://huggingface.co/snap-stanford/humanlm-opinion)（`Qwen3-8B` ベース）を、ローカルの **VRAM 12GB クラスの GPU（RTX 4070 等）で 4-bit 量子化（`transformers` + `bitsandbytes`）して動かす**ためのスクリプト集です。

## 収録スクリプト

- **`run.py`**: `HumanLM-Opinion` を単発で試す最小スクリプト。公式プロンプト形式（`<|The End of Persona|>` / `<response>`）で、任意のペルソナとトピックを食わせて推論できます。
- **`bookclub.py`**: 3人の架空の読者ペルソナ（SFオタク／理系学生／ハードSFが苦手な人）に小説の3場面を順に読ませ、感想の変化を Markdown にまとめるスクリプト。
- **`bookclub_full.py`**: 章一覧 JSONL を入力に、全章を通して3人の読者ペルソナに「あらすじ＋抜粋」を読ませ、感想・理由（`REASON`）・続きを読みたい度（`SCORE` 1〜5）を記録する全章版スクリプト。章ごとのチェックポイント追記による途中再開と、Markdown レポート＋スコア推移表の自動出力に対応しています。

## 前提環境

- CUDA 対応 GPU（VRAM 12GB 目安、4-bit 量子化で約 6〜7GB 使用）
- [`uv`](https://docs.astral.sh/uv/)（各スクリプトに PEP 723 メタデータを記載しているため、仮想環境の手動作成や `pip install` は不要です）
- 初回実行時に Hugging Face からモデル重み（約 16GB）が `~/.cache/huggingface` にダウンロードされます。

## 動かし方

### 1. 単発推論（`run.py`）

```sh
# 日本語プリセットで実行
uv run run.py --preset ja

# 英語プリセットで実行
uv run run.py --preset en

# 任意のペルソナとトピックを指定
uv run run.py \
  --persona "50代の喫茶店マスター。昔ながらの対面コミュニケーションを大事にしている。穏やかな口調。" \
  --context "リモートワークと週5出社、どっちがいいと思う？"
```

### 2. 全章版・架空の読者会（`bookclub_full.py`）

```sh
# 先頭2章だけ試運転
uv run bookclub_full.py --book /path/to/book.txt --limit 2

# 全章を実行（途中のチェックポイントがあれば自動で続きから再開）
uv run bookclub_full.py --book /path/to/book.txt
```

#### 主な引数

| 引数 | 必須 | 既定値 | 説明 |
|---|---:|---|---|
| `--book` | 必須 | — | 青空文庫形式の本文テキストファイル（ルビ `｜漢字《かな》` と注記 `［＃…］` は自動で除去） |
| `--chapters` | 任意 | `./hoshi_chapters.jsonl` | 章ごとの範囲とあらすじを定義した JSONL ファイル |
| `--state` | 任意 | `./bookclub_full_state.jsonl` | 途中再開用のチェックポイント JSONL |
| `--output` | 任意 | `./bookclub_hoshi_full.md` | 出力先の Markdown ファイル |
| `--limit` | 任意 | なし（全章） | 先頭 N 章のみ実行する（試運転用） |
| `--max-tokens` | 任意 | `768` | 1回あたりの最大生成トークン数 |
| `--temp` | 任意 | `0.6` | サンプリング温度 |

#### `--chapters` に渡す JSONL の形式

1行1章の JSON Lines 形式で用意します。行番号は `--book` の 1 始まり行番号です。抜粋が 3,000 字を超える場合は段落の切れ目で自動的にカットされます。

```json
{"chapter": "プロローグ", "lines": [5, 55], "excerpt": [33, 54], "summary": "この章のあらすじをここに書く。"}
{"chapter": "1", "lines": [56, 121], "excerpt": [105, 118], "summary": "第1章のあらすじ。"}
```

### 3. 3場面版（`bookclub.py`）

```sh
uv run bookclub.py --book /path/to/book.txt
```

## 注意事項（著作権・データについて）

- **このリポジトリには本の本文・抜粋・あらすじ・生成結果は一切含まれていません。**
- ご自身で所有している書籍データや、青空文庫など著作権の切れたテキストファイルを用意してご利用ください。

## ライセンス

- このリポジトリ内のスクリプトのライセンスは [MIT License](LICENSE) です。
- 使用する AI モデル（`snap-stanford/humanlm-opinion`）のライセンスおよび利用条件は、[Hugging Face のモデルページ](https://huggingface.co/snap-stanford/humanlm-opinion)に従ってください。
