# asrlance

複数の音声認識（ASR）モデルを、同じ音声・同じ指標で比較するベンチマークツールです。音声と正解テキストを入力に、文字誤り率（CER）・処理時間・CPU 使用率を計測します。対象は音声認識モデルを選定・評価する開発者・研究者です。

## 結果（本人音声50文）

同じ50文・同じ CER（句読点込み、文ごとの平均）で測った全モデルです。処理時間は1文あたりの推論時間です。

| モデル | 平均 CER | 推論/文 |
|---|---:|---:|
| **Cohere Transcribe 2 MLX 8bit**（2026-12） | **6.27%** | 0.11s |
| Nemotron 3.5 Transcribe MLX8 | 6.52% | 0.50s* |
| Cohere Transcribe 2 Nano MLX 8bit（2026-12） | 8.27% | **0.05s** |
| Qwen3-ASR 1.7B | 8.67% | 1.64s |
| Cohere Transcribe 03-2026 | 10.27% | 0.38s |
| Qwen3-ASR 0.6B | 11.02% | 1.14s |
| Whisper large-v3-turbo（MLX） | 12.38% | 0.28s |
| IBM granite-4.0-1b-speech | 13.31% | 1.53s |
| rinna/nue-asr | 13.85% | 1.40s |
| Kotoba-Whisper v2.0 | 17.12% | 0.77s |
| Gemma 4 E2B（audio） | 28.84%† | 1.70s |

\* 別スクリプトでの計測（暖機を除外）。他より条件差があるので目安。
† 1文の繰り返し暴走（CER 480%）を含む。除くと約19.2%。

- 最良は Cohere Transcribe 2（2B）で、Nemotron とほぼ同じ精度のまま約4倍速い。速い理由は、パラメータの大半が1回だけ動くエンコーダにあり、1トークンごとに動くデコーダが小さいこと。
- 順位は文の種類と表記の扱いで動く。短文・技術用語だけなら Qwen3-ASR 1.7B が上で、句読点を除くと Whisper turbo が上位に並ぶ。用途に合わせて評価する。
- 単一話者の50文での比較で、一般的な性能順位は保証しない。

詳細: [Cohere Transcribe 2 の評価（量子化別・単語登録の実験）](docs/cohere-transcribe-2-evaluation-20261210.md)／[Nemotron の評価](docs/nemotron-evaluation.md)／[各モデルの検証メモ・中央値・句読点除外](docs/benchmark-results.md)

## 結果（100発話・2026-10-31）

50文に既存の Koepus test 22件と確認済み28件を足した100件（651.7秒）での再測定です。Cohere Transcribe 2 はまだ測っていません。

| モデル | macro CER | micro CER | 秒/件 |
|---|---:|---:|---:|
| Whisper large-v3-turbo（MLX） | 12.49% | 9.45% | 0.32 |
| Qwen3-ASR 1.7B | 17.18% | 12.04% | 0.79 |
| Kotoba-Whisper v2.0 | 18.38% | 15.57% | 0.73 |
| Qwen3-ASR 0.6B | 18.99% | 14.40% | 0.71 |
| Cohere Transcribe 03-2026 | 19.30% | 13.27% | 0.27 |
| IBM granite-4.0-1b-speech | 21.04% | 14.98% | 1.30 |
| Nemotron MLX8 | 21.08% | 12.01% | 0.44 |
| rinna/nue-asr | 22.26% | 16.25% | 1.14 |
| Gemma 4 E2B | 70.83% | 43.82% | 1.43 |

macro は発話ごとの平均、micro は全文字をまとめた誤り率。短い発話への挿入が macro を大きく押し上げるので、両方を見る。

詳細: [内訳・条件・再現手順](docs/evaluation-100-20261031.md)／[集計CSV](docs/evaluation-100-results-20261031.csv)

## セットアップ

**前提**

- Python 3.10 以上
- macOS（Apple Silicon 推奨）または Linux
- 約2GB以上の空きメモリ（モデルにより異なる）

**インストール**

```bash
# リポジトリをクローン
git clone <repository-url>
cd asrlance

# 仮想環境を作成・有効化
python -m venv .venv
source .venv/bin/activate

# 依存パッケージをインストール
pip install -r requirement.txt
```

**uv を使用する場合:**

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirement.txt
```

## 使い方

```bash
# 1ファイル: python benchmark.py <音声> <正解テキスト> <モデル> [出力ファイル]
python benchmark.py ./audio.wav ./ground_truth.txt qwen17b result.txt

# ディレクトリ一括（<stem>.wav と <stem>.txt が対）。1モデルを1回だけロード
HF_HUB_DISABLE_XET=1 python batch_benchmark.py qwen17b my_voice_50 my_voice_50/result_qwen17b.csv
```

`gemma` と `cohere` は transformers のバージョン要件が異なるため**専用 venv** で実行します（[手順](docs/troubleshooting.md)）。

## 対応モデル

| エイリアス | モデル名 | 説明 |
|-----------|---------|------|
| `mlx` | MLX Whisper Large V3 Turbo | Apple Silicon 向け最適化版 |
| `whisper` | OpenAI Whisper Large V3 Turbo | オリジナル OSS 版 |
| `reazonspeech` | ReazonSpeech k2 | 日本語特化モデル (159M params) |
| `funasr` | FunASR SenseVoiceSmall | 多言語対応モデル (234M params, 日本語含む) |
| `moonshine` | Moonshine Japanese Base | Flavors of Moonshine の日本語特化モデル (58M params) |
| `kotoba` | Kotoba-Whisper v2.0 | ReazonSpeech で蒸留した日本語特化 Whisper (large-v3 より 6.3x 高速) |
| `nue` | rinna/nue-asr | HuBERT + GPT-NeoX ハイブリッド, ReazonSpeech v1 (19,000時間) で学習 |
| `qwen` | Qwen3-ASR 0.6B | Alibaba Qwen の多言語 ASR (52言語対応, 日本語含む) |
| `qwen17b` | Qwen3-ASR 1.7B | Qwen3-ASR の 1.7B 版。0.6B と同一インターフェース (`qwen-asr` パッケージ) |
| `granite` | IBM granite-4.0-1b-speech | IBM の多言語 ASR (1B, 日本語含む6言語, OpenASR leaderboard 平均 WER 5.52) |
| `gemma` | Gemma 4 E2B (audio) | Google の音声入力対応マルチモーダル LLM。transformers>=5.1・専用 venv |
| `cohere2` / `cohere2nano`（`-clean`） | Cohere Transcribe 2 / 2 Nano | transformers main（Python 3.11+、専用 venv）で実行。`-clean` は transcript_mode=clean |
| `cohere2-mlx-{bf16,8bit,6bit}` / `cohere2nano-mlx-{bf16,8bit,6bit}` | Cohere Transcribe 2 / 2 Nano（MLX） | mlx-audio 0.6.10（専用 venv）で mlx-community の変換済みモデルを実行 |
| `cohere` | Cohere Transcribe (cohere-transcribe-03-2026) | Cohere Labs の専用 ASR (2B)。transformers>=5.4・専用 venv・gated（HF 認証が必要）|

## 評価指標

### CER（Character Error Rate / 文字誤り率）

正解テキストと認識結果の文字単位での誤り率を示す指標です。レーベンシュタイン距離を用いて計算されます。

```
CER = (挿入 + 削除 + 置換) / 正解文字数 × 100 [%]
```

- **0%**: 完全一致
- **低いほど良い**: 認識精度が高い
- 空白文字は比較前に除去されます

## プロジェクト構成

```
asrlance/
├── benchmark.py       # ベンチマーク実行スクリプト（メイン）
├── fileRecognizer.py  # 音声認識処理モジュール
├── main.py            # エントリーポイント（未使用）
├── requirement.txt    # 依存パッケージ一覧
├── batch_benchmark.py # 1モデルを1回ロードして複数音声を一括評価
├── pyproject.toml     # プロジェクト設定
├── my_voice/ my_voice_30/ my_voice_50/  # 自声データ（音声・結果CSVは git 管理外）
└── docs/              # 詳細な結果・調査・トラブルシューティング
```

## ドキュメント

- [docs/benchmark-results.md](docs/benchmark-results.md) — 全ベンチマーク結果とモデル別の検証メモ
- [docs/future-candidates.md](docs/future-candidates.md) — 今後の追加候補モデル
- [docs/troubleshooting.md](docs/troubleshooting.md) — 環境構築・専用 venv・トラブル対処
