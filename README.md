# asrlance

複数の音声認識（ASR）モデルを、同じ音声・同じ指標で比較するベンチマークツールです。音声と正解テキストを入力に、文字誤り率（CER）・処理時間・CPU 使用率を計測します。対象は音声認識モデルを選定・評価する開発者・研究者です。

## Cohere Transcribe 2 / 2 Nano（2026-12-10）

2026-12-07 公開の Cohere Transcribe 2（2B）と 2 Nano（450M）を、以前の本人音声50文（下の「Nemotron追加比較」「以前の8モデル比較」と同じ50文・同じ CER）で測りました。

| 構成 | 平均 CER | 中央値 | 完全一致 | 平均推論/文 | ピークメモリ |
|---|---:|---:|---:|---:|---:|
| **Cohere Transcribe 2 MLX 8bit** | **6.27%** | 3.94% | 16/50 | **0.114s** | 5.4GB |
| Cohere Transcribe 2（transformers MPS） | 6.41% | 3.94% | 16/50 | 0.280s | 6.6GB |
| Cohere Transcribe 2 Nano MLX 8bit | 8.27% | 6.12% | 10/50 | 0.050s | 2.4GB |
| 参考: Nemotron MLX8（2026-10-29） | 6.52% | — | — | 0.498s | 33.08GiB* |
| 参考: Qwen3-ASR 1.7B（2026-10） | 8.67% | 7.41% | 11/50 | 1.64s | — |
| 参考: 旧 Cohere Transcribe 03-2026（今回再測定、以前と同値） | 10.27% | 7.29% | 6/50 | 0.41s | — |

- 2B は50文で最小の CER。Nemotron MLX8 とほぼ同じ精度で、約4.4倍速い（計測スクリプトが異なるので倍率は目安）。*Nemotron は MLX allocator peak で、他は process の peak footprint。
- 速さの主因は、パラメータの92%が1回だけ動くエンコーダにあり、1トークンごとに動くデコーダが約1.5億パラメータと小さいこと。
- 固有の語彙はプロンプトでは渡せないが、デコード時に登録語のトークン列へ加点する方式は、無関係な文を変えずに固有名詞を直せた（上限側の小規模実験）。
- 100発話セットでは未測定。

[MLX 量子化別の表・速さの分析・単語登録の実験・再現手順](docs/cohere-transcribe-2-evaluation-20261210.md)

## 最新の比較：100発話・10構成（2026-10-31）

以前の本人音声50件＋既存Koepus test22件＋今回選んだ確認済み28件、計100件・651.703秒を全10構成で再測定しました。追加分は3セッションの一部で、全録音を投入していません。音声・正解文は非公開です。

| 構成 | macro CER | micro CER | 平均秒/件 | RTF |
|---|---:|---:|---:|---:|
| Whisper large-v3-turbo MLX | 12.49% | 9.45% | 0.315 | 0.0484 |
| Qwen3-ASR 1.7B | 17.18% | 12.04% | 0.794 | 0.1218 |
| Kotoba Whisper v2.0 | 18.38% | 15.57% | 0.733 | 0.1125 |
| Qwen3-ASR 0.6B | 18.99% | 14.40% | 0.706 | 0.1084 |
| Cohere Transcribe | 19.30% | 13.27% | 0.272 | 0.0418 |
| Granite 4.0 1B Speech | 21.04% | 14.98% | 1.295 | 0.1988 |
| Nemotron MLX8 | 21.08% | 12.01% | 0.439 | 0.0673 |
| Nue ASR | 22.26% | 16.25% | 1.141 | 0.1751 |
| Nemotron BF16/MPS | 23.20% | 12.94% | 3.302 | 0.5067 |
| Gemma 4 E2B | 70.83% | 43.82% | 1.433 | 0.2199 |

macroは発話ごとの平均、microは全文字をまとめた誤り率です。句読点も数え、短い参照への挿入はmacroへ強く影響します。単一話者・既存レビュー状態に基づく比較で、一般的な性能順位を保証しません。

[旧50／既存22／追加28の内訳・FT分離・条件・再現手順](docs/evaluation-100-20261031.md)／[集計CSV](docs/evaluation-100-results-20261031.csv)。以前の測定は以下に履歴として残します。

## Nemotron追加比較（2026-10-29測定）

| 構成 | macro CER | micro CER | 平均推論/文 | RTF | GPUメモリ指標 |
|---|---:|---:|---:|---:|---:|
| Nemotron参照 BF16/MPS | 6.96% | 7.24% | 3.309s | 0.4005 | 64.57GiB |
| Nemotron改良 MLX8 | **6.52%** | 6.93% | 0.498s | 0.0603 | 33.08GiB |
| Whisper large-v3-turbo MLX | 12.38% | 12.40% | **0.288s** | 0.0349 | 2.31GiB |
| Qwen3-ASR1.7B MPS | 8.67% | 9.11% | 0.902s | 0.1092 | 5.62GiB |

同じ50発話を4構成で再測定し、Nemotron MLX8が最小CERでした。以前のローカル実測を掲載した値で、新CLIでの再測定ではありません。量子化・prompt・backendの条件差、メモリ指標、独立holdoutでない制限は[評価と実行手順](docs/nemotron-evaluation.md)、詳細数値は[CSV](docs/nemotron-results-20261029.csv)を参照してください。通常CLIで `nemotron-stock` / `nemotron-mlx8` を選択できます。

## 以前の8モデル比較（50文・2026-10）

| 順位 | モデル | 平均 CER | 中央値 | 推論時間/文 |
|---|---|---|---|---|
| 1 | **Qwen3-ASR 1.7B** | **8.67%** | 7.41% | 1.64s |
| 2 | Cohere Transcribe | 10.27% | 7.29% | 0.38s |
| 3 | Qwen3-ASR 0.6B | 11.02% | 8.71% | 1.14s |
| 4 | Whisper large-v3-turbo (MLX) | 12.38% | 10.79% | **0.28s** |
| 5 | IBM granite-4.0-1b-speech | 13.31% | 9.76% | 1.53s |
| 6 | rinna/nue-asr | 13.85% | 7.90% | 1.40s |
| 7 | Kotoba-Whisper v2.0 | 17.12% | 13.18% | 0.77s |
| 8 | Gemma 4 E2B (audio) | 28.84%※ | 17.88% | 1.70s |

※ 1文で同じ文字列を繰り返す暴走（CER 480%）を含む。除くと約 19.2%。

**以前の50件比較での所見**

- **以前の8モデル内では Qwen3-ASR 1.7B が最良**（8.67%）。短文・英単語・固有名詞に強い。
- **速度重視なら Whisper turbo (MLX) か Cohere**（0.28〜0.38s/文）。Cohere は精度も2位（中央値は 1.7B と同等）。
- **上位2つの差は小さく、文の種類で逆転する**。20文のみなら Qwen 1.7B が圧勝（6.48% vs 11.81%）、30文のみなら Cohere が1位（9.25% vs 10.13%）。
- **句読点を除くと Whisper turbo が Qwen 1.7B に並ぶ**（6.77% vs 6.63%）。表記の癖で順位が動くので、用途に合わせて評価する。
- Gemma 4 E2B は実用圏だが暴走が出る。MLX(mlx-vlm) 経路は精度が約8倍悪化するので使わない。

20文／30文の個別結果・モデル別の検証メモ・句読点除外の表は **[docs/benchmark-results.md](docs/benchmark-results.md)**。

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
| `gemma` | Gemma 4 E2B (audio) | Google のネイティブ音声入力マルチモーダル LLM (E2B = effective 2B)。**Google 公式の transformers 実装**で実行（transformers>=5.1 必須・専用 venv）|
| `cohere2` / `cohere2nano`（`-clean`） | Cohere Transcribe 2 / 2 Nano | transformers main（Python 3.11+、専用 venv）で実行。`-clean` は transcript_mode=clean |
| `cohere2-mlx-{bf16,8bit,6bit}` / `cohere2nano-mlx-{bf16,8bit,6bit}` | Cohere Transcribe 2 / 2 Nano（MLX） | mlx-audio 0.6.10（専用 venv）で mlx-community の変換済みモデルを実行 |
| `cohere` | Cohere Transcribe (cohere-transcribe-03-2026) | Cohere Labs の専用 ASR (2B, Fast-Conformer encoder-decoder, Apache 2.0, 14言語)。OpenASR(英語) 平均 WER 5.42 で公開当時 SOTA。**transformers 公式実装**で実行（transformers>=5.4 必須・専用 venv、gated 要 HF 認証）|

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
