# Cohere Transcribe 2 / 2 Nano の検証（2026-12-10）

2026-12-07 公開の `CohereLabs/cohere-transcribe-2.0`（2B）と `CohereLabs/cohere-transcribe-2.0-nano`（450M）を、自声50文（`my_voice_50/`、20文＋30文）で測った。条件は[50文の統合評価](benchmark-results.md)と同じ（`batch_benchmark.py`、同じ CER 計算、MPS fp16、`language="ja"`、greedy、`max_new_tokens=256`）。

## 結果

| モデル | 平均 CER | 中央値 | 完全一致 | CER≤30% | 句読点除外の平均 | 平均推論時間 | ロード（ウォーム） | ピークメモリ |
|---|---|---|---|---|---|---|---|---|
| **Cohere Transcribe 2（2B）** | **6.41%** | **3.94%** | **16/50** | 49/50 | **5.26%** | 0.28s | 3.9s | 6.6GB |
| Cohere Transcribe 2 Nano（450M） | 8.92% | 6.12% | 10/50 | 48/50 | 7.27% | **0.14s** | 3.5s | 3.1GB |
| 参考: Qwen3-ASR 1.7B（2026-10 計測） | 8.67% | 7.41% | 11/50 | 48/50 | 6.63% | 1.64s | 13.4s | — |
| 参考: Cohere Transcribe 03-2026（今回再計測） | 10.27% | 7.29% | 6/50 | 49/50 | 7.83% | 0.41s | 10.8s | — |
| 参考: Whisper large-v3-turbo MLX（2026-10 計測） | 12.38% | 10.79% | 0/50 | 49/50 | 6.77% | 0.28s | 1.4s | — |

- 平均推論時間は1文あたり（初回のウォームアップ込み）。ピークメモリは `/usr/bin/time -l` の peak memory footprint。
- 旧 Cohere を今回の環境で再計測し、2026-10 の値（10.27% / 7.83%）と完全一致したことを確認した。速度も 0.38s → 0.41s で同等なので、過去の参考値と比較できる。
- 句読点除外は Unicode の句読点カテゴリ（P*）を正解・認識結果の両方から除いて同じ CER で再計算した値。過去表の値（Cohere 7.83 / Qwen 1.7B 6.63 / Whisper 6.77）を同じ手順で再現できることを確認した。

内訳（平均 CER、20文 / 30文）: Cohere 2 8.17 / 5.23、Nano 12.87 / 6.29、Qwen 1.7B 6.48 / 10.13、旧 Cohere 11.81 / 9.25。

文ごとの比較（CER が低い文数 / 高い文数）: Cohere 2 は Qwen 1.7B に 31勝7敗、旧 Cohere に 35勝4敗。Nano は Qwen 1.7B に 24勝14敗、旧 Cohere に 27勝10敗。

## 観察

- **Cohere Transcribe 2（2B）は 50文の平均・中央値・完全一致・句読点除外のすべてで最良**。これまで1位の Qwen3-ASR 1.7B より平均で 2.3pt 低く、速度は約6倍速い（0.28s/文）。
- 20文（短文・技術用語）だけなら Qwen 1.7B（6.48%）がまだ上で、Cohere 2 は 8.17%。30文（長めの会話調）では 5.23% と大差で1位。
- **Nano は Qwen 1.7B とほぼ同じ精度（8.92% vs 8.67%）で、約12倍速く、メモリは約3GB**。30文では 6.29% と Qwen 1.7B より良いが、20文の固有名詞で崩れる（「Anthropic の Claude」→「アンスロピッツのツロード」で CER 60.5%）。
- 残る失点の多くは表記揺れ: 漢数字→算用数字（二〇二五年→2025年）、漢字→仮名（今日→きょう、明日→あした）。2B でも「OpenAI」→「オープンAI」、「Claude」→「クロード」が出る。
- `transcript_mode="clean"` は日本語ではほぼ効かない。2B は50文すべて verbatim と同じ出力、Nano も違いは2文（送り仮名など）だけ。
- 無音5秒・白色雑音（-50dB / -30dB）・50Hz ハム＋雑音の合成音声4種では、両モデルとも空文字を返した（ハルシネーションなし）。

## 再現手順

```bash
# Python 3.11+ と transformers main が必要なので専用 venv を作る
uv venv -p 3.12 ~/cohere2-venv
VIRTUAL_ENV=~/cohere2-venv uv pip install "transformers[torch,audio] @ git+https://github.com/huggingface/transformers" accelerate soundfile psutil
# モデル: cohere2 | cohere2-clean | cohere2nano | cohere2nano-clean
HF_HUB_DISABLE_XET=1 ~/cohere2-venv/bin/python batch_benchmark.py cohere2 my_voice_50 my_voice_50/result_cohere2.csv
```

MLX 版:

```bash
uv venv -p 3.12 ~/cohere2-mlx-venv
VIRTUAL_ENV=~/cohere2-mlx-venv uv pip install "mlx-audio==0.6.10" soundfile psutil
# モデル: cohere2-mlx-{bf16,8bit,6bit} | cohere2nano-mlx-{bf16,8bit,6bit}
HF_HUB_DISABLE_XET=1 ~/cohere2-mlx-venv/bin/python batch_benchmark.py cohere2-mlx-8bit my_voice_50 my_voice_50/result_cohere2-mlx-8bit.csv
# 単語登録の実験（出力 CSV には認識文が入るので repo 外に出す）
~/cohere2-mlx-venv/bin/python experimental/cohere2_vocab/run_mlx.py mlx-community/cohere-transcribe-2.0-8bit my_voice_50 <repo外の出力dir>
```

計測時の環境: transformers 5.28.0.dev0（git main）、torch 2.15.0、mlx-audio 0.6.10、Python 3.12、Apple Silicon（MPS / MLX）。両リポとも gated ではなかった。

## MLX 版（mlx-audio 0.6.10）

mlx-community の変換済みモデルを `mlx-audio==0.6.10`（`cohere_asr_v2` 対応版）で、同じ50文・同じ CER で測った。`language="ja"`、`transcript_mode="verbatim"`、greedy。

| 構成 | 平均 CER | 中央値 | 完全一致 | 句読点除外 | 平均推論時間 | ピークメモリ |
|---|---|---|---|---|---|---|
| 2B transformers MPS fp16（上表） | 6.41% | 3.94% | 16/50 | 5.26% | 0.280s | 6.6GB |
| 2B MLX bf16 | 6.33% | 3.94% | 16/50 | 5.18% | 0.131s | 6.8GB |
| **2B MLX 8bit** | **6.27%** | 3.94% | 16/50 | 5.12% | **0.114s** | 5.4GB |
| 2B MLX 6bit | 5.69% | 2.78% | 17/50 | 4.48% | 0.113s | 4.9GB |
| Nano transformers MPS fp16（上表） | 8.92% | 6.12% | 10/50 | 7.27% | 0.137s | 3.1GB |
| Nano MLX bf16 | 8.72% | 6.12% | 10/50 | 7.22% | 0.063s | 3.1GB |
| **Nano MLX 8bit** | 8.27% | 6.12% | 10/50 | 6.79% | **0.050s** | 2.4GB |
| Nano MLX 6bit | 8.33% | 6.00% | 11/50 | 6.62% | 0.050s | 2.8GB |

- MLX は transformers + MPS の約2.2〜2.7倍速く、精度は落ちない。
- 6bit が 8bit より良く見えるのは2文の入れ替わり（きょう→今日、Github→GitHub）だけで、差は誤差の範囲。量子化で精度が上がったとは言えない。
- ピークメモリは Python プロセス全体の peak memory footprint（ロード時を含む）。
- 参考: 同じ50文の Nemotron MLX8（[nemotron-evaluation.md](nemotron-evaluation.md)）は macro CER 6.52%・0.498s/文・モデル 33GB。**2B MLX 8bit は CER がほぼ同じ（6.27%）で約4.4倍速く、モデルは約2.6GB**。ただし Nemotron の計測は暖機を除いた別 harness なので、速度の倍率は目安。

## なぜ速いのか

2B MLX 8bit で1文あたりの時間を分けて測ると、エンコード（特徴量計算＋エンコーダ）0.076s、デコード 0.040s（平均31トークン、1トークン約1.2ms）だった（`experimental/cohere2_vocab/run_mlx.py`）。

| | Cohere Transcribe 2（2B） | Nano | Nemotron 3.5 Transcribe 30B-A4B |
|---|---|---|---|
| エンコーダ | Conformer 48層・幅1280（約19.7億） | 24層・幅768（約3.6億） | 32層・幅1280（＋話者分離用31層） |
| デコーダ | Transformer 8層・幅1024（約1.5億） | 4層（約0.85億） | Nemotron-H MoE LLM（総30B、1トークンあたり約3〜4B が動く） |
| 語彙 | 16,384 | 16,384 | 131,072 |
| 音声の渡し方 | デコーダがクロスアテンションで参照 | 同左 | 音声埋め込みを LLM の入力列に並べて前処理（prefill） |

- **パラメータの92%がエンコーダにあり、エンコーダは1回の並列計算で終わる**（8倍の間引きで 80ms/フレーム）。
- **1トークンごとに回るデコーダは約1.5億パラメータしかない**。Nemotron は1トークンごとに数十億パラメータ規模の LLM を回すので、生成1トークンあたりの重み読み出しが1桁以上多い。Apple Silicon の逐次生成はメモリ帯域で律速されるため、この差がほぼそのまま速度差になる。
- Nemotron は音声フレームと長い指示プロンプトを LLM の入力列として前処理する。Cohere は音声をエンコーダだけで処理し、デコーダの入力は特殊トークン6個のプロンプトだけ。
- 旧版（03-2026）とエンコーダの規模は同じ。v2 のデコーダは GQA（KV ヘッド 4）・SwiGLU に変わり、FFN も 4096→3072 に縮んだ。今回の 0.41s→0.28s（transformers）の短縮はこの差と実装の違いによるとみられる（内訳は未計測）。

## 単語登録（語彙バイアス）を使えるか

モデルカードには「自由なプロンプトやカスタム語彙は非対応」とある。そこで、デコーダ側に手を入れる方法を MLX 2B 8bit で試した（`experimental/cohere2_vocab/`）。

- 登録語: 評価文に出る固有名詞・技術用語11語（OpenAI, ChatGPT, Anthropic, Claude, GitHub, iPhone, GPU, Python, API, JSON, 東京特許許可局）。評価文に出ない妨害語40語（Kubernetes, Obsidian, Perplexity など）も一緒に登録した条件も測った。
- 正解を見て語を選んでいるので、**効果の上限側の評価**。対象語を含む文は7文だけで、加点の強さも同じ50文で決めた（独立 holdout ではない）。

| 方式 | 平均 CER | 対象7文 | それ以外43文 | 妨害語の誤挿入 |
|---|---|---|---|---|
| なし | 6.27% | 7.00% | 6.16% | 0 |
| A. `<|startofcontext|>` に語を並べる（11語） | 14.49% | 4.67% | 16.09% | 0 |
| A. 同上（11語＋妨害40語） | 347.74% | 510.83% | 321.19% | 0 |
| **B. 前方一致ブースト 加点1〜3（＋妨害40語）** | 5.87% | 4.14% | **6.16%（全文同一）** | 0 |
| **B. 前方一致ブースト 加点4（＋妨害40語）** | **5.66%** | **2.64%** | **6.16%（全文同一）** | 0 |
| B. 前方一致ブースト 加点8（＋妨害40語） | 43.68% | 274% | 6.16% | 0 |

- **A（文脈に語を並べる）は使えない**。対象文は良くなるが、文が途中で切れる、並べた語を書き写す、といった壊れ方をする。学習していない入力とみられる。
- **B（前方一致ブースト）は使える見込み**。登録語のトークン列を辞書木として追い、次に来るべきトークンの logit に定数を足す。加点4では、Github→GitHub、東京特許許可取得→東京特許許可局、オープンAI→OpenAI が直った。対象語を含まない43文は出力が一字も変わらず、妨害語40語も一度も挿入されなかった。デコードの増分は1文あたり約10ms。
- 「クロード→Claude」は加点4では「Cloud」止まり。加点8で直るが、別の文が「TOTOPTOP…」と暴走した。上位5候補に入るトークンだけに加点する制限を足しても、この暴走は止められなかった。**今回の単純な方式は加点4が上限**。それ以上には、繰り返し検知で加点なしに戻す仕組みなどが要る。
- 実装上の注意: 「東京特許許可局」のトークン列は単独の語境界トークン `▁` で始まる。これを加点対象に残すと毎ステップ `▁` が加点され、無関係な文の出力まで変わった（`build_variants` の `drop_leading` で除外）。
- Nano 8bit でも同じ傾向だった（対象7文 13.24%→11.10%〔加点2〕、43文は全文同一、誤挿入0）。
- 認識後に「読み→表記」で置換する辞書方式はモデルに依存しないので、そのまま使える。B と組み合わせられる。

## 未検証

- 音声入力アプリの実使用条件（VAD で切った短い断片、発話終了→確定の遅延）での精度と速度。今回の50文は1文ずつの全文入力。
- [100発話の評価](evaluation-100-20261031.md)（50文＋Koepus 50件）での再測定。
- 4秒未満の短い断片での精度（モデルカードは言語の明示を推奨しており、今回も `ja` を指定）。
- GGUF / Core ML 版。
- ストリーミング（モデル側が非対応）。
- 単語タイムスタンプ。
