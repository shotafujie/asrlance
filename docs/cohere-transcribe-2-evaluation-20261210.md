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

計測時の環境: transformers 5.28.0.dev0（git main）、torch 2.15.0、Python 3.12、Apple Silicon（MPS）。両リポとも gated ではなかった。

## 未検証

- MLX 版（`mlx-audio`）や GGUF 版での速度・精度。今回は transformers + MPS のみ。
- ストリーミング（モデル側が非対応）。
- 単語タイムスタンプ。
