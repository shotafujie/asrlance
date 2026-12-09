"""Cohere Transcribe 2 (MLX) の単語登録実験と、エンコード/デコード時間の内訳計測。

使い方:
  ~/cohere2-mlx-venv/bin/python experimental/cohere2_vocab/run_mlx.py <mlx repo> <音声dir> <出力dir>

mlx-audio 0.6.10 の CohereAsrV2 の greedy ループ（generate 内）と同じ手順を自前で回し、
(A) <|startofcontext|> への語彙差し込み、(B) 登録語トークン列の前方一致ブーストを加える。
35 秒以下の音声（分割なし）だけを対象にする。
"""
import csv
import glob
import json
import os
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))

from benchmark import calculate_cer, load_ground_truth  # noqa: E402
from vocab_bias import boost_ids, build_variants, insert_context  # noqa: E402

# 評価文に出てくる固有名詞・技術用語（ユーザーが登録しそうな語を想定。正解から選んでいるので上限側の評価）
TARGETS = ["OpenAI", "ChatGPT", "Anthropic", "Claude", "GitHub", "iPhone", "GPU",
           "Python", "API", "JSON", "東京特許許可局"]
# 評価文に出てこない登録語（誤挿入の有無を見るための妨害語）
DISTRACTORS = ["Kubernetes", "TypeScript", "Docker", "Obsidian", "VoiceType", "Nemotron",
               "Slack", "Notion", "Figma", "Rust", "Swift", "Xcode", "PostgreSQL", "Redis",
               "Terraform", "AWS", "Gemini", "Copilot", "Linear", "Jira", "Markdown", "YAML",
               "macOS", "Raycast", "Homebrew", "Vercel", "Next.js", "React", "Tailwind",
               "LangChain", "Hugging Face", "Ollama", "llama.cpp", "MLX", "PyTorch",
               "CUDA", "WebGPU", "Zoom", "Discord", "Perplexity"]
TARGET_FILES = {"asrlance_0004", "asrlance_0005", "asrlance_0006", "asrlance_0009",
                "asrlance_0010", "asrlance_0017", "utt_025"}

CONDITIONS = {
    "baseline": dict(context=None, words=None, bias=0.0),
    "ctx_targets": dict(context=TARGETS, words=None, bias=0.0),
    "ctx_targets+distractors": dict(context=TARGETS + DISTRACTORS, words=None, bias=0.0),
    "bias2_targets": dict(context=None, words=TARGETS, bias=2.0),
    "bias4_targets": dict(context=None, words=TARGETS, bias=4.0),
    "bias4_targets+distractors": dict(context=None, words=TARGETS + DISTRACTORS, bias=4.0),
    "bias8_targets+distractors": dict(context=None, words=TARGETS + DISTRACTORS, bias=8.0),
    "bias4_top5_targets+distractors": dict(context=None, words=TARGETS + DISTRACTORS, bias=4.0, topk=5),
    "bias8_top5_targets+distractors": dict(context=None, words=TARGETS + DISTRACTORS, bias=8.0, topk=5),
    "bias1_targets+distractors": dict(context=None, words=TARGETS + DISTRACTORS, bias=1.0),
    "bias2_targets+distractors": dict(context=None, words=TARGETS + DISTRACTORS, bias=2.0),
    "bias3_targets+distractors": dict(context=None, words=TARGETS + DISTRACTORS, bias=3.0),
}


def main():
    from mlx_audio.stt import load
    from mlx_audio.stt.utils import load_audio

    repo, audio_dir, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    only = sys.argv[4].split(",") if len(sys.argv) > 4 else list(CONDITIONS)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load(repo)
    tok = model._tokenizer
    eos = model.config.eos_token_id
    vocab_size = model.config.decoder_config["vocab_size"]
    base_prompt = "<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|ja|>"

    def tokenize(text):
        return tok.encode(text, add_special_tokens=False).ids

    def transcribe(path, prompt_ids, variants, bias, topk=None):
        t0 = time.perf_counter()
        wav = load_audio(path, sr=model.sample_rate)
        features, lengths = model._frontend([wav])
        features = features.astype(model.model["encoder"].subsampler.layers[0].weight.dtype)
        encoded, valid, _ = model.encode(features, lengths, timestamps=False)
        memory = model.model["decoder"].proj(encoded)
        mx.eval(memory)
        t1 = time.perf_counter()
        cache, ids, tokens = model.make_cache(), mx.array([prompt_ids]), []
        for _ in range(256):
            logits = model.decode(ids, memory, valid, cache)[:, -1]
            if variants and bias:
                vec = np.zeros(vocab_size, dtype=np.float32)
                ids_ = boost_ids(tokens, variants)
                if topk:  # 元の上位 topk 候補に入っているトークンだけに加点する
                    top = set(np.argpartition(-np.array(logits[0].astype(mx.float32)), topk)[:topk].tolist())
                    ids_ &= top
                vec[list(ids_)] = bias
                logits = logits + mx.array(vec)
            nxt = mx.argmax(logits, axis=-1)
            token = int(nxt.item())
            if token == eos:
                break
            tokens.append(token)
            ids = nxt[:, None]
        t2 = time.perf_counter()
        text = tok.decode(tokens, skip_special_tokens=True).strip()
        return text, t1 - t0, t2 - t1, len(tokens)

    wavs = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))
    # 暖機（計測に含めない）
    transcribe(wavs[0], [model.config.decoder_start_token_id] + tokenize(base_prompt), None, 0)

    summary = {"repo": repo, "conditions": {}}
    for name in only:
        cond = CONDITIONS[name]
        prompt = base_prompt if not cond["context"] else insert_context(base_prompt, "、".join(cond["context"]))
        prompt_ids = [model.config.decoder_start_token_id] + tokenize(prompt)
        variants = build_variants(tokenize, cond["words"], drop_leading={tok.token_to_id("▁")}) if cond["words"] else None
        rows = []
        for wav in wavs:
            stem = Path(wav).stem
            gt = load_ground_truth(str(Path(wav).with_suffix(".txt")))
            hyp, enc_s, dec_s, n = transcribe(wav, prompt_ids, variants, cond["bias"], cond.get("topk"))
            rows.append(dict(file=stem, cer=round(calculate_cer(gt, hyp) if hyp else 100.0, 2),
                             encode_s=round(enc_s, 4), decode_s=round(dec_s, 4), tokens=n,
                             ground_truth=gt, recognized=hyp))
        with open(out_dir / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        tgt = [r["cer"] for r in rows if r["file"] in TARGET_FILES]
        oth = [r["cer"] for r in rows if r["file"] not in TARGET_FILES]
        inserted = sum(any(d in r["recognized"] for d in DISTRACTORS) for r in rows)
        s = dict(
            mean_cer=round(statistics.mean(r["cer"] for r in rows), 2),
            target_cer=round(statistics.mean(tgt), 2) if tgt else None,
            other_cer=round(statistics.mean(oth), 2) if oth else None,
            target_words_hit=sum(r["recognized"].count(t) for r in rows for t in TARGETS),
            distractor_insertions=inserted,
            encode_s=round(statistics.mean(r["encode_s"] for r in rows), 4),
            decode_s=round(statistics.mean(r["decode_s"] for r in rows), 4),
            tokens=round(statistics.mean(r["tokens"] for r in rows), 1),
            per_token_ms=round(1000 * sum(r["decode_s"] for r in rows) / sum(r["tokens"] + 1 for r in rows), 2),
        )
        summary["conditions"][name] = s
        print(name, json.dumps(s, ensure_ascii=False), flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
