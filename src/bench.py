"""Inference speed and memory of every model under identical conditions (batch 16, fp32, GPU otherwise idle).

  python src/bench.py   -> results/efficiency.json
"""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from models import MODELS, build, load_tokenizer  # noqa: E402
from train import ROOT, batches, encode, read  # noqa: E402


@torch.no_grad()
def main():
    out = {}
    for key, s in MODELS.items():
        tok, res = load_tokenizer(key), {}
        for d in ["hien", "knen"]:
            rows = read(ROOT / "data" / "processed" / f"{d}_test.jsonl")[:512]
            model = build(key, sorted({r["label"] for r in rows}), tok).cuda().eval()
            feats = encode(tok, [r["text"] for r in rows], s.max_len)
            run = (lambda e: model.write_answer(tok, **e)) if s.track == "encdec" else (lambda e: model(**e))
            times = []
            torch.cuda.reset_peak_memory_stats()
            for rep in range(4):  # the first pass is warm-up
                torch.cuda.synchronize(); t = time.perf_counter()
                for _, enc, _ in batches(feats, [0] * len(feats), tok, 16):
                    run(enc)
                torch.cuda.synchronize(); times.append(time.perf_counter() - t)
            res[f"ms_{d}"] = 1000 * sorted(times[1:])[1] / len(feats)
            res["peak_gb"] = max(res.get("peak_gb", 0), torch.cuda.max_memory_allocated() / 2**30)
            del model; torch.cuda.empty_cache()
        out[key] = res
        print(key, {k: round(v, 2) for k, v in res.items()}, flush=True)
    (ROOT / "results" / "efficiency.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
