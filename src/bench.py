"""Inference speed and memory of every model under identical conditions (batch 16, fp32, GPU otherwise idle).

Encoder-decoder models use their trained seed-1 weights when available, so the answers they write have the real length.

  python src/bench.py [--models byt5_ed mt5_ed]   -> results/efficiency.json (models not listed keep their values)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from models import MODELS, build, load_tokenizer  # noqa: E402
from run_queue import tag_for  # noqa: E402
from train import ROOT, batches, encode, read  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    path = ROOT / "results" / "efficiency.json"
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for key in ap.parse_args().models:
        s, tok, res = MODELS[key], load_tokenizer(key), {}
        for d in ["hien", "knen"]:
            rows = read(ROOT / "data" / "processed" / f"{d}_test.jsonl")[:512]
            model = build(key, sorted({r["label"] for r in rows}), tok).cuda().eval()
            ckpt = ROOT / "runs" / tag_for(d, key, 1) / "best.pt"
            if s.track == "encdec" and ckpt.exists():
                model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(ckpt).items()})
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
    path.write_text(json.dumps({m: out[m] for m in MODELS if m in out}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
