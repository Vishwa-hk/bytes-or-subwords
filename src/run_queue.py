"""Run a named batch of experiments one after another, skipping runs whose metrics.json already exists.

  python src/run_queue.py lrsearch     learning-rate search on 30% of D1: 2 epochs, 4 for encoder-decoder models
  python src/run_queue.py main         every model x dataset x 3 seeds (seed 1 of everything first)
  python src/run_queue.py ablation     class weighting off, D2
  python src/run_queue.py main --list  print the jobs and whether they are done

Training budget: D1 up to 4 epochs, stop after 1 epoch without a better dev score.
                 D2 up to 10 epochs, stop after 2. D2 is small, and ByT5 and MuRIL were still improving at 3-4 epochs.
Encoder-decoder models first have to learn to write a label at all, so they get a longer search and patience 2 on D1.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from models import MODELS  # noqa: E402

SEEDS = [1, 2, 3]
LR_GRID = {"adamw": [1e-5, 2e-5, 5e-5], "adafactor": [3e-4, 1e-3, 3e-3]}


def budget(data, model):
    if data == "knen":
        return ["--epochs", "10", "--patience", "2"]
    return ["--epochs", "4", "--patience", "2" if MODELS[model].track == "encdec" else "1"]


def done(tag):
    return (ROOT / "runs" / tag / "metrics.json").exists()


def hub_offline():
    """'1' once every model is in the local Hugging Face cache (avoids Hub rate limits on long queues);
    '0' on a fresh machine such as Colab, so the first runs can download the models."""
    from huggingface_hub.constants import HF_HUB_CACHE
    if "HF_HUB_OFFLINE" in os.environ:
        return os.environ["HF_HUB_OFFLINE"]
    return "1" if all((Path(HF_HUB_CACHE) / ("models--" + s.hf.replace("/", "--"))).exists()
                      for s in MODELS.values()) else "0"


def lr_prefix(model):
    return "lr4_" if MODELS[model].track == "encdec" else "lr_"


def lr_scores():
    """model -> [(dev macro-F1, learning rate), ...] from the finished search runs."""
    out = {}
    for m in MODELS:
        for p in sorted((ROOT / "runs").glob(f"{lr_prefix(m)}{m}_*/metrics.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            if r["model"] == m:  # "byt5_*" also matches byt5_ed tags
                out.setdefault(m, []).append((r["best_dev_macro_f1"], r["lr"]))
    return out


def best_lrs():
    return {m: max(c)[1] for m, c in lr_scores().items()}


def tag_for(data, model, seed):
    """D1 runs of the four AdamW encoders from the first version used the same budget and are reused."""
    old = f"{data}_{model}_base_s{seed}"
    if data == "hien" and model in ("xlmr", "muril", "indicbert2", "canine") and done(old):
        return old
    return f"cmp_{data}_{model}_s{seed}"


def jobs(name):
    if name == "lrsearch":
        for m, s in MODELS.items():
            for lr in LR_GRID[s.optimizer]:
                ep = "4" if s.track == "encdec" else "2"
                yield f"{lr_prefix(m)}{m}_{lr:g}", ["--model", m, "--data", "hien", "--lr", str(lr), "--epochs", ep,
                                                    "--patience", ep, "--train_frac", "0.3"]
        return
    lrs = best_lrs()
    if name == "main":
        for s in SEEDS:
            for d in ["knen", "hien"]:
                for m in MODELS:
                    yield tag_for(d, m, s), ["--model", m, "--data", d, "--seed", str(s), "--lr",
                                             str(lrs.get(m, MODELS[m].lr))] + budget(d, m) + (["--save"] if s == 1 else [])
    elif name == "ablation":
        for s in SEEDS:
            yield f"cmp_knen_muril_noCW_s{s}", ["--model", "muril", "--data", "knen", "--seed", str(s), "--lr",
                                                str(lrs["muril"]), "--class_weight", "off"] + budget("knen", "muril")


def main():
    name = sys.argv[1]
    if "--list" in sys.argv:
        for tag, args in jobs(name):
            print("done " if done(tag) else "TO DO", tag, " ".join(args))
        return
    log = ROOT / "runs" / f"queue_{name}.log"
    log.parent.mkdir(exist_ok=True)

    def note(text):
        print(text, flush=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(text + "\n")

    for tag, args in jobs(name):
        if done(tag):
            continue
        t = time.time()
        note(f"START {tag} {time.strftime('%H:%M:%S')}")
        r = subprocess.run([sys.executable, str(ROOT / "src" / "train.py"), "--tag", tag] + args, capture_output=True,
                           text=True, encoding="utf-8", errors="replace",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8", "HF_HUB_OFFLINE": hub_offline()})
        for line in r.stdout.splitlines():
            if line.startswith("["):
                note(line)
        if r.returncode:
            note(f"FAILED {tag} rc={r.returncode}\n{r.stderr[-3000:]}")
        note(f"END {tag} {time.time() - t:.0f}s")
    note(f"QUEUE {name} DONE {time.strftime('%H:%M:%S')}")


if __name__ == "__main__":
    main()
