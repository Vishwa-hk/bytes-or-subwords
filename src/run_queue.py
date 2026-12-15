"""Run a named batch of experiments sequentially, skipping runs whose metrics.json already exists.

  python src/run_queue.py lrsearch | baseline | naft | ablation
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
MODELS = ["xlmr", "muril", "indicbert2", "canine", "byt5"]
SEEDS = [1, 2, 3]
LR_GRID = {"adamw": [1e-5, 2e-5, 5e-5], "adafactor": [1e-4, 3e-4, 1e-3]}


def hub_offline():
    """'1' once every model is in the local Hugging Face cache (avoids Hub rate limits on long queues);
    '0' on a fresh machine such as Colab, so the first runs can download the models."""
    import os
    if "HF_HUB_OFFLINE" in os.environ:
        return os.environ["HF_HUB_OFFLINE"]
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        from models import MODELS as REG
    except Exception:
        return "0"
    cached = all((Path(HF_HUB_CACHE) / ("models--" + REG[m][0].replace("/", "--"))).exists() for m in MODELS)
    return "1" if cached else "0"


def best_lrs():
    import json
    best = {}
    for m in MODELS:
        cands = []
        for p in (ROOT / "runs").glob(f"lr_{m}_*/metrics.json"):
            r = json.loads(p.read_text())
            cands.append((r["best_dev_macro_f1"], r["lr"]))
        if cands:
            best[m] = max(cands)[1]
    return best


def jobs(name):
    if name == "lrsearch":
        for m in MODELS:
            for lr in LR_GRID["adafactor" if m == "byt5" else "adamw"]:
                yield f"lr_{m}_{lr:g}", ["--model", m, "--data", "hien", "--lr", str(lr), "--epochs", "2",
                                         "--train_frac", "0.3", "--no_noisy_eval"]
        return
    lrs = best_lrs()
    if name in ("baseline", "naft"):
        for d in ["hien", "knen"]:
            for m in MODELS:
                for s in SEEDS:
                    extra = ["--naft", "0.5"] if name == "naft" else []
                    tag = f"{d}_{m}_{'naft0.5' if name == 'naft' else 'base'}_s{s}"
                    save = ["--save"] if s == 1 else []
                    ep = ["--epochs", "3"] if m == "byt5" else []  # ByT5 ~13 min/epoch on D1; best dev epoch was 3
                    yield tag, ["--model", m, "--data", d, "--seed", str(s), "--lr", str(lrs[m])] + extra + save + ep
    if name == "byt5_hien":  # the 6 ByT5 Hinglish runs: baseline + NAFT, 3 seeds each
        for c in ["base", "naft0.5"]:
            for s in SEEDS:
                extra = ["--naft", "0.5"] if c == "naft0.5" else []
                save = ["--save"] if s == 1 else []
                yield f"hien_byt5_{c}_s{s}", ["--model", "byt5", "--data", "hien", "--seed", str(s),
                                              "--lr", str(lrs["byt5"]), "--epochs", "3"] + extra + save
    if name == "ablation":  # on hi-en, seed 1-3 for q sweep; held-out families seed 1
        for m in ["muril", "canine"]:  # cheaper than ByT5; one subword + one tokenizer-free
            for q in [0.25, 0.75]:
                for s in SEEDS:
                    yield f"hien_{m}_naft{q}_s{s}", ["--model", m, "--data", "hien", "--seed", str(s),
                                                     "--lr", str(lrs[m]), "--naft", str(q)]
            for fam in ["KEY", "ROM", "SCR", "SOC"]:
                yield f"hien_{m}_naft0.5_ho{fam}_s1", ["--model", m, "--data", "hien", "--seed", "1",
                                                       "--lr", str(lrs[m]), "--naft", "0.5", "--heldout", fam]
        for s in SEEDS:  # class-weighting ablation on the imbalanced kn-en data
            yield f"knen_muril_base_noCW_s{s}", ["--model", "muril", "--data", "knen", "--seed", str(s),
                                                 "--lr", str(lrs["muril"]), "--class_weight", "off"]


if __name__ == "__main__":
    name = sys.argv[1]
    log = ROOT / "runs" / f"queue_{name}.log"
    log.parent.mkdir(exist_ok=True)
    for tag, args in jobs(name):
        if (ROOT / "runs" / tag / "metrics.json").exists():
            continue
        t = time.time()
        with log.open("a", encoding="utf-8") as f:
            f.write(f"START {tag} {time.strftime('%H:%M:%S')}\n")
        r = subprocess.run([PY, str(ROOT / "src" / "train.py"), "--tag", tag] + args, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", env={**__import__('os').environ,
                                                                                 "PYTHONIOENCODING": "utf-8",
                                                                                 "HF_HUB_OFFLINE": hub_offline()})
        lines = [l for l in r.stdout.splitlines() if l.startswith("[")]
        with log.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
            if r.returncode:
                f.write(f"FAILED {tag} rc={r.returncode}\n{r.stderr[-3000:]}\n")
            f.write(f"END {tag} {time.time() - t:.0f}s\n")
    with log.open("a", encoding="utf-8") as f:
        f.write("QUEUE DONE\n")
