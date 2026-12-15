"""Fine-tune one model on one dataset with one seed; evaluate on the clean and all noisy test sets.

Examples
  python src/train.py --model muril --data hien --seed 1                 # baseline
  python src/train.py --model muril --data hien --seed 1 --naft 0.5      # proposed: noise-aware fine-tuning
  python src/train.py --model muril --data hien --seed 1 --naft 0.5 --heldout SCR
  python src/train.py --model byt5 --data hien --seed 1 --smoke          # one step, prints GPU memory

Writes runs/<tag>/metrics.json (and best.pt with --save).
"""
import argparse
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).parent))
from models import MODELS, Classifier, count_params, load_tokenizer  # noqa: E402
from noise import ALL_FAMILIES, FAMILIES, naft_corrupt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LANG = {"hien": "hi", "knen": "kn"}
RATES = [0.1, 0.2, 0.3]


def read(path):
    return [json.loads(l) for l in Path(path).open(encoding="utf-8")]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def batches(texts, labels, tok, bs, max_len, shuffle=False, rng=None, sort=True):
    idx = list(range(len(texts)))
    if shuffle:
        rng.shuffle(idx)
    elif sort:  # length-sorted eval batches: less padding, same results
        idx.sort(key=lambda i: len(texts[i]))
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        enc = tok([texts[i] for i in b], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        yield b, enc, torch.tensor([labels[i] for i in b])


@torch.no_grad()
def predict(model, tok, texts, max_len, amp, bs=None):
    bs = bs or (16 if max_len > 128 else 64)  # long byte/char inputs: smaller eval batches
    model.eval()
    preds = [0] * len(texts)
    dummy = [0] * len(texts)
    for b, enc, _ in batches(texts, dummy, tok, bs, max_len):
        enc = {k: v.cuda() for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(**enc)
        for i, p in zip(b, logits.argmax(-1).tolist()):
            preds[i] = p
    return preds


def scores(y, p, n_classes):
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=list(range(n_classes)), zero_division=0)
    return {"macro_f1": f1_score(y, p, average="macro", labels=list(range(n_classes)), zero_division=0),
            "accuracy": accuracy_score(y, p), "precision": pr.tolist(), "recall": rc.tolist(),
            "f1": f1.tolist(), "support": sup.tolist(),
            "confusion": confusion_matrix(y, p, labels=list(range(n_classes))).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--data", required=True, choices=list(LANG))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--naft", type=float, default=0.0, help="NAFT corruption probability q (0 = baseline)")
    ap.add_argument("--heldout", default=None, choices=FAMILIES, help="family excluded from NAFT training")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--bs", type=int, default=32, help="effective batch size")
    ap.add_argument("--micro_bs", type=int, default=None, help="per-step batch (grad accumulation)")
    ap.add_argument("--class_weight", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--train_frac", type=float, default=1.0, help="subset for the LR search")
    ap.add_argument("--no_noisy_eval", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    hf, family, max_len, opt_name, lr0, amp = MODELS[a.model]
    lr = a.lr or lr0
    micro = a.micro_bs or (8 if a.model == "byt5" else a.bs)
    accum = max(1, a.bs // micro)
    tag = a.tag or f"{a.data}_{a.model}_{'naft' + str(a.naft) if a.naft else 'base'}" \
                   f"{'_ho' + a.heldout if a.heldout else ''}_s{a.seed}"
    out = ROOT / "runs" / tag
    out.mkdir(parents=True, exist_ok=True)
    # Hard cap: on Windows (WDDM) the caching allocator can otherwise grow past VRAM and silently spill
    # into system RAM (10x slower). With a cap it frees cached blocks and retries instead.
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(a.seed)

    D = ROOT / "data" / "processed"
    tr, dv, te = read(D / f"{a.data}_train.jsonl"), read(D / f"{a.data}_dev.jsonl"), read(D / f"{a.data}_test.jsonl")
    classes = sorted({r["label"] for r in tr})
    cid = {c: i for i, c in enumerate(classes)}
    if a.train_frac < 1:
        tr = random.Random(0).sample(tr, int(len(tr) * a.train_frac))
    Xtr, ytr = [r["text"] for r in tr], [cid[r["label"]] for r in tr]
    Xdv, ydv = [r["text"] for r in dv], [cid[r["label"]] for r in dv]
    Xte, yte = [r["text"] for r in te], [cid[r["label"]] for r in te]

    counts = np.bincount(ytr, minlength=len(classes))
    use_w = a.class_weight == "on" or (a.class_weight == "auto" and counts.max() / counts.min() > 2)
    w = torch.tensor(len(ytr) / (len(classes) * counts), dtype=torch.float) if use_w else None
    loss_fn = nn.CrossEntropyLoss(weight=w.cuda() if w is not None else None)

    tok = load_tokenizer(a.model)
    model = Classifier(a.model, len(classes)).cuda()
    if opt_name == "adamw":
        nd = ["bias", "LayerNorm.weight", "layer_norm.weight"]
        groups = [{"params": [p for n, p in model.named_parameters() if not any(x in n for x in nd)], "weight_decay": 0.01},
                  {"params": [p for n, p in model.named_parameters() if any(x in n for x in nd)], "weight_decay": 0.0}]
        opt = torch.optim.AdamW(groups, lr=lr)
    else:
        opt = torch.optim.Adafactor(model.parameters(), lr=lr)
    steps_per_epoch = math.ceil(len(Xtr) / a.bs)
    total = steps_per_epoch * a.epochs
    warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    naft_fams = [f for f in FAMILIES if f != a.heldout]
    rng = random.Random(a.seed)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    best, best_state, bad, log = -1.0, None, 0, []
    step = 0
    for ep in range(a.epochs):
        model.train()
        Xep = [naft_corrupt(x, rng, q=a.naft, lang=LANG[a.data], families=naft_fams) for x in Xtr] if a.naft else Xtr
        opt.zero_grad(set_to_none=True)
        for k, (b, enc, y) in enumerate(batches(Xep, ytr, tok, micro, max_len, shuffle=True, rng=rng)):
            enc = {kk: v.cuda() for kk, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(**enc)
            loss = loss_fn(logits.float(), y.cuda()) / accum
            scaler.scale(loss).backward()
            if (k + 1) % accum == 0 or (k + 1) * micro >= len(Xep):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
            if a.smoke:
                mem = torch.cuda.max_memory_allocated() / 2**30
                print(json.dumps({"smoke": tag, "loss": round(loss.item() * accum, 4), "peak_gpu_gb": round(mem, 2),
                                  "params_M": round(count_params(model) / 1e6, 1), "batch_shape": list(enc["input_ids"].shape)}))
                return
        f1 = f1_score(ydv, predict(model, tok, Xdv, max_len, amp), average="macro")
        log.append({"epoch": ep + 1, "dev_macro_f1": f1, "elapsed_s": time.time() - t0})
        msg = f"[{tag}] epoch {ep + 1} dev macro-F1 {f1:.4f} ({time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB)"
        print(msg, flush=True)
        with (out / "progress.log").open("a", encoding="utf-8") as fh:  # visible while the queue runs
            fh.write(msg + "\n")
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad > a.patience - 1:
                break
    train_time = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated() / 2**30
    model.load_state_dict(best_state)

    res = {"tag": tag, "model": a.model, "data": a.data, "seed": a.seed, "naft": a.naft, "heldout": a.heldout,
           "lr": lr, "optimizer": opt_name, "amp_fp16": amp, "effective_bs": a.bs, "micro_bs": micro,
           "max_len": max_len, "class_weighted": bool(use_w), "classes": classes, "train_frac": a.train_frac,
           "params": count_params(model), "train_time_s": train_time, "peak_gpu_gb": peak_mem,
           "best_dev_macro_f1": best, "epochs_log": log}

    # clean test + latency + sequence length
    torch.cuda.synchronize(); t1 = time.time()
    p = predict(model, tok, Xte, max_len, amp)
    torch.cuda.synchronize()
    res["latency_ms_per_1k"] = (time.time() - t1) / len(Xte) * 1000 * 1000
    res["mean_input_len"] = float(np.mean([min(len(tok(x)["input_ids"]), max_len) for x in Xte]))
    res["test"] = {"clean": scores(yte, p, len(classes))}
    if not a.no_noisy_eval:
        for fam in ALL_FAMILIES:
            for r in RATES:
                rows = read(ROOT / "data" / "noisy" / f"{a.data}_{fam}_{r}.jsonl")
                pn = predict(model, tok, [x["text"] for x in rows], max_len, amp)
                res["test"][f"{fam}_{r}"] = scores(yte, pn, len(classes))
        res["clean_preds"] = p
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if a.save:
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in best_state.items()}, out / "best.pt")
    mix = res["test"].get("MIX_0.3", {}).get("macro_f1", float("nan"))
    print(f"[{tag}] DONE test macro-F1 clean {res['test']['clean']['macro_f1']:.4f}  MIX@0.3 {mix:.4f}  "
          f"time {train_time:.0f}s  mem {peak_mem:.1f}GB", flush=True)


if __name__ == "__main__":
    main()
