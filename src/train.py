"""Fine-tune one model on one dataset with one seed and evaluate it on the test set.

Examples
  python src/train.py --model mmbert --data hien --seed 1            # encoder-only
  python src/train.py --model byt5_ed --data knen --seed 1           # encoder-decoder: writes the label as text
  python src/train.py --model byt5_ed --data hien --smoke 30         # 30 steps, prints speed and GPU memory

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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).parent))
from models import MODELS, build, count_params, load_tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ["hien", "knen"]
DTYPE = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def read(path):
    return [json.loads(l) for l in Path(path).open(encoding="utf-8")]


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def encode(tok, texts, max_len):
    """Tokenise every text once (the byte tokenizers are slow Python code)."""
    return [dict(tok(t, truncation=True, max_length=max_len)) for t in texts]


def batches(feats, labels, tok, bs, rng=None):
    """Shuffled batches if rng is given (training), else length-sorted ones (evaluation: less padding)."""
    idx = list(range(len(feats)))
    rng.shuffle(idx) if rng else idx.sort(key=lambda i: len(feats[i]["input_ids"]))
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        enc = tok.pad([feats[i] for i in b], padding=True, return_tensors="pt")
        yield b, {k: v.cuda(non_blocking=True) for k, v in enc.items()}, torch.tensor([labels[i] for i in b]).cuda()


@torch.no_grad()
def predict(model, tok, feats, max_len, precision, write=False):
    """Predicted class per text; with write=True the encoder-decoder generates freely instead of scoring labels."""
    model.eval()
    preds = [0] * len(feats)
    for b, enc, _ in batches(feats, preds, tok, 16 if max_len > 128 else 64):
        with torch.autocast("cuda", dtype=DTYPE[precision], enabled=precision != "fp32"):
            p = model.write_answer(tok, **enc) if write else model(**enc).argmax(-1).tolist()
        for i, v in zip(b, p):
            preds[i] = v
    return preds


def scores(y, p, n_classes):
    L = list(range(n_classes))
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=L, zero_division=0)
    return {"macro_f1": f1_score(y, p, average="macro", labels=L, zero_division=0),
            "accuracy": accuracy_score(y, p), "precision": pr.tolist(), "recall": rc.tolist(),
            "f1": f1.tolist(), "support": sup.tolist(), "confusion": confusion_matrix(y, p, labels=L).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--data", required=True, choices=DATA)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--patience", type=int, default=1, help="stop after this many epochs without a better dev score")
    ap.add_argument("--bs", type=int, default=32, help="effective batch size")
    ap.add_argument("--micro_bs", type=int, default=None, help="per-step batch (grad accumulation)")
    ap.add_argument("--precision", default=None, choices=list(DTYPE))
    ap.add_argument("--class_weight", default="auto", choices=["auto", "on", "off"])
    ap.add_argument("--train_frac", type=float, default=1.0, help="subset for the LR search")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="stop after this many steps")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()

    spec = MODELS[a.model]
    lr, precision, max_len = a.lr or spec.lr, a.precision or spec.precision, spec.max_len
    if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        precision = "fp32"  # e.g. the Colab T4: bf16 is only emulated there
    micro = a.micro_bs or spec.micro_bs
    accum = max(1, a.bs // micro)
    tag = a.tag or f"cmp_{a.data}_{a.model}_s{a.seed}"
    # Hard cap: on Windows (WDDM) the caching allocator can otherwise grow past VRAM and silently spill
    # into system RAM (10x slower). With a cap it frees cached blocks and retries instead.
    torch.cuda.set_per_process_memory_fraction(0.80)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_seed(a.seed)

    D = ROOT / "data" / "processed"
    tr, dv, te = (read(D / f"{a.data}_{s}.jsonl") for s in ("train", "dev", "test"))
    classes = sorted({r["label"] for r in tr})
    cid = {c: i for i, c in enumerate(classes)}
    if a.train_frac < 1:
        tr = random.Random(0).sample(tr, int(len(tr) * a.train_frac))
    ytr, ydv, yte = ([cid[r["label"]] for r in part] for part in (tr, dv, te))

    counts = np.bincount(ytr, minlength=len(classes))
    use_w = a.class_weight == "on" or (a.class_weight == "auto" and counts.max() / counts.min() > 2)
    w = torch.tensor(len(ytr) / (len(classes) * counts) if use_w else np.ones(len(classes)), dtype=torch.float).cuda()

    tok = load_tokenizer(a.model)
    Xtr, Xdv, Xte = (encode(tok, [r["text"] for r in part], max_len) for part in (tr, dv, te))
    model = build(a.model, classes, tok).cuda()
    if spec.optimizer == "adamw":
        nd = lambda n: n.endswith("bias") or "norm" in n.lower()
        groups = [{"params": [p for n, p in model.named_parameters() if not nd(n)], "weight_decay": 0.01},
                  {"params": [p for n, p in model.named_parameters() if nd(n)], "weight_decay": 0.0}]
        opt = torch.optim.AdamW(groups, lr=lr)
    else:
        opt = torch.optim.Adafactor(model.parameters(), lr=lr)
    total = math.ceil(len(Xtr) / a.bs) * a.epochs
    warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    rng = random.Random(a.seed)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    best, best_state, bad, log, step = -1.0, None, 0, [], 0
    out = ROOT / "runs" / tag
    if not a.smoke:
        out.mkdir(parents=True, exist_ok=True)
        (out / "progress.log").unlink(missing_ok=True)
    for ep in range(a.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        run_loss, n_loss = 0.0, 0
        for k, (b, enc, y) in enumerate(batches(Xtr, ytr, tok, micro, rng)):
            with torch.autocast("cuda", dtype=DTYPE[precision], enabled=precision != "fp32"):
                l = model.example_loss(enc, y)
            loss = (l * w[y]).sum() / w[y].sum()  # class-weighted mean over the micro-batch
            scaler.scale(loss / accum).backward()
            run_loss, n_loss = run_loss + loss.detach(), n_loss + 1
            if (k + 1) % accum == 0 or (k + 1) * micro >= len(Xtr):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                step += 1
                if a.smoke and step == 5:
                    torch.cuda.synchronize(); ts, l5 = time.time(), float(run_loss) / n_loss
                if a.smoke and step >= a.smoke:
                    torch.cuda.synchronize()
                    s = (time.time() - ts) / (step - 5)
                    p = predict(model, tok, Xdv[:200], max_len, precision)
                    r = {"smoke": tag, "precision": precision, "micro": micro, "s_per_step": round(s, 3),
                         "min_per_epoch": round(s * math.ceil(len(Xtr) / a.bs) / 60, 2),
                         "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1), "loss_first5": round(l5, 3),
                         "loss_avg": round(float(run_loss) / n_loss, 3), "params_M": round(count_params(model) / 1e6, 1),
                         "mean_len": round(float(np.mean([len(x["input_ids"]) for x in Xtr])), 1),
                         "acc_dev200": round(accuracy_score(ydv[:200], p), 3)}
                    if spec.track == "encdec":
                        q = predict(model, tok, Xdv[:64], max_len, precision, write=True)
                        r["written_ok"] = sum(v >= 0 for v in q)
                    print(json.dumps(r), flush=True)
                    return
        if not math.isfinite(float(run_loss)):
            raise RuntimeError(f"loss became non-finite in epoch {ep + 1}")
        f1 = f1_score(ydv, predict(model, tok, Xdv, max_len, precision), average="macro")
        log.append({"epoch": ep + 1, "train_loss": float(run_loss) / n_loss, "dev_macro_f1": f1,
                    "elapsed_s": time.time() - t0})
        msg = (f"[{tag}] epoch {ep + 1} loss {float(run_loss) / n_loss:.3f} dev macro-F1 {f1:.4f} "
               f"({time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB)")
        print(msg, flush=True)
        with (out / "progress.log").open("a", encoding="utf-8") as fh:  # visible while the queue runs
            fh.write(msg + "\n")
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    train_time, peak_mem = time.time() - t0, torch.cuda.max_memory_allocated() / 2**30
    model.load_state_dict(best_state)

    res = {"tag": tag, "model": a.model, "track": spec.track, "tokenizer": spec.tokenizer, "data": a.data,
           "seed": a.seed, "lr": lr, "optimizer": spec.optimizer, "precision": precision, "effective_bs": a.bs,
           "micro_bs": micro, "max_len": max_len, "max_epochs": a.epochs, "patience": a.patience,
           "class_weighted": bool(use_w), "classes": classes, "train_frac": a.train_frac,
           "params": count_params(model), "train_time_s": train_time, "peak_gpu_gb": peak_mem,
           "best_dev_macro_f1": best, "best_epoch": max(log, key=lambda e: e["dev_macro_f1"])["epoch"],
           "epochs_log": log, "mean_input_len": float(np.mean([len(x["input_ids"]) for x in Xte])),
           "truncated_test": float(np.mean([len(x["input_ids"]) >= max_len for x in Xte]))}
    p = predict(model, tok, Xte, max_len, precision)
    res["test"], res["test_preds"] = {"clean": scores(yte, p, len(classes))}, p
    if spec.track == "encdec":
        q = predict(model, tok, Xte, max_len, precision, write=True)
        res["written"] = {**scores(yte, q, len(classes)), "valid": float(np.mean([v >= 0 for v in q])),
                          "agrees_with_scoring": float(np.mean([u == v for u, v in zip(p, q)]))}
    if a.save:
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in best_state.items()}, out / "best.pt")
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")  # last: marks the run as done
    print(f"[{tag}] DONE test macro-F1 {res['test']['clean']['macro_f1']:.4f} best epoch {res['best_epoch']}/{len(log)} "
          f"time {train_time:.0f}s mem {peak_mem:.1f}GB", flush=True)


if __name__ == "__main__":
    main()
