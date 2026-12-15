"""Integrated Gradients explainability check on the seed-1 checkpoints.

For N test sentences that MIX@0.3 noise changed, attribute the predicted class of the *noisy* sentence
to input units (subword / char / byte) with Layer Integrated Gradients on the embedding layer, sum |attr|
per whitespace word, and measure:
  * corrupted-share: fraction of total |attr| falling on corrupted words
  * corrupted-word-fraction: fraction of words that were corrupted (the "fair share" baseline)
  * flip rate and attribution on flipped vs kept predictions
Also writes example word-level attributions for the paper's error analysis.

  python src/explain.py --data hien --cond base --n 200
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from captum.attr import LayerIntegratedGradients

sys.path.insert(0, str(Path(__file__).parent))
from models import MODELS, PRETTY, Classifier, load_tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def word_spans(text):
    spans, i = [], 0
    for w in text.split(" "):
        spans.append((i, i + len(w)))
        i += len(w) + 1
    return spans


def unit_char_starts(key, tok, text, ids):
    """Character offset (into text) of each input unit; -1 for special tokens."""
    if key == "canine":  # [CLS] c1 c2 ... [SEP]
        return [-1] + list(range(len(ids) - 2)) + [-1]
    if key == "byt5":  # bytes (+3 offset) then </s>
        starts = []
        for ci, ch in enumerate(text):
            starts += [ci] * len(ch.encode("utf-8"))
        return (starts + [-1] * len(ids))[:len(ids)]
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=128)
    return [s if e > s else -1 for s, e in enc["offset_mapping"]]


def word_attr(key, tok, text, ids, attr):
    spans = word_spans(text)
    starts = unit_char_starts(key, tok, text, ids)
    out = np.zeros(len(spans))
    for u, c in enumerate(starts):
        if c < 0 or u >= len(attr):
            continue
        for wi, (s, e) in enumerate(spans):
            if s <= c < e:
                out[wi] += abs(attr[u])
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="hien")
    ap.add_argument("--cond", default="base")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--steps", type=int, default=32)
    a = ap.parse_args()
    clean = [json.loads(l) for l in (ROOT / "data" / "processed" / f"{a.data}_test.jsonl").open(encoding="utf-8")]
    noisy = [json.loads(l) for l in (ROOT / "data" / "noisy" / f"{a.data}_MIX_0.3.jsonl").open(encoding="utf-8")]
    idx = [i for i, (c, n) in enumerate(zip(clean, noisy))
           if c["text"] != n["text"] and len(c["text"].split()) == len(n["text"].split())]
    idx = list(np.random.default_rng(0).choice(idx, size=min(a.n, len(idx)), replace=False))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    out_file = out / f"explain_{a.data}_{a.cond}.json"
    prev = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}
    summary, examples = prev.get("summary", {}), prev.get("examples", {})
    for key in MODELS:
        if key in summary:  # already explained in an earlier (interrupted) run
            continue
        run = ROOT / "runs" / f"{a.data}_{key}_{a.cond}_s1"
        if not (run / "best.pt").exists():
            continue
        meta = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        classes = meta["classes"]
        tok = load_tokenizer(key)
        model = Classifier(key, len(classes)).cuda().float()
        model.load_state_dict({k: v.float() for k, v in torch.load(run / "best.pt").items()})
        model.eval()
        maxlen = MODELS[key][2]

        def fwd(input_ids, attention_mask):
            return model(input_ids=input_ids, attention_mask=attention_mask)

        lig = LayerIntegratedGradients(fwd, model.embed_layer())
        shares, fair, flips, flip_share, keep_share = [], [], [], [], []
        ex = []
        for j, i in enumerate(idx):
            cw, nw = clean[i]["text"].split(" "), noisy[i]["text"].split(" ")
            corrupted = np.array([x != y for x, y in zip(cw, nw)])
            enc = tok(noisy[i]["text"], return_tensors="pt", truncation=True, max_length=maxlen)
            enc_c = tok(clean[i]["text"], return_tensors="pt", truncation=True, max_length=maxlen)
            ids, am = enc["input_ids"].cuda(), enc["attention_mask"].cuda()
            with torch.no_grad():
                pn = model(input_ids=ids, attention_mask=am).argmax(-1).item()
                pc = model(input_ids=enc_c["input_ids"].cuda(), attention_mask=enc_c["attention_mask"].cuda()).argmax(-1).item()
            base = torch.full_like(ids, tok.pad_token_id if tok.pad_token_id is not None else 0)
            at = lig.attribute(ids, baselines=base, additional_forward_args=(am,), target=pn, n_steps=a.steps,
                               internal_batch_size=8)
            at = at.sum(-1).squeeze(0).detach().cpu().numpy()
            wa = word_attr(key, tok, noisy[i]["text"], ids[0].tolist(), at)
            if wa.sum() <= 0:
                continue
            share = wa[corrupted].sum() / wa.sum()
            shares.append(share); fair.append(corrupted.mean())
            flipped = pn != pc
            flips.append(flipped)
            (flip_share if flipped else keep_share).append(share)
            if j < 6:
                ex.append({"clean": clean[i]["text"], "noisy": noisy[i]["text"], "gold": clean[i]["label"],
                           "pred_clean": classes[pc], "pred_noisy": classes[pn],
                           "top_words": [nw[k] for k in np.argsort(-wa)[:4]],
                           "word_attr": [round(float(x / wa.sum()), 3) for x in wa]})
        summary[key] = {"model": PRETTY[key], "n": len(shares),
                        "corrupted_attr_share": float(np.mean(shares)),
                        "corrupted_word_fraction": float(np.mean(fair)),
                        "attr_ratio": float(np.mean(shares) / np.mean(fair)),
                        "flip_rate": float(np.mean(flips)),
                        "share_when_flipped": float(np.mean(flip_share)) if flip_share else None,
                        "share_when_kept": float(np.mean(keep_share)) if keep_share else None}
        examples[key] = ex
        print(json.dumps(summary[key]), flush=True)
        del model, lig
        torch.cuda.empty_cache()
        out_file.write_text(  # save after every model so a crash keeps finished work
            json.dumps({"summary": summary, "examples": examples}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
