"""Which words does each encoder-only model rely on? Seed-1 models, clean D2 comments that mix both scripts.

Main measure, word removal: delete one word at a time and record how much the log-probability of the predicted class
changes. It works on whole words, so it treats every tokenizer the same.
Cross-check, Integrated Gradients (IG) from an all-padding baseline, summed per word. IG should add up to the change in
the class score; `ig_gap` is how far it is from doing so. The score is evaluated with the same position ids at both ends
(captum's own delta is wrong for XLM-R, whose position ids depend on which tokens are padding). For some subword models
the score jumps so sharply along the IG path that a gap remains at any practical number of steps.

  python src/explain.py [--models byt5 xlmr]   -> results/explain_clean.json (finished models are kept, listed ones redone)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from captum.attr import LayerIntegratedGradients
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from models import MODELS, build, load_tokenizer  # noqa: E402
from run_queue import tag_for  # noqa: E402
from token_stats import kannada_share, script_groups  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "explain_clean.json"


def unit_words(key, tok, text, ids):
    """Index of the word each input unit belongs to (-1: special token or space). None if it cannot be aligned."""
    words = text.split(" ")
    if key in ("byt5", "canine", "myt5"):
        out = [-1] if key == "canine" else []
        for w, word in enumerate(words):
            n = len(word) if key == "canine" else len(tok(word, add_special_tokens=False)["input_ids"]) if word else 0
            out += ([-1] if w else []) + [w] * n
        out += [-1]  # [SEP] or </s>
        return out if len(out) == len(ids) else None
    char_word = [w for w, word in enumerate(words) for _ in range(len(word) + 1)]
    offs = tok(text, return_offsets_mapping=True, truncation=True, max_length=MODELS[key].max_len)["offset_mapping"]
    res = []
    for s, e in offs:
        while s < e and text[s] == " ":  # some tokenizers glue the space to the next word
            s += 1
        res.append(char_word[s] if e > s else -1)
    return res


@torch.no_grad()
def word_removal(model, tok, max_len, words, pred):
    """Change in log p(pred) when each word is deleted (positive: the word supported the prediction)."""
    texts = [" ".join(words)] + [" ".join(words[:w] + words[w + 1:]) for w in range(len(words))]
    lp = []
    for i in range(0, len(texts), 16):
        enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True, max_length=max_len)
        lp.append(model(input_ids=enc["input_ids"].cuda(), attention_mask=enc["attention_mask"].cuda()).log_softmax(-1)[:, pred])
    lp = torch.cat(lp).cpu().numpy()
    return lp[0] - lp[1:]


def integrated_gradients(model, lig, layer, ids, am, pad, pred, steps):
    """Attribution per input unit, and its relative distance from the true change in the class score."""
    base = torch.full_like(ids, pad)
    with torch.no_grad():
        full = model(input_ids=ids, attention_mask=am)[0, pred].item()
        blank = layer(base)
        hook = layer.register_forward_hook(lambda *_: blank)
        empty = model(input_ids=ids, attention_mask=am)[0, pred].item()
        hook.remove()
    at = lig.attribute(ids, baselines=base, additional_forward_args=(am,), target=pred, n_steps=steps, internal_batch_size=16)
    at = at.sum(-1).squeeze(0).detach().cpu().numpy()
    return at, abs(at.sum() - (full - empty)) / max(1e-6, abs(full - empty))


def explain(key, rows, idx):
    spec, run = MODELS[key], ROOT / "runs" / tag_for("knen", key, 1)
    classes = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["classes"]
    tok = load_tokenizer(key)
    model = build(key, classes, tok).cuda().float()
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(run / "best.pt").items()})
    model.eval()
    layer = model.embed_layer()
    lig = LayerIntegratedGradients(lambda input_ids, attention_mask: model(input_ids=input_ids, attention_mask=attention_mask), layer)
    steps = 64 if spec.t5 or key == "canine" else 256  # these three already converge at 32
    out = {}
    for i in idx:
        words = rows[i]["text"].split(" ")
        enc = tok(rows[i]["text"], return_tensors="pt", truncation=True, max_length=spec.max_len)
        ids, am = enc["input_ids"].cuda(), enc["attention_mask"].cuda()
        with torch.no_grad():
            pred = model(input_ids=ids, attention_mask=am).argmax(-1).item()
        e = {"pred": classes[pred], "gold": rows[i]["label"], "words": words,
             "removal": [round(float(x), 4) for x in word_removal(model, tok, spec.max_len, words, pred)]}
        uw = unit_words(key, tok, rows[i]["text"], ids[0].tolist())
        if uw is not None:
            at, gap = integrated_gradients(model, lig, layer, ids, am, tok.pad_token_id or 0, pred, steps)
            wa = np.zeros(len(words))
            for u, w in enumerate(uw):
                if w >= 0:
                    wa[w] += at[u]
            e.update(ig=[round(float(x), 4) for x in wa], ig_gap=round(float(gap), 4))
        out[int(i)] = e
    return out


def share(e, k):
    """Share of the total |importance| that falls on Kannada-script words."""
    a, kn = np.abs(e[k]), np.array([kannada_share(w) > 0.5 for w in e["words"]])
    return a[kn].sum() / a.sum() if a.sum() > 0 else np.nan


def summarise(texts):
    top = {m: {i: set(np.argsort(-np.abs(e["removal"]))[:2].tolist()) for i, e in t.items()} for m, t in texts.items()}
    S = {}
    for m, t in texts.items():
        E, ig = list(t.values()), [e for e in t.values() if "ig" in e]
        both = [spearmanr(np.abs(e["removal"]), np.abs(e["ig"]))[0] for e in ig]
        o = [len(top[m][i] & top[k][i]) / 2 for k in top if k != m for i in t if i in top[k]]
        S[m] = {"n": len(E), "kannada_word_share": float(np.mean([np.mean([kannada_share(w) > 0.5 for w in e["words"]]) for e in E])),
                "removal_kannada_share": float(np.nanmean([share(e, "removal") for e in E])),
                "top_word_overlap": float(np.mean(o)) if o else 0.0,
                "n_ig": len(ig), "ig_kannada_share": float(np.nanmean([share(e, "ig") for e in ig])),
                "ig_median_gap": float(np.median([e["ig_gap"] for e in ig])), "removal_ig_rank_corr": float(np.nanmean(both))}
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=66)
    ap.add_argument("--models", nargs="+", default=[m for m, s in MODELS.items() if s.track == "enc"])
    a = ap.parse_args()
    rows = [json.loads(l) for l in (ROOT / "data" / "processed" / "knen_test.jsonl").open(encoding="utf-8")]
    idx = [i for i in np.where(script_groups([r["text"] for r in rows])["mixed"])[0] if 3 <= len(rows[i]["text"].split(" ")) <= 40][:a.n]
    texts = json.loads(OUT.read_text(encoding="utf-8"))["texts"] if OUT.exists() else {}
    for key in a.models:
        if not (ROOT / "runs" / tag_for("knen", key, 1) / "best.pt").exists():
            print("no checkpoint for", key)
            continue
        texts[key] = {str(i): e for i, e in explain(key, rows, idx).items()}
        torch.cuda.empty_cache()
        texts = {m: texts[m] for m in MODELS if m in texts}
        S = summarise(texts)
        OUT.write_text(json.dumps({"summary": S, "texts": texts}, indent=1, ensure_ascii=False), encoding="utf-8")
        print(key, {k: round(v, 3) for k, v in S[key].items()}, flush=True)


if __name__ == "__main__":
    main()
