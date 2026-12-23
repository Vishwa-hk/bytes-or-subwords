"""Integrated Gradients on the seed-1 encoder-only models, on clean D2 comments that mix both scripts.

Each model's prediction is attributed to its input units (subword / character / byte), summed per word as |attribution|.
Reported per model: how much of the attribution falls on Kannada-script words compared with their share of the words,
and how often the most important words agree with the other models. Word-level examples are saved for the error analysis.

  python src/explain.py --n 66   -> results/explain_clean.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from captum.attr import LayerIntegratedGradients

sys.path.insert(0, str(Path(__file__).parent))
from models import MODELS, build, load_tokenizer  # noqa: E402
from run_queue import tag_for  # noqa: E402
from token_stats import kannada_share, script_groups  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=66)
    ap.add_argument("--steps", type=int, default=32)
    a = ap.parse_args()
    rows = [json.loads(l) for l in (ROOT / "data" / "processed" / "knen_test.jsonl").open(encoding="utf-8")]
    idx = [i for i in np.where(script_groups([r["text"] for r in rows])["mixed"])[0] if 3 <= len(rows[i]["text"].split(" ")) <= 40][:a.n]
    summary, words = {}, {}
    for key, spec in MODELS.items():
        run = ROOT / "runs" / tag_for("knen", key, 1)
        if spec.track != "enc" or not (run / "best.pt").exists():
            continue
        classes = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["classes"]
        tok = load_tokenizer(key)
        model = build(key, classes, tok).cuda().float()
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(run / "best.pt").items()})
        model.eval()
        lig = LayerIntegratedGradients(lambda input_ids, attention_mask: model(input_ids=input_ids, attention_mask=attention_mask),
                                       model.embed_layer())
        words[key], share_a, share_w, gap = {}, [], [], []
        for i in idx:
            text = rows[i]["text"]
            enc = tok(text, return_tensors="pt", truncation=True, max_length=spec.max_len)
            ids, am = enc["input_ids"].cuda(), enc["attention_mask"].cuda()
            uw = unit_words(key, tok, text, ids[0].tolist())
            if uw is None:
                continue
            with torch.no_grad():
                pred = model(input_ids=ids, attention_mask=am).argmax(-1).item()
            at, delta = lig.attribute(ids, baselines=torch.full_like(ids, tok.pad_token_id or 0), additional_forward_args=(am,),
                                      target=pred, n_steps=a.steps, internal_batch_size=8, return_convergence_delta=True)
            at = at.sum(-1).squeeze(0).detach().cpu().numpy()
            wl = text.split(" ")
            wa = np.zeros(len(wl))
            for u, w in enumerate(uw):
                if w >= 0:
                    wa[w] += abs(at[u])
            if wa.sum() <= 0:
                continue
            kn = np.array([kannada_share(w) > 0.5 for w in wl])
            share_a.append(wa[kn].sum() / wa.sum()); share_w.append(kn.mean())
            gap.append(abs(delta.item()) / max(1e-6, abs(at.sum())))
            words[key][int(i)] = {"pred": classes[pred], "gold": rows[i]["label"], "words": wl,
                                  "attr": [round(float(x / wa.sum()), 3) for x in wa]}
        summary[key] = {"n": len(share_a), "kannada_attr_share": float(np.mean(share_a)),
                        "kannada_word_share": float(np.mean(share_w)), "median_convergence_gap": float(np.median(gap))}
        print(key, summary[key], flush=True)
        del model, lig
        torch.cuda.empty_cache()
    top = {m: {i: set(np.argsort(-np.array(e["attr"]))[:2].tolist()) for i, e in w.items()} for m, w in words.items()}
    for m in summary:  # mean overlap of the top-2 words with each other model
        o = [len(top[m][i] & top[k][i]) / 2 for k in top if k != m for i in top[m] if i in top[k]]
        summary[m]["top_word_overlap"] = float(np.mean(o)) if o else 0.0
    (ROOT / "results" / "explain_clean.json").write_text(
        json.dumps({"summary": summary, "texts": words}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
