"""How each tokenizer splits the two test sets: tokens per text and per character, overall and by script on D2.

  python src/token_stats.py   -> results/token_stats.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from models import MODELS, load_tokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def kannada_share(text):
    """Share of the letters that are in Kannada script (vowel signs count as letters)."""
    letters = [c for c in text if c.isalpha() or "\u0c80" <= c <= "\u0cff"]
    return sum("\u0c80" <= c <= "\u0cff" for c in letters) / max(1, len(letters))


def script_groups(texts):
    s = np.array([kannada_share(t) for t in texts])
    return {"roman": s < 0.1, "mixed": (s >= 0.1) & (s <= 0.9), "kannada": s > 0.9}


def main():
    out = {}
    for d in ["hien", "knen"]:
        texts = [json.loads(l)["text"] for l in (ROOT / "data" / "processed" / f"{d}_test.jsonl").open(encoding="utf-8")]
        chars = np.array([len(t) for t in texts])
        groups = {"all": np.ones(len(texts), bool), **(script_groups(texts) if d == "knen" else {})}
        out[d] = {"n": {g: int(m.sum()) for g, m in groups.items()},
                  "utf8_bytes_per_char": {g: float(sum(len(texts[i].encode()) for i in np.where(m)[0]) / chars[m].sum())
                                          for g, m in groups.items()}}
        for key, s in MODELS.items():
            if s.track == "encdec" and key != "mt5_ed":  # same tokenizer as its encoder-only version
                continue
            tok = load_tokenizer(key)
            n = np.array([len(tok(t)["input_ids"]) for t in texts])
            unk = 0 if tok.unk_token_id is None or key in ("byt5", "myt5", "canine") else \
                float(np.mean([tok.unk_token_id in tok(t)["input_ids"] for t in texts]))
            out[d][key] = {"tokens_per_text": {g: float(n[m].mean()) for g, m in groups.items()},
                           "tokens_per_char": {g: float(n[m].sum() / chars[m].sum()) for g, m in groups.items()},
                           "over_max_len": float((n > s.max_len).mean()), "texts_with_unk": unk}
    (ROOT / "results" / "token_stats.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for d in out:
        print(d, out[d]["n"], {k: round(v, 2) for k, v in out[d]["utf8_bytes_per_char"].items()})
        for key in MODELS:
            if key in out[d]:
                r = out[d][key]
                print(f"  {MODELS[key].pretty:22s} {MODELS[key].tokenizer:15s}", {g: round(v, 2) for g, v in r["tokens_per_char"].items()},
                      "mean len", round(r["tokens_per_text"]["all"], 1), "cut", round(r["over_max_len"], 3), "unk", round(r["texts_with_unk"], 3))


if __name__ == "__main__":
    main()
