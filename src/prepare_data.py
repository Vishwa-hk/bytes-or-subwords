"""Convert the raw SentiMix (hi-en) and DravidianCodeMix Kannada (kn-en) files into clean JSONL splits.

Output: data/processed/{hien,knen}_{train,dev,test}.jsonl with fields text, label; plus Romanized-Hindi and
English word lexicons derived from SentiMix train language tags (only used by the earlier noise study, tag noise-naft-v1).
"""
import csv
import ftfy
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

URL = re.compile(r"https?\s*:\s*/\s*/\s*\S+|https?://\S+|www\.\S+")


def read_conll(path):
    """SentiMix CoNLL: 'meta\\t<uid>[\\t<label>]' then 'token\\ttag' lines, blank line between tweets."""
    tweets, cur = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("meta\t"):
            if cur:
                tweets.append(cur)
            parts = line.split("\t")
            cur = {"uid": parts[1], "label": parts[2] if len(parts) > 2 else None, "toks": [], "langs": []}
        elif line.strip() and cur is not None:
            parts = line.split("\t")
            if len(parts) >= 2:
                cur["toks"].append(parts[0])
                cur["langs"].append(parts[1])
    if cur:
        tweets.append(cur)
    return tweets


TCO_URL = re.compile(r"https?\s*:?\s*/\s*/?\s*\S*(?:\s*/\s*\S+)*")


def clean_hien(t):
    """Rejoin '@ user' mentions, repair mojibake (the official test file is double-encoded),
    and replace tokenised t.co URL fragments ('https // tco / xyz') with a URL placeholder.
    Token-level language tags are kept for the lexicon used by script-mixing noise."""
    toks, langs = [], []
    i = 0
    while i < len(t["toks"]):
        tok, lg = t["toks"][i], t["langs"][i]
        if tok == "@" and i + 1 < len(t["toks"]):
            toks.append("@user"); langs.append("O"); i += 2
            continue
        toks.append(tok); langs.append(lg); i += 1
    text = ftfy.fix_text(" ".join(toks))
    text = TCO_URL.sub("URL", text)
    text = re.sub(r"\s+", " ", text).strip()
    pairs = [(ftfy.fix_text(a), b) for a, b in zip(toks, langs)]
    return {"text": text, "label": t["label"], "tok_langs": pairs}


def build_hien():
    d = RAW / "sentimix" / "Semeval_2020_task9_data" / "Hinglish"
    test_labels = dict(csv.reader((d / "Hinglish_test_labels.txt").open(encoding="utf-8")))
    splits = {
        "train": read_conll(d / "Hinglish_train_14k_split_conll.txt"),
        "dev": read_conll(d / "Hinglish_dev_3k_split_conll.txt"),
        "test": read_conll(d / "Hinglish_test_unalbelled_conll_updated.txt"),
    }
    for t in splits["test"]:
        t["label"] = test_labels[t["uid"]]
    for name, tweets in splits.items():
        rows = [clean_hien(t) for t in tweets]
        if name == "train":
            build_hindi_lexicon(rows)
        for r in rows:
            r.pop("tok_langs")
        write("hien", name, rows)


def build_hindi_lexicon(rows):
    """Word lists from SentiMix *train* tags: words tagged Hin more often than Eng -> Hindi lexicon,
    the reverse -> English lexicon. Only used by the earlier noise study (which words to transliterate)."""
    hin, eng = Counter(), Counter()
    for r in rows:
        for tok, lg in r["tok_langs"]:
            w = tok.lower()
            if not w.isascii() or not w.isalpha():
                continue
            (hin if lg == "Hin" else eng if lg == "Eng" else Counter())[w] += 1
    hi = sorted(w for w in hin if hin[w] >= 2 and hin[w] > eng[w])
    en = sorted(w for w in eng if eng[w] >= 2 and eng[w] >= hin[w])
    (OUT / "lexicon_hindi_roman.txt").write_text("\n".join(hi), encoding="utf-8")
    (OUT / "lexicon_english.txt").write_text("\n".join(en), encoding="utf-8")
    print(f"lexicons: {len(hi)} Romanized-Hindi words, {len(en)} English words")


def build_knen():
    d = RAW / "dcm" / "DravidianCodeMix"
    for name, fn in [("train", "kannada_sentiment_train.csv"), ("dev", "kannada_sentiment_dev.csv"),
                     ("test", "kannada_sentiment_test.csv")]:
        rows = []
        for line in (d / fn).read_text(encoding="utf-8").splitlines():
            line = line.rstrip()
            if not line or line.lower().startswith("text;"):
                continue
            # format: text;label;  (text itself may contain ';' so split from the right)
            body = line[:-1] if line.endswith(";") else line
            text, _, label = body.rpartition(";")
            label = label.strip()
            text = URL.sub("URL", ftfy.fix_text(text)).strip()
            if text and label:
                rows.append({"text": text, "label": label})
        write("knen", name, rows)


def write(ds, split, rows):
    p = OUT / f"{ds}_{split}.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = Counter(r["label"] for r in rows)
    print(f"{ds:5s} {split:5s} n={len(rows):6d}  {dict(sorted(c.items()))}")


if __name__ == "__main__":
    build_hien()
    build_knen()
