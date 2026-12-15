"""Pre-generate the fixed corrupted test sets so every model is evaluated on identical text.

data/noisy/{ds}_{FAMILY}_{p}.jsonl for FAMILY in KEY ROM SCR SOC MIX, p in 0.1 0.2 0.3
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from noise import ALL_FAMILIES, corrupt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RATES = [0.1, 0.2, 0.3]
LANG = {"hien": "hi", "knen": "kn"}
SEED = 1234

if __name__ == "__main__":
    out = ROOT / "data" / "noisy"
    out.mkdir(parents=True, exist_ok=True)
    for ds, lang in LANG.items():
        rows = [json.loads(l) for l in (ROOT / "data" / "processed" / f"{ds}_test.jsonl").open(encoding="utf-8")]
        for fam in ALL_FAMILIES:
            for p in RATES:
                with (out / f"{ds}_{fam}_{p}.jsonl").open("w", encoding="utf-8") as f:
                    changed = 0
                    for r in rows:
                        t = corrupt(r["text"], fam, p, SEED, lang)
                        changed += t != r["text"]
                        f.write(json.dumps({"text": t, "label": r["label"]}, ensure_ascii=False) + "\n")
                print(f"{ds} {fam} p={p}: {changed}/{len(rows)} sentences changed")
