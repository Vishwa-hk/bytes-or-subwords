"""Controlled, seeded noise generator for code-mixed text.

N(x; family, p): every *word* (token containing a letter) is corrupted independently with
probability p using one of the families below. Same (text, family, p, seed) -> same output.

Families
  KEY  keyboard typos: QWERTY-adjacent substitution, insertion, deletion, transposition
  ROM  romanization variants: phonetically equivalent respellings (aa<->a, ee<->i, w<->v, ...)
  SCR  script mixing: Romanized Hindi/Kannada word -> Devanagari/Kannada script (ITRANS rules)
  SOC  social-media orthography: letter elongation, case flips, number-for-word (2, 4, u, r, gr8)
  MIX  one of the four above, drawn uniformly per corrupted word
"""
import random
import re
from functools import lru_cache
from pathlib import Path

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

FAMILIES = ["KEY", "ROM", "SCR", "SOC"]
ALL_FAMILIES = FAMILIES + ["MIX"]
LEX_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"

QWERTY = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
ADJ = {}
for r, row in enumerate(QWERTY):
    for c, ch in enumerate(row):
        nb = set()
        for dr in (-1, 0, 1):
            rr = r + dr
            if 0 <= rr < 3:
                for dc in (-1, 0, 1):
                    cc = c + dc
                    if 0 <= cc < len(QWERTY[rr]) and (dr or dc):
                        nb.add(QWERTY[rr][cc])
        ADJ[ch] = "".join(sorted(nb))

# phonetically equivalent respellings seen in Romanized Hindi / Kannada (both directions)
ROM_RULES = [("aa", "a"), ("a", "aa"), ("ee", "i"), ("i", "ee"), ("oo", "u"), ("u", "oo"),
             ("w", "v"), ("v", "w"), ("z", "j"), ("j", "z"), ("sh", "s"), ("ph", "f"), ("f", "ph"),
             ("kh", "k"), ("q", "k"), ("ai", "e"), ("e", "ai"), ("y", "i"), ("hai", "h"), ("nahi", "nhi"),
             ("th", "t"), ("dh", "d"), ("bh", "b")]
SOC_WORDS = {"to": "2", "too": "2", "for": "4", "you": "u", "are": "r", "great": "gr8", "before": "b4",
             "please": "plz", "love": "luv", "the": "da", "why": "y", "okay": "ok", "thanks": "thx",
             "what": "wat", "because": "coz", "see": "c", "be": "b"}
WORD = re.compile(r"\S+")
HAS_LETTER = re.compile(r"[A-Za-zऀ-෿]")


@lru_cache(maxsize=1)
def english_lexicon():
    p = LEX_DIR / "lexicon_english.txt"
    return set(p.read_text(encoding="utf-8").split()) if p.exists() else set()


def _key(w, rng):
    letters = [i for i, ch in enumerate(w) if ch.lower() in ADJ]
    if not letters:
        return w
    i = rng.choice(letters)
    op = rng.choice(["sub", "ins", "del", "swap"] if len(w) > 2 else ["sub", "ins"])
    ch = w[i].lower()
    if op == "sub":
        return w[:i] + rng.choice(ADJ[ch]) + w[i + 1:]
    if op == "ins":
        return w[:i] + rng.choice(ADJ[ch]) + w[i:]
    if op == "del":
        return w[:i] + w[i + 1:]
    j = i + 1 if i + 1 < len(w) else i - 1
    a, b = sorted((i, j))
    return w[:a] + w[b] + w[a] + w[b + 1:]


def _rom(w, rng):
    low = w.lower()
    cands = [(s, t) for s, t in ROM_RULES if s in low and s != t]
    if not cands:  # fall back to doubling a consonant, a common free variation (e.g. acha/accha)
        cons = [i for i, ch in enumerate(low) if ch.isalpha() and ch not in "aeiou"]
        if not cons:
            return w
        i = rng.choice(cons)
        return w[:i + 1] + w[i] + w[i + 1:]
    s, t = rng.choice(cands)
    starts = [m.start() for m in re.finditer(re.escape(s), low)]
    i = rng.choice(starts)
    return w[:i] + t + w[i + len(s):]


def _scr(w, rng, lang):
    core = re.sub(r"[^A-Za-z]", "", w)
    if not core or not w.isascii() or core.lower() in english_lexicon():
        return w  # only Romanized Indic words are moved to native script
    scheme = sanscript.DEVANAGARI if lang == "hi" else sanscript.KANNADA
    out = transliterate(w.lower(), sanscript.ITRANS, scheme)
    if lang == "hi" and out.endswith("्"):
        out = out[:-1]  # Hindi drops the final schwa: tum -> तुम, not तुम्
    return out


def _soc(w, rng):
    low = w.lower()
    if low in SOC_WORDS and rng.random() < 0.6:
        return SOC_WORDS[low]
    op = rng.choice(["elong", "elong", "case"])
    if op == "case":
        return w.upper() if rng.random() < 0.5 else "".join(
            ch.upper() if rng.random() < 0.5 else ch.lower() for ch in w)
    vowels = [i for i, ch in enumerate(w) if ch.lower() in "aeiouy"]
    i = rng.choice(vowels) if vowels else len(w) - 1
    return w[:i + 1] + w[i] * rng.randint(2, 4) + w[i + 1:]


def corrupt_word(w, family, rng, lang):
    if family == "MIX":
        family = rng.choice(FAMILIES)
    if family == "KEY":
        return _key(w, rng)
    if family == "ROM":
        core = re.sub(r"[^A-Za-z]", "", w).lower()
        return _rom(w, rng) if w.isascii() and core not in english_lexicon() else w
    if family == "SCR":
        return _scr(w, rng, lang)
    if family == "SOC":
        return _soc(w, rng) if w.isascii() else w
    raise ValueError(family)


def corrupt(text, family, p, seed, lang="hi"):
    """Corrupt each word with probability p. lang: 'hi' (Devanagari) or 'kn' (Kannada) for SCR."""
    if p <= 0:
        return text
    rng = random.Random(f"{seed}|{family}|{p}|{text}")
    out = []
    for m in WORD.finditer(text):
        w = m.group(0)
        if w in ("@user", "URL") or not HAS_LETTER.search(w) or rng.random() >= p:
            out.append(w)
        else:
            out.append(corrupt_word(w, family, rng, lang))
    return " ".join(out)


def naft_corrupt(text, rng, q=0.5, pmax=0.3, lang="hi", families=FAMILIES):
    """Noise-aware fine-tuning: with prob q, corrupt with a random family at rate p ~ U(0, pmax)."""
    if rng.random() >= q:
        return text
    fam = rng.choice(list(families))
    p = rng.uniform(0, pmax)
    return corrupt(text, fam, p, seed=rng.random(), lang=lang)


if __name__ == "__main__":
    s = "@user yaar tum bahut acha kaam kar rahe ho , thanks for the great video bhai"
    for f in ALL_FAMILIES:
        print(f"{f:4s}", corrupt(s, f, 0.3, seed=0))
    print("KN  ", corrupt("Bro nin ello hogbutte bedu bro super song", "SCR", 0.5, 0, lang="kn"))
