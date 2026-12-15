"""Builds the IEEE-style two-column draft of the DEL AAT paper (topic 13) as a .docx.

Usage:  py build_paper.py            -> writes paper_draft.docx next to this script
Inline markup inside paragraph text:
  {cite:a,b}   numbered IEEE citation, numbered in order of first appearance
  [[...]]      placeholder (yellow highlight) - results/decisions still to fill in
  *...*        italic
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

OUT = Path(__file__).with_name("paper_draft.docx")

# --------------------------------------------------------------------------- references
# Verified 2026-12-10 against ACL Anthology / arXiv / publisher pages (see vault note).
REFS = {
    "winata23": 'G. I. Winata, A. F. Aji, Z.-X. Yong, and T. Solorio, "The decades progress on code-switching research in NLP: A systematic survey on trends and challenges," in *Findings of the Association for Computational Linguistics: ACL 2023*, Toronto, Canada, 2023, pp. 2936–2978.',
    "patwa20": 'P. Patwa *et al.*, "SemEval-2020 Task 9: Overview of sentiment analysis of code-mixed tweets," in *Proc. 14th Int. Workshop on Semantic Evaluation (SemEval)*, 2020.',
    "chakravarthi22": 'B. R. Chakravarthi *et al.*, "DravidianCodeMix: Sentiment analysis and offensive language identification dataset for Dravidian languages in code-mixed text," *Language Resources and Evaluation*, vol. 56, 2022.',
    "hande20": 'A. Hande, R. Priyadharshini, and B. R. Chakravarthi, "KanCMD: Kannada CodeMixed dataset for sentiment analysis and offensive language detection," in *Proc. 3rd Workshop on Computational Modeling of People\'s Opinions, Personality, and Emotions in Social Media (PEOPLES)*, 2020.',
    "sennrich16": 'R. Sennrich, B. Haddow, and A. Birch, "Neural machine translation of rare words with subword units," in *Proc. 54th Annu. Meeting of the Association for Computational Linguistics (ACL)*, 2016.',
    "kudo18": 'T. Kudo and J. Richardson, "SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing," in *Proc. EMNLP 2018: System Demonstrations*, 2018.',
    "conneau20": 'A. Conneau *et al.*, "Unsupervised cross-lingual representation learning at scale," in *Proc. 58th Annu. Meeting of the Association for Computational Linguistics (ACL)*, 2020.',
    "khanuja21": 'S. Khanuja *et al.*, "MuRIL: Multilingual representations for Indian languages," arXiv:2103.10730, 2021.',
    "doddapaneni23": 'S. Doddapaneni *et al.*, "Towards leaving no Indic language behind: Building monolingual corpora, benchmark and models for Indic languages," in *Proc. 61st Annu. Meeting of the Association for Computational Linguistics (ACL)*, 2023, pp. 12402–12426.',
    "rust21": 'P. Rust, J. Pfeiffer, I. Vulić, S. Ruder, and I. Gurevych, "How good is your tokenizer? On the monolingual performance of multilingual language models," in *Proc. ACL-IJCNLP*, 2021.',
    "mielke21": 'S. J. Mielke *et al.*, "Between words and characters: A brief history of open-vocabulary modeling and tokenization in NLP," arXiv:2112.10508, 2021.',
    "clark22": 'J. H. Clark, D. Garrette, I. Turc, and J. Wieting, "CANINE: Pre-training an efficient tokenization-free encoder for language representation," *Transactions of the Association for Computational Linguistics*, vol. 10, 2022.',
    "xue22": 'L. Xue *et al.*, "ByT5: Towards a token-free future with pre-trained byte-to-byte models," *Transactions of the Association for Computational Linguistics*, vol. 10, 2022.',
    "tay22": 'Y. Tay *et al.*, "Charformer: Fast character transformers via gradient-based subword tokenization," in *Proc. Int. Conf. on Learning Representations (ICLR)*, 2022.',
    "rust23": 'P. Rust, J. F. Lotz, E. Bugliarello, E. Salesky, M. de Lhoneux, and D. Elliott, "Language modelling with pixels," in *Proc. Int. Conf. on Learning Representations (ICLR)*, 2023.',
    "wang24": 'J. Wang, T. Gangavarapu, J. N. Yan, and A. M. Rush, "MambaByte: Token-free selective state space model," arXiv:2401.13660, 2024.',
    "pagnoni24": 'A. Pagnoni *et al.*, "Byte latent transformer: Patches scale better than tokens," arXiv:2412.09871, 2024.',
    "belinkov18": 'Y. Belinkov and Y. Bisk, "Synthetic and natural noise both break neural machine translation," in *Proc. Int. Conf. on Learning Representations (ICLR)*, 2018.',
    "pruthi19": 'D. Pruthi, B. Dhingra, and Z. C. Lipton, "Combating adversarial misspellings with robust word recognition," in *Proc. 57th Annu. Meeting of the Association for Computational Linguistics (ACL)*, 2019.',
    "kumar20": 'A. Kumar, P. Makhija, and A. Gupta, "Noisy text data: Achilles\' heel of BERT," in *Proc. 6th Workshop on Noisy User-generated Text (W-NUT)*, 2020, pp. 16–21.',
    "khanuja20": 'S. Khanuja, S. Dandapat, A. Srinivasan, S. Sitaram, and M. Choudhury, "GLUECoS: An evaluation benchmark for code-switched NLP," in *Proc. 58th Annu. Meeting of the Association for Computational Linguistics (ACL)*, 2020.',
    "aguilar20": 'G. Aguilar, S. Kar, and T. Solorio, "LinCE: A centralized benchmark for linguistic code-switching evaluation," in *Proc. 12th Language Resources and Evaluation Conf. (LREC)*, 2020.',
    "nayak22": 'R. Nayak and R. Joshi, "L3Cube-HingCorpus and HingBERT: A code mixed Hindi-English dataset and BERT language models," in *Proc. WILDRE-6 Workshop at LREC 2022*, Marseille, France, 2022, pp. 7–12.',
    "zhang23": 'R. Zhang, S. Cahyawijaya, J. C. B. Cruz, G. I. Winata, and A. F. Aji, "Multilingual large language models are not (yet) code-switchers," in *Proc. Conf. on Empirical Methods in Natural Language Processing (EMNLP)*, 2023, pp. 12567–12582.',
    "sundararajan17": 'M. Sundararajan, A. Taly, and Q. Yan, "Axiomatic attribution for deep networks," in *Proc. 34th Int. Conf. on Machine Learning (ICML)*, 2017.',
    "loshchilov19": 'I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. on Learning Representations (ICLR)*, 2019.',
    "shazeer18": 'N. Shazeer and M. Stern, "Adafactor: Adaptive learning rates with sublinear memory cost," in *Proc. 35th Int. Conf. on Machine Learning (ICML)*, 2018.',
    "dror18": 'R. Dror, G. Baumer, S. Shlomov, and R. Reichart, "The hitchhiker\'s guide to testing statistical significance in natural language processing," in *Proc. 56th Annu. Meeting of the Association for Computational Linguistics (ACL)*, 2018.',
    "sun23": 'J. Sun, P. Fernandes, X. Wang, and G. Neubig, "A multi-dimensional evaluation of tokenizer-free multilingual pretrained models," in *Findings of the Association for Computational Linguistics: EACL 2023*, Dubrovnik, Croatia, 2023, pp. 1725–1735.',
    "mamta23": 'Mamta, Z. Ahmad, and A. Ekbal, "Elevating code-mixed text handling through auditory information of words," in *Proc. Conf. on Empirical Methods in Natural Language Processing (EMNLP)*, Singapore, 2023, pp. 15918–15932.',
    "stickland23": 'A. Cooper Stickland, S. Sengupta, J. Krone, S. Mansour, and H. He, "Robustification of multilingual language models to real-world noise in crosslingual zero-shot settings with robust contrastive pretraining," in *Proc. 17th Conf. of the European Chapter of the Association for Computational Linguistics (EACL)*, Dubrovnik, Croatia, 2023, pp. 1375–1391.',
    "petrov23": 'A. Petrov, E. La Malfa, P. Torr, and A. Bibi, "Language model tokenizers introduce unfairness between languages," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 36, 2023.',
    "ahia23": 'O. Ahia *et al.*, "Do all languages cost the same? Tokenization in the era of commercial language models," in *Proc. Conf. on Empirical Methods in Natural Language Processing (EMNLP)*, Singapore, 2023, pp. 9904–9923.',
    "chai24": 'Y. Chai, Y. Fang, Q. Peng, and X. Li, "Tokenization falling short: On subword robustness in large language models," in *Findings of the Association for Computational Linguistics: EMNLP 2024*, Miami, FL, USA, 2024, pp. 1582–1599.',
    "husain24": 'J. A. Husain *et al.*, "RomanSetu: Efficiently unlocking multilingual capabilities of large language models via romanization," in *Proc. 62nd Annu. Meeting of the Association for Computational Linguistics (ACL)*, Bangkok, Thailand, 2024, pp. 15593–15615.',
    "kartik24": 'Kartik, S. Soni, A. Kunchukuttan, T. Chakraborty, and M. S. Akhtar, "Synthetic data generation and joint learning for robust code-mixed translation," in *Proc. Joint Int. Conf. on Computational Linguistics, Language Resources and Evaluation (LREC-COLING)*, Torino, Italy, 2024, pp. 15480–15492.',
    "limisiewicz24": 'T. Limisiewicz, T. Blevins, H. Gonen, O. Ahia, and L. Zettlemoyer, "MYTE: Morphology-driven byte encoding for better and fairer multilingual language modeling," in *Proc. 62nd Annu. Meeting of the Association for Computational Linguistics (ACL)*, Bangkok, Thailand, 2024, pp. 15059–15076.',
    "ahia24": 'O. Ahia *et al.*, "MAGNET: Improving the multilingual fairness of language models with adaptive gradient-based tokenization," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 37, 2024.',
    "aliakbarzadeh25": 'A. Aliakbarzadeh, L. Flek, and A. Karimi, "Exploring robustness of multilingual LLMs on real-world noisy data," arXiv:2501.08322, 2025.',
    "michail25": 'A. Michail, J. Opitz, Y. Wang, R. Meister, R. Sennrich, and S. Clematide, "Cheap character noise for OCR-robust multilingual embeddings," in *Findings of the Association for Computational Linguistics: ACL 2025*, Vienna, Austria, 2025, pp. 11705–11716.',
}
cite_order: list[str] = []


def cite_numbers(keys):
    nums = []
    for k in keys:
        k = k.strip()
        if k not in REFS:
            raise KeyError(f"unknown citation key {k}")
        if k not in cite_order:
            cite_order.append(k)
        nums.append(cite_order.index(k) + 1)
    nums.sort()
    # compress consecutive runs: [3]-[5]
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"[{nums[i]}]–[{nums[j]}]" if j - i >= 2 else ", ".join(f"[{n}]" for n in nums[i:j + 1]))
        i = j + 1
    return ", ".join(out)


# --------------------------------------------------------------------------- docx helpers
doc = Document()
TOKEN = re.compile(r"(\{cite:[^}]+\}|\[\[.*?\]\]|\*[^*]+\*)")


def add_runs(p, text, size=None, bold=False, italic=False):
    for part in TOKEN.split(text):
        if not part:
            continue
        hl, it, t = False, italic, part
        if part.startswith("{cite:"):
            t = cite_numbers(part[6:-1].split(","))
        elif part.startswith("[[") and part.endswith("]]"):
            t, hl = "[" + part[2:-2] + "]", True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            t, it = part[1:-1], not italic
        r = p.add_run(t)
        r.bold, r.italic = bold, it
        if size:
            r.font.size = Pt(size)
        if hl:
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p


def para(text, size=10, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, italic=False, after=0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = align
    pf.space_after = Pt(after)
    pf.space_before = Pt(0)
    pf.first_line_indent = Inches(0.2) if indent else None
    add_runs(p, text, size=size, bold=bold, italic=italic)
    return p


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV", "XVI"]
h1_count = 0
h2_count = 0


def h1(title):
    global h1_count, h2_count
    h2_count = 0
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    label = f"{ROMAN[h1_count]}. " if title != "References" else ""
    r = p.add_run(label + title)
    r.font.small_caps = True
    r.font.size = Pt(10)
    h1_count += 1 if title != "References" else 0


def h2(title):
    global h2_count
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"{chr(65 + h2_count)}. {title}")
    r.italic = True
    r.font.size = Pt(10)
    h2_count += 1


def equation(text, number):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    add_runs(p, text, size=10, italic=True)
    r = p.add_run(f"  ({number})")
    r.font.size = Pt(10)


def bullet(text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.left_indent = Inches(0.2)
    pf.first_line_indent = Inches(-0.12)
    p.add_run("• ").font.size = Pt(10)
    add_runs(p, text, size=10)
    return p


table_count = 0
fig_count = 0


def set_cell_border(cell, **edges):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge, val in edges.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), "6")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)


def table(title, header, rows, note=None):
    """IEEE table: caption above ('TABLE I' + small-caps title), booktabs-like rules."""
    global table_count
    table_count += 1
    cap = doc.add_paragraph()
    cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(6)
    cap.paragraph_format.keep_with_next = True
    r = cap.add_run(f"TABLE {ROMAN[table_count - 1]}")
    r.font.size = Pt(8)
    cap2 = doc.add_paragraph()
    cap2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap2.paragraph_format.space_after = Pt(3)
    cap2.paragraph_format.keep_with_next = True
    r = cap2.add_run(title)
    r.font.size = Pt(8)
    r.font.small_caps = True
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ci, h in enumerate(header):
        c = t.rows[0].cells[ci]
        c.paragraphs[0].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(c.paragraphs[0], h, size=8, bold=True)
        set_cell_border(c, top="single", bottom="single")
    for ri, row in enumerate(rows, start=1):
        for ci, val in enumerate(row):
            c = t.rows[ri].cells[ci]
            c.paragraphs[0].paragraph_format.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER)
            add_runs(c.paragraphs[0], val, size=8)
            if ri == len(rows):
                set_cell_border(c, bottom="single")
    if note:
        n = para(note, size=7, indent=False, after=4)
        n.paragraph_format.space_before = Pt(2)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure_placeholder(caption, height_in=1.4):
    global fig_count
    fig_count += 1
    box = doc.add_table(rows=1, cols=1)
    box.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = box.rows[0].cells[0]
    for e in ("top", "bottom", "left", "right"):
        set_cell_border(c, **{e: "dashed"})
    p = c.paragraphs[0]
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(height_in * 30)
    p.paragraph_format.space_after = Pt(height_in * 30)
    add_runs(p, "[[figure to be generated from the notebook]]", size=8)
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(3)
    cap.paragraph_format.space_after = Pt(6)
    cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(cap, f"Fig. {fig_count}. " + caption, size=8)


# --------------------------------------------------------------------------- page setup
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin, sec.bottom_margin = Inches(0.75), Inches(1.0)
sec.left_margin = sec.right_margin = Inches(0.625)

st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.font.size = Pt(10)
st.paragraph_format.space_after = Pt(0)
st.paragraph_format.line_spacing = 1.0

# --------------------------------------------------------------------------- title block (1 column)
p = doc.add_paragraph()
p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(10)
r = p.add_run("Bytes or Subwords? Robustness of Byte-Level and Subword Encoders to Spelling Noise, "
              "Transliteration and Code-Mixing in Indian Social-Media Text")
r.font.size = Pt(22)

authors = [
    ("Vishwa H", "Dept. of Artificial Intelligence and Machine Learning", "BMS College of Engineering", "Bengaluru, India"),
    ("Varun T", "Dept. of Artificial Intelligence and Machine Learning", "BMS College of Engineering", "Bengaluru, India"),
    ("Vikhyaath M", "Dept. of Artificial Intelligence and Machine Learning", "BMS College of Engineering", "Bengaluru, India"),
]
at = doc.add_table(rows=1, cols=len(authors))
at.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, a in enumerate(authors):
    cell = at.rows[0].cells[i]
    cp = cell.paragraphs[0]
    cp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(cp, a[0], size=11)
    for line in a[1:]:
        q = cell.add_paragraph()
        q.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(q, line, size=9, italic=(line == a[1] or line == a[2]))
doc.add_paragraph().paragraph_format.space_after = Pt(6)

# two-column body
body = doc.add_section(WD_SECTION.CONTINUOUS)
cols = body._sectPr.xpath("./w:cols")
cols = cols[0] if cols else OxmlElement("w:cols")
cols.set(qn("w:num"), "2")
cols.set(qn("w:space"), "360")
if cols.getparent() is None:
    body._sectPr.append(cols)

# --------------------------------------------------------------------------- abstract
ab = doc.add_paragraph()
ab.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
ab.paragraph_format.first_line_indent = Inches(0.2)
r = ab.add_run("Abstract—")
r.bold, r.italic, r.font.size = True, True, Pt(9)
add_runs(ab, (
    "Most Indian social-media users write in Roman script, mix Hindi or Kannada with English inside a "
    "single sentence, and spell words the way they sound. Subword tokenizers built from clean, largely "
    "monolingual corpora fragment such text into long chains of rare pieces, and small spelling "
    "changes can produce entirely different segmentations. Tokenization-free encoders that read raw "
    "characters or UTF-8 bytes avoid this failure mode in principle, but process sequences several times "
    "longer. We present a controlled comparison of two byte/character-level encoders (ByT5-small and "
    "CANINE-S) against three subword multilingual encoders (XLM-R, MuRIL and IndicBERT v2) on "
    "Hindi–English and Kannada–English code-mixed sentiment classification. A reproducible noise "
    "generator injects five families of corruption (keyboard typos, romanization variants, script "
    "mixing, social-media orthography and their combination) at graded rates, so that robustness can be "
    "measured as a degradation curve rather than a single score. We further propose noise-aware "
    "fine-tuning, which corrupts training examples on the fly at no inference cost, and test whether it "
    "closes the robustness gap between the two model families. On Hindi–English, all five encoders "
    "reach about 69–70 macro-F1 on clean text, but ByT5 loses on average only 0.6 points under noise "
    "against 1.1 for the most robust subword model (IndicBERT v2; Wilcoxon p < 0.001). The character-level "
    "CANINE is not more robust than the subword models, so the benefit comes from byte input combined with "
    "byte-level pre-training rather than from removing the tokenizer alone. On the harder five-class "
    "Kannada–English task, byte/character models again degrade less but ByT5 is about 5 points weaker "
    "on clean text. Noise-aware fine-tuning raises clean and noisy macro-F1 by 1–2 points for XLM-R on "
    "both datasets, ByT5 on Hindi–English and IndicBERT v2 on Kannada–English, also helps on noise "
    "families held out of training, and makes NAFT-trained subword models the best noisy "
    "Kannada–English systems. Robustness has a cost: ByT5 reads 3× longer "
    "sequences and is roughly 13× slower at inference. All results are mean ± std over three seeds "
    "on a single 16 GB GPU."), size=9, bold=True)

kw = doc.add_paragraph()
kw.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
kw.paragraph_format.first_line_indent = Inches(0.2)
kw.paragraph_format.space_after = Pt(6)
r = kw.add_run("Index Terms—")
r.bold, r.italic, r.font.size = True, True, Pt(9)
add_runs(kw, "code-mixing, tokenization-free models, ByT5, CANINE, robustness, noisy text, "
             "Indian languages, sentiment analysis", size=9, bold=True)

# --------------------------------------------------------------------------- I. Introduction
h1("Introduction")
para("A large share of the text that Indian users write online is code-mixed: a single comment switches "
     "between Hindi or Kannada and English, is usually typed in Roman script rather than Devanagari or "
     "Kannada script, and has no agreed spelling. The same Hindi word may appear as *pyaar*, *pyar* or "
     "*pyaaar*, and a writer may drop vowels, repeat letters for emphasis or switch scripts mid-sentence. "
     "Code-switching has been studied for decades, yet it remains a hard setting for modern NLP systems "
     "{cite:winata23}, and even large multilingual language models still fall behind much smaller "
     "fine-tuned models on code-switched tasks {cite:zhang23}.")
para("A central reason is the tokenizer. Multilingual encoders such as XLM-R {cite:conneau20}, MuRIL "
     "{cite:khanuja21} and IndicBERT v2 {cite:doddapaneni23} split text into subword units learned by "
     "BPE or SentencePiece {cite:sennrich16,kudo18} on large, mostly clean corpora. Romanized and "
     "misspelled words are rare in those corpora, so they are broken into many short, low-information "
     "pieces, and a single typo can change the whole segmentation of a word. Tokenizers also split "
     "text in some languages and scripts into several times more units than others {cite:petrov23,ahia23}, "
     "and even large language models remain sensitive to character-level perturbations {cite:chai24}.")
para("Tokenization-free models offer an alternative. CANINE {cite:clark22} reads Unicode characters "
     "directly and downsamples them inside the network, and ByT5 {cite:xue22} operates on raw UTF-8 bytes "
     "and was reported to be markedly more robust to synthetic noise than its subword counterpart mT5. "
     "The price is efficiency: a byte sequence is several times longer than the equivalent subword "
     "sequence, and characters in Indic scripts take three bytes each in UTF-8. It is therefore an open, "
     "practical question whether byte-level robustness carries over to *Romanized, code-mixed Indian "
     "text*, against subword models that were pre-trained specifically on Indian languages, and whether "
     "the robustness gain is worth the extra compute.")
para("This paper addresses that question with a controlled study. Our contributions are:")
bullet("A head-to-head comparison of two tokenization-free encoders (ByT5-small, CANINE-S) and three "
       "subword encoders (XLM-R, MuRIL, IndicBERT v2) on Hindi–English and Kannada–English sentiment "
       "classification, under one shared training and evaluation protocol.")
bullet("A reproducible, rule-based noise generator covering five noise families that are typical of "
       "Indian social-media text, applied at graded rates so that robustness is measured as a "
       "degradation curve and analysed by noise type and by language/script.")
bullet("Noise-aware fine-tuning (NAFT), a training-time augmentation that costs nothing at inference, "
       "and an ablation showing whether it lets cheaper subword models match byte-level robustness, "
       "including on noise types held out during training.")
bullet("An efficiency analysis (parameters, sequence length, latency, peak GPU memory, training time) "
       "and an explainability analysis with Integrated Gradients that relates robustness to how each "
       "model attributes its decision to corrupted words.")
para("Section II reviews related work. Section III describes the data, noise generator, models and the "
     "proposed modification. Section IV gives the experimental setup, Section V the results, and "
     "Section VI discusses them. Section VII relates the work to the UN Sustainable Development Goals, "
     "and Section VIII concludes.")

# --------------------------------------------------------------------------- II. Related work
h1("Related Work")
para("This review focuses on work published from 2023 onwards. Older models and datasets that we build on "
     "are cited where they are used in Sections III and IV.")
h2("Tokenization Cost and Fairness Across Languages")
para("Petrov *et al.* {cite:petrov23} show that the same content can need up to 15 times more tokens in "
     "some languages than in others, and that even character- and byte-level models show gaps above four "
     "times for some language pairs. Ahia *et al.* {cite:ahia23} find that speakers of many languages pay "
     "more for commercial language-model APIs while getting weaker results, because their text needs about "
     "five times as many tokens. For Indian languages, RomanSetu {cite:husain24} shows that romanized text "
     "reduces token fertility by 2–4 times compared with native script and lets English-centric LLMs reach "
     "comparable or better task performance. IndicBERT v2 {cite:doddapaneni23} trains an Indic-specific "
     "encoder on the 20.9-billion-token IndicCorp v2 and reaches better average performance on the "
     "IndicXTREME benchmark than strong multilingual baselines.")
h2("Tokenizer-Free and Byte-Level Models")
para("Sun *et al.* {cite:sun23} compare tokenizer-free models (CANINE, ByT5) with subword models (mBERT, "
     "mT5) on robustness to fine-tuning settings, data efficiency and inference cost, and conclude that "
     "subword models are still the most practical choice in many settings because they reach similar "
     "performance at lower latency and memory. Recent work attacks the cost of byte sequences directly: "
     "MYTE {cite:limisiewicz24} assigns byte codes to morphemes instead of characters, giving shorter "
     "encodings especially for non-Latin scripts; MAGNET {cite:ahia24} learns script-specific segment "
     "boundaries over bytes for more equitable segmentation; MambaByte {cite:wang24} replaces attention "
     "with a selective state-space model; and the Byte Latent Transformer {cite:pagnoni24} groups bytes into "
     "dynamic, entropy-based patches. PIXEL {cite:rust23} renders text as images, which makes it robust "
     "to orthographic variation. None of these evaluates on Romanized, code-mixed Indian text.")
h2("Robustness to Noisy Text")
para("Chai *et al.* {cite:chai24} find that scaling language models does not remove their sensitivity to "
     "typos and other character-level variation, and that subword regularization such as BPE-dropout helps. "
     "Aliakbarzadeh *et al.* {cite:aliakbarzadeh25} build a dictionary of real-world typos from Wikipedia "
     "edit history and show that, among nine multilingual models, mT5 variants are generally the most "
     "robust. On the training side, Robust Contrastive Pretraining {cite:stickland23} combines noise "
     "augmentation with a contrastive loss and improves multilingual tasks on both noisy and clean data, "
     "and Michail *et al.* {cite:michail25} make multilingual sentence embeddings robust to OCR errors by "
     "contrastive fine-tuning on randomly noised text. These studies use typo- or OCR-style noise in "
     "standard scripts; they do not model transliteration or script mixing.")
h2("Code-Mixed NLP for Indian Languages")
para("A survey of over 400 papers by Winata *et al.* {cite:winata23} traces how code-switching research "
     "moved from linguistic theory to machine-learning models and lists open challenges. Zhang *et al.* "
     "{cite:zhang23} show that multilingual LLMs prompted zero- or few-shot still underperform much smaller "
     "fine-tuned models on code-switched sentiment analysis, translation, summarization and language "
     "identification, which motivates our use of fine-tuned encoders. Mamta *et al.* {cite:mamta23} add "
     "phonetic (SOUNDEX) information to masked-language-model pre-training so that BERT and RoBERTa handle "
     "the spelling perturbations common in code-mixed Hinglish. Kartik *et al.* {cite:kartik24} build a "
     "4.2M-pair synthetic Hinglish–English corpus and a perturbation-based joint-training model for robust "
     "code-mixed translation, sharing parameters across clean and noisy words.")
table("Summary of Reviewed Work (2023 Onwards)",
      ["Work", "Focus", "Gap w.r.t. this paper"],
      [["{cite:petrov23}, {cite:ahia23}", "Token-count disparity across languages", "Cost only; no robustness"],
       ["{cite:husain24}", "Romanization for Indic LLMs", "Clean text; no noise"],
       ["{cite:doddapaneni23}", "Indic subword encoder", "No byte-level comparison"],
       ["{cite:sun23}", "Tokenizer-free vs subword", "Not code-mixed; no graded noise"],
       ["{cite:limisiewicz24}, {cite:ahia24}", "Fairer byte encodings", "Pre-training; no code-mixed eval"],
       ["{cite:wang24}, {cite:pagnoni24}", "Efficient byte models", "English-centric evaluation"],
       ["{cite:rust23}", "Pixel-based LM", "Not Indic code-mixed"],
       ["{cite:chai24}, {cite:aliakbarzadeh25}", "LLM typo robustness", "Typos only; no script mixing"],
       ["{cite:stickland23}, {cite:michail25}", "Noise-augmented training", "Not byte vs subword; not Indic"],
       ["{cite:winata23}, {cite:zhang23}", "Code-switching survey / LLMs", "No noise-type analysis"],
       ["{cite:mamta23}", "Phonetic pre-training, Hinglish", "Needs re-pretraining; no byte models"],
       ["{cite:kartik24}", "Robust code-mixed MT", "Translation; no byte vs subword"]])
h2("Research Gap")
para("Recent work establishes that tokenizers treat languages and scripts unequally {cite:petrov23,ahia23}, "
     "that tokenizer-free models are often less practical than subword ones {cite:sun23}, and that "
     "noise-augmented training improves robustness {cite:stickland23,kartik24,michail25}. To our knowledge, "
     "no study compares byte/character-level and Indic-specific subword encoders on code-mixed Indian text "
     "under *controlled, graded* noise that includes transliteration and script mixing, separates the "
     "effect by noise type and language pair, and weighs robustness against compute cost. It is also "
     "untested whether noise-aware fine-tuning lets subword models match byte-level robustness on noise "
     "types they never saw in training. This paper targets that gap.")

# --------------------------------------------------------------------------- III. Methodology
h1("Methodology")
h2("Task and Datasets")
para("We study sentence-level sentiment classification, which is available for both language pairs and "
     "fits comfortably in a 16 GB GPU budget. Table II summarises the datasets.")
para("*D1, Hindi–English (SentiMix).* The SemEval-2020 Task 9 corpus {cite:patwa20} contains 20,000 "
     "code-mixed tweets labelled positive, negative or neutral, with a language tag (Hindi, English or "
     "other) for every token. We use the official 14,000/3,000/3,000 train/validation/test split. The "
     "token-level tags of the *training* split are used only to build two word lists — Romanized-Hindi "
     "words (7,527) and English words (4,251) — that tell the script-mixing noise which words to "
     "transliterate. The released test file is double-encoded (UTF-8 read as Windows-1252) for 1,744 of "
     "its 3,000 tweets; we repair it with ftfy before use.")
para("*D2, Kannada–English (DravidianCodeMix).* The Kannada subset of DravidianCodeMix "
     "{cite:chakravarthi22,hande20} contains 7,671 YouTube comments (6,136/767/768 after removing empty lines) written in Roman "
     "script, Kannada script or a mixture; 29% of test comments are mostly in Kannada script. We keep "
     "all five official labels: positive, negative, mixed feelings, unknown state and not-Kannada. The "
     "distribution is skewed (positive is 5.1 times the size of mixed feelings), so the imbalance "
     "handling in Section IV-D applies.")
para("Preprocessing is deliberately minimal: URLs and user "
     "mentions are replaced by placeholder tokens, and no spelling normalization or transliteration is "
     "applied, because such normalization would remove exactly the variation under study.")
table("Dataset Statistics",
      ["Dataset", "Pair", "Train", "Val", "Test", "Classes"],
      [["D1 SentiMix", "hi–en", "14,000", "3,000", "3,000", "3"],
       ["D2 DravidianCodeMix", "kn–en", "6,136", "767", "768", "5"]],
      note="Training class counts — D1: negative 4,102, neutral 5,264, positive 4,634. D2: positive 2,813, "
           "negative 1,182, not-Kannada 918, unknown state 676, mixed feelings 547. Mean length: 23.5 "
           "words (D1), 7.8 words (D2).")

h2("Controlled Noise Generator")
para("To measure robustness as a function of noise strength, we corrupt the *test* set with a "
     "deterministic, seeded generator N(x; t, p). It corrupts each word of sentence x independently with "
     "probability p, using noise family t:")
bullet("*Keyboard typos (KEY):* one character substitution using a QWERTY-adjacency map, insertion, "
       "deletion or transposition of adjacent characters.")
bullet("*Romanization variants (ROM):* phonetically equivalent respellings common in Romanized Hindi "
       "and Kannada, such as vowel lengthening or dropping (aa↔a, ee↔i, oo↔u), w↔v, z↔j, sh↔s and "
       "doubled consonants.")
bullet("*Script mixing (SCR):* the Romanized Hindi or Kannada word is transliterated into Devanagari "
       "or Kannada script with a rule-based transliterator, producing mixed-script sentences. A Roman-script word is treated as Hindi/Kannada "
       "if it is not in the English word list built from the D1 training tags.")
bullet("*Social-media orthography (SOC):* letter repetition for emphasis, case flipping and "
       "number-for-word substitutions (e.g., 2 for to, 4 for for).")
bullet("*Mixed (MIX):* for each corrupted word, one of the four families above is drawn uniformly.")
para("We evaluate p ∈ {0, 0.1, 0.2, 0.3}. Because the generator is seeded, every model sees exactly the "
     "same corrupted test sentences, which makes paired comparisons possible. At p = 0.3, MIX noise changes "
     "97% of D1 test sentences but only 58% of D2 sentences, because Kannada-script comments contain few "
     "Roman-script words for the generator to corrupt.")

h2("Models")
para("All models are used as encoders with the same classification head: mean pooling over the final "
     "hidden states, dropout and a linear layer. Table III lists them. The subword models are XLM-R-base "
     "{cite:conneau20}, MuRIL-base {cite:khanuja21} and IndicBERT v2 {cite:doddapaneni23}. The "
     "tokenization-free models are CANINE-S {cite:clark22}, which reads Unicode code points, and the "
     "encoder of ByT5-small {cite:xue22}, which reads UTF-8 bytes. Batches are padded dynamically; the maximum "
     "length (128 subwords, 512 characters for CANINE, 384 bytes for ByT5) truncates no D1 input and "
     "1.7–3.1% of D2 inputs, depending on the split, for ByT5. Table III also reports tokenizer fragmentation: subword models need 1.6–1.7 pieces per "
     "word on D1 and 2.1–2.3 on D2, whereas CANINE and ByT5 need 4.9–5.0 units per word on D1 and 6.8 "
     "and 10.3 on D2, where Kannada-script characters cost three UTF-8 bytes each.")
table("Models Compared",
      ["Model", "Unit", "Params", "Units/word D1", "Units/word D2"],
      [["XLM-R-base", "SentencePiece", "278.0M", "1.68", "2.27"],
       ["MuRIL-base", "WordPiece", "237.6M", "1.64", "2.23"],
       ["IndicBERT v2", "WordPiece", "278.0M", "1.65", "2.06"],
       ["CANINE-S", "Unicode char", "132.1M", "4.87", "6.75"],
       ["ByT5-small (enc.)", "UTF-8 byte", "217.7M", "4.96", "10.26"]],
      note="Parameter counts include the classification head. Only the encoder of ByT5-small is used. "
           "Units/word = input units (incl. special tokens) per whitespace word on the training set.")

h2("Proposed Modification: Noise-Aware Fine-Tuning")
para("The baseline protocol fine-tunes every model on the clean training set. As our single "
     "modification, we propose *noise-aware fine-tuning* (NAFT). At every training step, each example "
     "is corrupted with probability q by N(x; t, p), where the family t is drawn uniformly from {KEY, "
     "ROM, SCR, SOC} and the rate p is drawn uniformly from [0, 0.3]. The label is unchanged. NAFT adds no "
     "parameters and no inference cost, and it is applied identically to all five models.")
para("NAFT tests a specific hypothesis: the robustness advantage of byte-level models comes mainly from "
     "never having *seen* noisy segmentations during fine-tuning, rather than from an architectural "
     "limitation of subword models. If the hypothesis holds, NAFT should close most of the gap, and the "
     "cheaper subword models would remain the better practical choice. To check that NAFT does not "
     "simply memorise the generator, an ablation trains with one family held out and tests on that "
     "family only.")

# --------------------------------------------------------------------------- IV. Experimental setup
h1("Experimental Setup")
h2("Training and Optimization Record")
para("All experiments run on a single NVIDIA RTX 5060 Ti GPU (16 GB) using PyTorch 2.11 and Hugging Face "
     "Transformers 5.27; every setting also fits a free 16 GB Colab T4. Subword models and CANINE are fine-tuned with AdamW {cite:loshchilov19} (weight decay "
     "0.01), linear warm-up over the first 10% of steps followed by linear decay, and fp16 mixed "
     "precision. ByT5 is fine-tuned in fp32 with Adafactor {cite:shazeer18}, because T5-family models "
     "are numerically unstable in fp16. The effective batch size is 32 for every model, using gradient "
     "accumulation where the per-device batch has to be smaller (ByT5: 8 × 4). Training runs for up to "
     "four epochs (three for ByT5, whose epochs are about four times slower) with early stopping on "
     "validation macro-F1 and a patience of one epoch; the best validation checkpoint is evaluated. "
     "Inputs are truncated to 128 subword tokens, 512 characters (CANINE) or 384 bytes (ByT5). The "
     "384-byte limit, chosen to fit ByT5 in memory, truncates no D1 example and 3.1% of D2 test examples, "
     "mostly long Kannada-script comments whose characters take three bytes each.")
para("Learning rates are chosen by a small, documented grid search on the D1 validation set with one "
     "seed: {1e-5, 2e-5, 5e-5} for AdamW models and {1e-4, 3e-4, 1e-3} for ByT5 with Adafactor. The "
     "chosen values are then fixed for all datasets. NAFT uses q = 0.5, and an ablation over "
     "q ∈ {0.25, 0.5, 0.75} is reported. For every run we log wall-clock training time and peak GPU memory. "
     "To keep the search affordable it uses 30% of the D1 training set and two epochs. The selected "
     "learning rates are 2e-5 for XLM-R and MuRIL, 5e-5 for IndicBERT v2 and CANINE, and 1e-3 for ByT5.")
h2("Evaluation Metrics")
para("The primary metric is macro-F1, which weights all classes equally. We also report accuracy, "
     "per-class precision and recall, and confusion matrices. Robustness at noise rate p is summarised "
     "by the absolute drop and by the relative retained performance:")
equation("ΔF1(t, p) = F1(t, 0) − F1(t, p)", 1)
equation("RR(t, p) = F1(t, p) / F1(t, 0)", 2)
para("To explain *why* subword "
     "models degrade, we measure tokenizer fragmentation: the average number of subword pieces per word "
     "on clean versus noisy text. Efficiency is reported as parameter count, mean input sequence length, "
     "inference latency per 1,000 sentences, peak GPU memory and training time.")
h2("Seeds and Statistical Testing")
para("Every configuration is trained with three random seeds and reported as mean ± standard deviation. "
     "Robustness differences between the most robust byte-level and the most robust subword model, and "
     "between baseline and NAFT training, are tested with a one-sided Wilcoxon signed-rank test over the "
     "paired noisy conditions (5 families × 3 rates × 3 seeds = 45 pairs), since every model is evaluated "
     "on identical corrupted test sets. Clean-test differences are tested with a paired bootstrap "
     "(2,000 resamples, seed 1 predictions), following the recommendations of Dror *et al.* {cite:dror18}. We use a "
     "significance level of 0.05.")
h2("Class Imbalance")
para("We report the class distribution of every dataset. Where the largest class is more than twice "
     "the size of the smallest, as in D2, the cross-entropy loss is weighted by inverse class "
     "frequency. We compare weighted and unweighted training on one model to justify this choice. "
     "D1 is roughly balanced (train: negative 4,102, neutral 5,264, positive 4,634; ratio 1.3), so it is "
     "trained unweighted. D2 is skewed (train: Positive 2,813, Negative 1,182, not-Kannada 918, "
     "unknown_state 676, Mixed_feelings 547; ratio 5.1), so it uses the weighted loss.")
h2("Explainability")
para("We use Integrated Gradients {cite:sundararajan17} with respect to the input embeddings. For byte "
     "and character models, attributions are summed over the bytes or characters of each word, so that "
     "all five models are compared at the word level. We measure the share of attribution that falls on "
     "corrupted words and inspect failure cases where noise flips a prediction.")

# --------------------------------------------------------------------------- V. Results
import json as _json
RES = Path(__file__).resolve().parents[1] / "results"
SUMM = _json.loads((RES / "summary.json").read_text(encoding="utf-8")) if (RES / "summary.json").exists() else {}
MKEYS = ["xlmr", "muril", "indicbert2", "canine", "byt5"]
MNAME = {"xlmr": "XLM-R-base", "muril": "MuRIL-base", "indicbert2": "IndicBERT v2", "canine": "CANINE-S",
         "byt5": "ByT5-small"}


def cell(d, m, c, key, std=True, scale=1.0, fmt="{:.1f}"):
    e = SUMM.get(f"{d}|{m}|{c}")
    if not e or key not in e:
        return "[[pending]]"
    v = e[key]
    if isinstance(v, list):
        return (fmt.format(v[0] * scale) + (f" ± {v[1] * scale:.1f}" if std else ""))
    return fmt.format(v * scale)


h1("Results")
para("All numbers are test-set macro-F1 in percent, mean ± standard deviation over three seeds, produced by "
     "src/analyze.py.", indent=False)
h2("Clean Performance")
table("Clean Test Macro-F1 (Mean ± Std over 3 Seeds)",
      ["Model", "D1 hi–en", "D2 kn–en"],
      [[MNAME[m], cell("hien", m, "base", "clean"), cell("knen", m, "base", "clean")] for m in MKEYS])
para("On D1 the five encoders are statistically indistinguishable on clean text: every mean lies between "
     "69.2 and 69.9, inside one standard deviation of the others. The paired bootstrap finds no evidence "
     "that the best subword model beats ByT5 (P = 0.98 that it does not). Removing the tokenizer therefore "
     "costs nothing in clean accuracy on Romanized Hindi–English. D2 is harder for every model (five "
     "classes, 6k training comments, mixed scripts) and separates them: IndicBERT v2 is best at 51.5, the "
     "other subword models and CANINE follow at 49–50, and ByT5 trails at 45.3. Its per-class scores show "
     "that ByT5 almost never predicts the rare Mixed_feelings class (recall 5.5% on seed 1), which "
     "macro-F1 punishes heavily.")
h2("Robustness to Noise")
for _d, _dn in [("hien", "D1"), ("knen", "D2")]:
    table(f"Macro-F1 Drop ΔF1 (points) at p = 0.3 on {_dn}, by Noise Family",
          ["Model", "KEY", "ROM", "SCR", "SOC", "MIX"],
          [[MNAME[m]] + [cell(_d, m, "base", f"drop_{f}_0.3") for f in ["KEY", "ROM", "SCR", "SOC", "MIX"]]
           for m in MKEYS],
          note="ΔF1 = clean − noisy macro-F1; lower is more robust.")
if (RES / "fig_degradation_base.png").exists() and SUMM:
    doc.add_picture(str(RES / "fig_degradation_base.png"), width=Inches(3.3))
    fig_count += 1
    _cap = doc.add_paragraph()
    add_runs(_cap, f"Fig. {fig_count}. Macro-F1 against MIX noise rate p for all models (baseline fine-tuning). "
                   "Shaded bands show ±1 std over three seeds.", size=8)
else:
    figure_placeholder("Macro-F1 against noise rate p (MIX noise) for all five models on D1 and D2. "
                       "Shaded bands show ±1 std over three seeds.")
para("Noise hurts every model, but by small amounts: even at p = 0.3 no model loses more than about "
     "4 points on any family. Keyboard typos (KEY) are the most damaging family for the subword models on "
     "D1 (2.9–4.1 points), which matches their fragmentation numbers: one typo splits a known word into "
     "several rare pieces. ByT5 is the most robust model on D1 for every family, with an average drop of "
     "0.6 points over all families and rates against 1.1 for the most robust subword model, IndicBERT v2. "
     "This difference is significant (Wilcoxon, 45 paired conditions, p = 1.1 × 10⁻⁴). CANINE, which also "
     "has no tokenizer, is *not* more robust than the subword models on D1 and is the most affected model "
     "by script mixing (SCR, 3.2 points). Tokenizer-free input alone is therefore not enough; ByT5's "
     "advantage seems to come from pre-training directly on byte sequences of noisy multilingual web text.")
para("On D2 the byte/character models again degrade least (average drop at p = 0.3: ByT5 0.7, CANINE 1.0, "
     "subword models 1.5–2.6). The most robust character model, CANINE, drops significantly less than the "
     "most robust subword model, XLM-R (p = 0.036). IndicBERT v2, the best clean model on D2, is also the "
     "most fragile one there (4.2 points under MIX noise). On D2, however, ByT5's lower drop does not make "
     "up for its 5-point lower starting point, so its absolute noisy scores remain below the subword models.")
h2("Efficiency")
table("Efficiency on D1 (RTX 5060 Ti 16 GB, T4-compatible settings)",
      ["Model", "Mean len", "Latency (ms/1k)", "Peak mem (GB)", "Train (min)"],
      [[MNAME[m], cell("hien", m, "base", "mean_input_len", fmt="{:.0f}"),
        cell("hien", m, "base", "latency_ms_per_1k", fmt="{:.0f}"),
        cell("hien", m, "base", "peak_gpu_gb"),
        cell("hien", m, "base", "train_time_s", scale=1 / 60)] for m in MKEYS],
      note="Latency: batched inference on the clean D1 test set, per 1,000 sentences. ByT5 runs in fp32; "
           "all other models in fp16.")
para("Robustness is not free. Byte and character models see sequences about three times longer than "
     "subword models (115–117 units against 39). CANINE compresses its input internally and is only about "
     "1.4× slower than the subword models at inference. ByT5 is roughly 13× slower (about 4 s per 1,000 "
     "sentences) and takes over four times longer to fine-tune. Part of this gap comes from running ByT5 "
     "in fp32, which T5 models need for stable training.")
h2("Noise-Aware Fine-Tuning and Ablations")
table("Effect of NAFT (q = 0.5): Clean and MIX (p = 0.3) Macro-F1",
      ["Model", "Data", "Clean base", "Clean NAFT", "MIX base", "MIX NAFT"],
      [[MNAME[m], _dn, cell(_d, m, "base", "clean"), cell(_d, m, "naft0.5", "clean"),
        cell(_d, m, "base", "MIX_0.3"), cell(_d, m, "naft0.5", "MIX_0.3")]
       for _d, _dn in [("hien", "D1"), ("knen", "D2")] for m in MKEYS],
      note="MuRIL NAFT seed 2 on D1 stopped early after a poor first epoch (dev F1 0.54); the other two "
           "seeds reach 70.8 clean and 68.9 MIX.")
para("NAFT helps some models strongly and others not at all. On D1 it raises XLM-R by 2.0 clean and "
     "1.8 noisy points on average over all noisy conditions (Wilcoxon p < 10⁻¹⁰) and removes XLM-R's "
     "large seed-to-seed variance (std 2.4 → 0.3). ByT5 gains 1.3 clean and 1.2 noisy points "
     "(p < 10⁻¹¹), making NAFT-trained ByT5 the best model on noisy D1 (69.9 under MIX at p = 0.3). "
     "On D2 the significant gains go to the subword models: IndicBERT v2 gains 2.1 noisy points "
     "(p < 10⁻¹²), reaching 53.3 clean and 50.4 under MIX, the best D2 scores of any model, and XLM-R "
     "gains 1.4 (p < 10⁻⁷). CANINE does not benefit on either dataset, ByT5 does not benefit on D2, and "
     "MuRIL does not benefit significantly on either (on D1 its mean is pulled down by one seed that "
     "early-stopped). Where NAFT works, it mostly shifts the degradation curve upwards rather than "
     "flattening it, because clean accuracy rises by about as much as noisy accuracy. The exception is "
     "IndicBERT v2 on D2, whose MIX drop shrinks from 4.2 to 2.9 points.")
table("Ablation: NAFT Corruption Probability q on D1 (3 Seeds)",
      ["Model", "q", "Clean", "MIX (p = 0.3)"],
      [[MNAME[m], str(q), cell("hien", m, c, "clean"), cell("hien", m, c, "MIX_0.3")]
       for m in ["muril", "canine"] for q, c in [(0.25, "naft0.25"), (0.5, "naft0.5"), (0.75, "naft0.75")]])
# held-out-family and class-weighting numbers: seed-1 values from results/tables.md (src/analyze.py)
table("Ablation: Held-Out Noise Family on D1 (Seed 1), Macro-F1 on That Family at p = 0.3",
      ["Model", "Family", "Baseline", "NAFT (all)", "NAFT (held out)"],
      [["MuRIL-base", "KEY", "66.8", "67.6", "67.4"], ["MuRIL-base", "ROM", "68.7", "70.4", "69.2"],
       ["MuRIL-base", "SCR", "67.1", "70.2", "69.8"], ["MuRIL-base", "SOC", "66.7", "68.4", "68.8"],
       ["CANINE-S", "KEY", "65.6", "66.5", "67.1"], ["CANINE-S", "ROM", "68.9", "68.1", "68.6"],
       ["CANINE-S", "SCR", "64.1", "67.0", "67.7"], ["CANINE-S", "SOC", "67.8", "67.0", "67.5"]],
      note="NAFT (held out): trained with that family excluded from NAFT, tested on that family only.")
table("Ablation: Class-Weighted Loss on D2 (MuRIL, 3 Seeds)",
      ["Loss", "Macro-F1", "Accuracy", "Mean recall"],
      [["Weighted CE", "49.8 ± 0.7", "59.3 ± 1.7", "53.0 ± 0.6"],
       ["Unweighted CE", "38.0 ± 0.5", "59.6 ± 0.7", "43.3 ± 0.5"]])
para("The ablations support three design choices. (i) The corruption probability q matters little: "
     "for MuRIL q = 0.25 and q = 0.75 give 69.8 and 70.4 clean F1, both close to the baseline, while for "
     "CANINE lighter corruption is slightly better (q = 0.25: 67.4 under MIX against 66.4 at q = 0.5). "
     "(ii) NAFT does not simply memorise the noise generator: when a family is held out of training, "
     "performance on that family stays close to full NAFT and above the baseline in 6 of 8 cases (e.g. "
     "MuRIL on SCR: 67.1 baseline, 69.8 held out, 70.2 full). The improvement therefore transfers to "
     "unseen kinds of noise. (iii) Class weighting is necessary on D2: without it MuRIL keeps the same "
     "accuracy but macro-F1 falls from 49.8 to 38.0, because the model stops predicting the rare classes.")
h2("Explainability and Error Analysis")
_XB = _json.loads((RES / "explain_hien_base.json").read_text(encoding="utf-8")) if (RES / "explain_hien_base.json").exists() else {}
_XN = _json.loads((RES / "explain_hien_naft0.5.json").read_text(encoding="utf-8")) if (RES / "explain_hien_naft0.5.json").exists() else {}


def xcell(src, m, k, pct=True):
    v = src.get("summary", {}).get(m, {}).get(k)
    if v is None:
        return "[[pending]]"
    return f"{100 * v:.1f}" if pct else f"{v:.2f}"


table("Integrated Gradients on 200 D1 Sentences Changed by MIX Noise (p = 0.3, Seed 1)",
      ["Model", "Attr. share on corrupted words", "Ratio to word share", "Flip rate", "Share if flipped",
       "Share if kept", "Ratio after NAFT"],
      [[MNAME[m], xcell(_XB, m, "corrupted_attr_share"), xcell(_XB, m, "attr_ratio", pct=False),
        xcell(_XB, m, "flip_rate"), xcell(_XB, m, "share_when_flipped"), xcell(_XB, m, "share_when_kept"),
        xcell(_XN, m, "attr_ratio", pct=False)] for m in MKEYS],
      note="Shares and flip rates in %. Corrupted words are 19.0% of all words; a ratio above 1 means the "
           "model attends to corrupted words more than their share. Flip: the noisy prediction differs "
           "from the clean one.")
para("Corrupted words make up 19% of the words in these sentences but receive 22–26% of the "
     "attribution in every model, so all five encoders notice the noise rather than ignore it. Attention "
     "to corrupted words is clearly higher when the prediction flips than when it does not (for example "
     "IndicBERT v2: 31.0% against 23.8%; ByT5: 31.5% against 25.6%), which links the flips directly to "
     "the corrupted words. ByT5 has the highest ratio (1.38), yet flips on only 9.5% of the sentences, "
     "against 10.0–11.5% for the subword models. It reads the corrupted words but is less often misled "
     "by them. CANINE has the lowest ratio (1.16) and the fewest flips (8.5%) on this sample, but still "
     "loses more macro-F1 under noise. Its attributions are spread more evenly, consistent with its "
     "downsampled character representation. After NAFT, ByT5 and XLM-R put less weight on corrupted "
     "words (ratios 1.38 → 1.32 and 1.34 → 1.28), while the other models change little.")
para("Inspecting the flipped cases shows three recurring failure types. (i) *Script mixing of a "
     "sentiment-bearing or topic word.* When noise rewrote 'kaam' (work) and 'si' in Devanagari, ByT5 "
     "moved from neutral to negative, with the Devanagari 'काम' among its top-attributed words. (ii) "
     "*Elongation and misspelling of function words* ('hai' → 'haiiiii', 'khas' → 'खस') pushed XLM-R from "
     "negative to neutral on a political tweet. (iii) *Non-linguistic tokens:* leftover link fragments "
     "and @user mentions often take a large share of attribution in the subword models, a known artefact "
     "of tweets. Flips are not always errors: in both cases above the noisy prediction matches the gold "
     "label, a reminder that models near a decision boundary change their prediction under small "
     "perturbations in either direction.")

# --------------------------------------------------------------------------- VI. Discussion
h1("Discussion")
para("*Are byte-level models more robust?* Yes for ByT5: it degrades least for every noise family on D1 and "
     "least on average on D2, though the absolute differences are small: about half a point of macro-F1 at realistic noise rates. "
     "CANINE is not consistently more robust, so tokenizer-free input is not enough by itself; how "
     "the model was pre-trained matters at least as much.", indent=False)
para("*Does Indic-specific pre-training already provide the robustness?* Partly. MuRIL and IndicBERT v2 "
     "match ByT5 on clean D1 and lose only 1–2 points under most noise, so for Romanized Hindi–English "
     "they already cover most of the variation. They remain the most sensitive models to keyboard typos, "
     "and IndicBERT v2 is the most fragile model on Kannada–English.")
para("*Is the robustness worth the cost?* For most deployments, probably not with ByT5-small: it buys "
     "about 0.5 points of robustness for about 13× the inference latency, and on the harder D2 task it "
     "is 5 points worse on clean text. Applying NAFT to a subword model gives a comparable or larger "
     "improvement in absolute noisy accuracy (XLM-R + NAFT reaches 69.2 under MIX noise against 68.8 for "
     "baseline ByT5) at no inference cost, and on D2 NAFT-trained IndicBERT v2 and XLM-R (50.4 under MIX) "
     "beat every byte or character model by at least 1.8 points. Where every point of robustness matters and latency does not, "
     "NAFT-trained ByT5 is the most robust option we tested.")
para("*Hindi–English versus Kannada–English.* D2 is harder for every model and more sensitive to the "
     "differences between them. ByT5 suffers most there, which we attribute to three factors: Kannada "
     "script needs three bytes per character, so the same comment becomes a much longer byte sequence; "
     "3.1% of D2 test comments are truncated at 384 bytes; and the small, imbalanced training set gives "
     "the slower-converging byte model too few updates, especially for the rare Mixed_feelings class.")
para("*Limitations.* Our noise is synthetic and only approximates real user variation, although it is "
     "built from lexicons derived from real code-mixed data. Sentiment classification is a single "
     "sentence-level task; token-level tasks may favour byte models more. Only small and base-size models "
     "fit our 16 GB budget, and larger byte models may behave differently. Finally, early stopping with a "
     "patience of one epoch occasionally ends a run too soon, as with one MuRIL NAFT seed.")

# --------------------------------------------------------------------------- VII. SDG
h1("Relevance to Sustainable Development Goals")
para("The primary goal this work supports is *SDG 10, Reduced Inequalities*. Language technology works "
     "best for users who write in a standard script with standard spelling. Many Indian users, especially "
     "those for whom English is a second language, write in Romanized and code-mixed form and are served "
     "worse by tools built for clean text. Measuring, and reducing, the performance loss on such text is "
     "a step towards language technology that works equally well for them. The contribution is "
     "measurable: the gap between clean and noisy performance that this paper reports.")
para("A secondary goal is *SDG 16, Peace, Justice and Strong Institutions*. Sentiment and "
     "offensive-language classifiers are building blocks of content moderation, and moderation systems "
     "that fail on code-mixed or misspelled text can be evaded by trivial respellings. More robust "
     "encoders make such evasion harder. We do not claim that a classifier alone achieves either goal: "
     "real impact depends on deployment, governance and human oversight.")

# --------------------------------------------------------------------------- VIII. Conclusion
h1("Conclusion")
para("We set out a controlled study of whether tokenization-free encoders are more robust than "
     "Indic-specific subword encoders on noisy, code-mixed Indian text, and at what computational cost. "
     "On Romanized Hindi–English all five encoders perform equally well on clean text, and ByT5 is "
     "consistently, significantly, but only slightly more robust to keyboard, romanization, script and "
     "social-media noise than the best subword model; the character-level CANINE is not. On "
     "Kannada–English, byte and character models again degrade least, but ByT5 starts five points lower. "
     "Noise-aware fine-tuning improves clean and noisy accuracy by 1–2 points for the models it suits "
     "(XLM-R on both datasets, ByT5 on Hindi–English, IndicBERT v2 on Kannada–English), transfers to "
     "noise families unseen in training, and lets a subword model match or beat ByT5 under noise at a "
     "thirteenth of its inference cost. For practical systems on noisy code-mixed Indian text, a subword "
     "encoder trained with NAFT is therefore the better trade-off. Future work includes extending the study to "
     "token-level tasks such as named-entity recognition, evaluating on naturally occurring rather than "
     "synthetic noise, and testing efficient byte-level architectures such as byte patching "
     "{cite:pagnoni24} on Indic scripts. Code and the noise generator are available at "
     "https://github.com/Vishwa-hk/bytes-or-subwords.")

# --------------------------------------------------------------------------- references
h1("References")
for i, key in enumerate(cite_order, start=1):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.first_line_indent = Inches(-0.25)
    p.paragraph_format.space_after = Pt(1)
    add_runs(p, f"[{i}]\t" + REFS[key], size=8)

unused = sorted(set(REFS) - set(cite_order))
doc.core_properties.author = doc.core_properties.last_modified_by = "Vishwa H, Varun T, Vikhyaath M"
doc.core_properties.comments = ""
doc.save(OUT)
print(f"wrote {OUT}  | {len(cite_order)} references cited | unused: {unused or 'none'}")
