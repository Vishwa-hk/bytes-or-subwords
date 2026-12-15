"""Review 3 deck (proposed method vs baseline) as an editable .pptx with native charts.
Builds Review3_NAFT_vs_Baseline.pptx next to this script."""
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

OUT = Path(__file__).with_name("Review3_NAFT_vs_Baseline.pptx")
TEAL, TINT, ORANGE, INK, MUTED, WHITE = (RGBColor.from_string(c) for c in
                                         ("0F4C5C", "E8F1F2", "E36414", "1F2933", "5B6770", "FFFFFF"))
SOFT = RGBColor.from_string("9AC1C9")
HEAD, BODY = "Cambria", "Calibri"
MODELS = ["XLM-R", "MuRIL", "IndicBERT v2", "CANINE", "ByT5"]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, content, size=16, bold=False, colour=INK, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False):
    """content: str or list of str (one paragraph each) or list of (str, dict) runs per paragraph."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = content if isinstance(content, list) else [content]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(6)
        runs = para if isinstance(para, list) else [(para, {})]
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name, f.size = o.get("font", font), Pt(o.get("size", size))
            f.bold, f.italic = o.get("bold", bold), o.get("italic", italic)
            f.color.rgb = o.get("colour", colour)
    return tb


def bullets(slide, x, y, w, h, items, size=16, colour=INK):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        lead, rest = it if isinstance(it, tuple) else (None, it)
        r0 = p.add_run()
        r0.text = "•  "
        r0.font.size, r0.font.color.rgb, r0.font.name = Pt(size), ORANGE, BODY
        if lead:
            r = p.add_run()
            r.text = lead + " "
            r.font.bold, r.font.size, r.font.color.rgb, r.font.name = True, Pt(size), colour, BODY
        r = p.add_run()
        r.text = rest
        r.font.size, r.font.color.rgb, r.font.name = Pt(size), colour, BODY
    return tb


def card(slide, x, y, w, h, fill=TINT, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line:
        s.line.color.rgb = line
        s.line.width = Pt(1.25)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def pill(slide, x, y, w, h, label, fill=TEAL, colour=WHITE, size=14):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.5
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), True, colour, BODY
    return s


def slide_with_title(title, dark=False):
    s = prs.slides.add_slide(BLANK)
    if dark:
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = TEAL
    text(s, 0.6, 0.4, 12.1, 0.9, title, size=34, bold=True, colour=WHITE if dark else TEAL, font=HEAD)
    return s


def footer(s, n):
    text(s, 0.6, 7.0, 8, 0.3, "Bytes or Subwords?  ·  DEL AAT Review 3", size=10, colour=MUTED)
    text(s, 11.9, 7.0, 0.8, 0.3, str(n), size=10, colour=MUTED, align=PP_ALIGN.RIGHT)


def bar_chart(s, x, y, w, h, cats, series, colours, title=None, maxv=None, minv=None, fmt='0.0', legend=True,
              label_size=11):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.font.name, ch.font.size, ch.font.color.rgb = BODY, Pt(12), INK
    ch.has_title = bool(title)
    if title:
        ch.chart_title.text_frame.text = title
        tp = ch.chart_title.text_frame.paragraphs[0]
        tp.runs[0].font.size, tp.runs[0].font.bold, tp.runs[0].font.color.rgb = Pt(14), True, INK
        tp.runs[0].font.name = BODY
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor.from_string("DDE3E6")
    va.format.line.fill.background()
    va.tick_labels.font.size, va.tick_labels.font.color.rgb = Pt(11), MUTED
    if maxv is not None:
        va.maximum_scale = maxv
    if minv is not None:
        va.minimum_scale = minv
    ca = ch.category_axis
    ca.tick_labels.font.size, ca.tick_labels.font.color.rgb = Pt(12), INK
    ca.format.line.color.rgb = RGBColor.from_string("BCC6CC")
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.overlap = -10
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.color.rgb = Pt(label_size), INK
    for ser, col in zip(plot.series, colours):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = col
    return ch


# ------------------------------------------------------------------ 1 title
s = prs.slides.add_slide(BLANK)
s.background.fill.solid()
s.background.fill.fore_color.rgb = TEAL
text(s, 0.8, 1.7, 11.7, 1.2, "Bytes or Subwords?", size=54, bold=True, colour=WHITE, font=HEAD)
text(s, 0.8, 2.9, 11.7, 1.0, "Robustness of byte-level and subword encoders to noisy, code-mixed Indian text",
     size=24, colour=RGBColor.from_string("CFE3E7"))
pill(s, 0.8, 4.15, 4.6, 0.5, "Review 3 · Proposed method vs baseline", fill=ORANGE, size=15)
text(s, 0.8, 5.4, 11.7, 1.0, ["Vishwa H  ·  Varun T  ·  Vikhyaath M",
                              "Deep Learning AAT, Topic 13  ·  Dept. of AI & ML, BMS College of Engineering"],
     size=16, colour=WHITE)
s.notes_slide.notes_text_frame.text = (
    "Our project asks whether models that read raw bytes or characters are more robust than normal subword "
    "models on messy Hindi-English and Kannada-English social-media text, and whether a cheap training trick can "
    "make subword models just as robust. Today: baseline results and our proposed method compared with them.")

# ------------------------------------------------------------------ 2 problem
s = slide_with_title("One typo turns a familiar word into fragments")
text(s, 0.6, 1.45, 5.6, 2.6, [
    "Indian social-media text is code-mixed, Romanized and spelled freely: pyaar, pyar, pyaaar.",
    "Subword tokenizers learn a fixed vocabulary from clean text, so noisy spellings break into rare pieces.",
    "Byte and character models have no vocabulary, but read 3–5× longer inputs."], size=18)
card(s, 6.6, 1.45, 6.1, 4.9)
text(s, 6.9, 1.65, 5.5, 0.4, "Real output of XLM-R's tokenizer", size=14, bold=True, colour=MUTED)
rows = [("pyaar", ["▁pyaar"]), ("pyaaar", ["▁py", "a", "aar"]), ("movie", ["▁movie"]), ("moive", ["▁moi", "ve"])]
yy = 2.2
for word, pieces in rows:
    text(s, 6.9, yy + 0.05, 1.3, 0.45, word, size=18, bold=True, font=BODY)
    xx = 8.3
    for pc in pieces:
        wpc = 0.32 + 0.16 * len(pc)
        pill(s, xx, yy, wpc, 0.5, pc, fill=TEAL if len(pieces) == 1 else ORANGE, size=15)
        xx += wpc + 0.12
    yy += 0.8
text(s, 6.9, 5.4, 5.5, 0.8, "ByT5 sees 5 → 6 bytes for pyaar → pyaaar: one unit changes, the rest stay familiar.",
     size=14, italic=True, colour=INK)
text(s, 0.6, 4.4, 5.6, 1.9, [[("Question: ", {"bold": True, "colour": TEAL}),
                               ("are byte/character models really more robust here, at what cost, and can "
                                "training make cheap subword models as robust?", {})]], size=18)
footer(s, 2)
s.notes_slide.notes_text_frame.text = (
    "These are real tokenizations from our code. The clean word pyaar is one known piece; add one letter and XLM-R "
    "sees three meaningless fragments. Byte models only see one extra byte. That is the robustness argument, and "
    "the cost is much longer inputs.")

# ------------------------------------------------------------------ 3 setup
s = slide_with_title("Setup: two datasets, five encoders, one recipe")
for i, (name, sub, counts, extra) in enumerate([
        ("D1 · SentiMix", "Hindi–English tweets, 3 classes", "14,000 / 3,000 / 3,000", "Roughly balanced"),
        ("D2 · DravidianCodeMix", "Kannada–English YouTube comments, 5 classes", "6,136 / 767 / 768",
         "Imbalanced 5.1×, 29% Kannada script")]):
    x = 0.6 + i * 3.15
    card(s, x, 1.5, 2.95, 2.6)
    text(s, x + 0.25, 1.7, 2.5, 0.5, name, size=18, bold=True, colour=TEAL)
    text(s, x + 0.25, 2.2, 2.5, 0.8, sub, size=14)
    text(s, x + 0.25, 2.95, 2.5, 0.4, counts, size=16, bold=True)
    text(s, x + 0.25, 3.35, 2.5, 0.6, "train / valid / test  ·  " + extra, size=12, colour=MUTED)
bullets(s, 0.6, 4.5, 6.0, 2.3, [
    ("Same head:", "mean pooling → dropout → linear"),
    ("Same recipe:", "LR from a grid search, early stopping, 3 seeds"),
    ("Metric:", "macro-F1 (D2 is imbalanced) + class-weighted loss on D2")], size=16)
tbl = s.shapes.add_table(6, 3, Inches(7.0), Inches(1.5), Inches(5.7), Inches(3.6)).table
for j, h in enumerate(["Encoder", "Reads", "Params"]):
    tbl.cell(0, j).text = h
for i, row in enumerate([["XLM-R-base", "SentencePiece subwords", "278M"],
                         ["MuRIL-base", "WordPiece (Indic)", "238M"],
                         ["IndicBERT v2", "WordPiece (Indic)", "278M"],
                         ["CANINE-S", "Unicode characters", "132M"],
                         ["ByT5-small enc.", "UTF-8 bytes", "218M"]], 1):
    for j, v in enumerate(row):
        tbl.cell(i, j).text = v
for i in range(6):
    for j in range(3):
        c = tbl.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = TEAL if i == 0 else (TINT if i % 2 == 0 else WHITE)
        for p in c.text_frame.paragraphs:
            for r in p.runs:
                r.font.size, r.font.name = Pt(15), BODY
                r.font.bold = i == 0
                r.font.color.rgb = WHITE if i == 0 else INK
tbl.columns[0].width, tbl.columns[1].width, tbl.columns[2].width = Inches(1.9), Inches(2.7), Inches(1.1)
text(s, 7.0, 5.35, 5.7, 0.9, "Three subword encoders (two built for Indian languages) vs two tokenizer-free ones.",
     size=14, italic=True, colour=MUTED)
footer(s, 3)
s.notes_slide.notes_text_frame.text = (
    "Two public datasets with official splits. Five encoders with the same head and training recipe, so only the "
    "input representation differs. Including MuRIL and IndicBERT v2, which were trained on Indian languages, rules "
    "out the excuse that subword models simply never saw Indian text.")

# ------------------------------------------------------------------ 4 noise
s = slide_with_title("Controlled noise: five families, three rates")
fams = [("KEY", "Keyboard typos", "ywar ye movie bahut acch thi"),
        ("ROM", "Romanization respellings", "yaar yai movie bahut acchee thi"),
        ("SCR", "Script mixing", "yaar ये movie बहुत acchi थि"),
        ("SOC", "Social-media style", "yaaaar ye movie bahut acchi thi"),
        ("MIX", "Random mix of the four", "yaaar ye movie bahut aacchi थि")]
for i, (code, name, ex) in enumerate(fams):
    y = 1.5 + i * 0.92
    pill(s, 0.6, y, 1.1, 0.55, code, fill=TEAL if code != "MIX" else ORANGE, size=16)
    text(s, 1.95, y + 0.08, 3.0, 0.45, name, size=17, bold=True)
    text(s, 5.0, y + 0.08, 4.6, 0.45, ex, size=17, font=BODY)
card(s, 9.9, 1.5, 2.8, 4.45)
text(s, 10.15, 1.7, 2.4, 4.1, [[("p = 0.1, 0.2, 0.3", {"bold": True, "colour": TEAL, "size": 18})],
                               "of words corrupted",
                               [("Seeded", {"bold": True, "colour": TEAL, "size": 18})],
                               "every model sees identical noisy test sentences",
                               [("15", {"bold": True, "colour": TEAL, "size": 18})],
                               "noisy versions of each test set"], size=15)
text(s, 0.6, 6.3, 9.0, 0.5, "Real generator outputs at p = 0.3 on \"yaar ye movie bahut acchi thi , must watch\"",
     size=13, italic=True, colour=MUTED)
footer(s, 4)
s.notes_slide.notes_text_frame.text = (
    "Our own generator mimics how Indian users actually write. It only respells or transliterates Hindi/Kannada "
    "words, using word lists built from the training data. Because it is seeded, all models face exactly the same "
    "corrupted sentences, which allows paired statistical tests.")

# ------------------------------------------------------------------ 5 baseline clean
s = slide_with_title("Baseline: all five tie on clean Hindi–English")
bar_chart(s, 0.5, 1.35, 8.3, 5.4, MODELS,
          [("D1 Hindi–English", (69.4, 69.9, 69.2, 69.2, 69.6)), ("D2 Kannada–English", (50.4, 49.8, 51.5, 49.0, 45.3))],
          [TEAL, ORANGE], maxv=80, minv=0)
card(s, 9.2, 1.5, 3.5, 4.9)
text(s, 9.45, 1.7, 3.0, 4.6, [[("69.2–69.9", {"bold": True, "size": 32, "colour": TEAL, "font": HEAD})],
                              "clean macro-F1 on D1: a statistical tie",
                              [("45.3", {"bold": True, "size": 32, "colour": ORANGE, "font": HEAD})],
                              "ByT5 on D2: it almost never predicts Mixed_feelings (recall 5.5%)"], size=15)
footer(s, 5)
s.notes_slide.notes_text_frame.text = (
    "Mean of 3 seeds. On Hindi-English every gap is within one standard deviation; the bootstrap finds no evidence "
    "the best subword model beats ByT5. Kannada-English is harder for everyone; IndicBERT v2 is best and ByT5 is "
    "about 5 points behind, mainly because it ignores the rare mixed-feelings class.")

# ------------------------------------------------------------------ 6 baseline robustness
s = slide_with_title("Baseline: ByT5 loses least under noise")
bar_chart(s, 0.5, 1.35, 8.3, 5.4, MODELS,
          [("D1 Hindi–English", (2.06, 1.94, 1.86, 2.28, 1.05)), ("D2 Kannada–English", (1.51, 1.47, 2.64, 0.98, 0.71))],
          [TEAL, ORANGE], title="Average macro-F1 drop at p = 0.3 (points, lower is better)", minv=0, maxv=3.2)
card(s, 9.2, 1.5, 3.5, 4.9)
text(s, 9.45, 1.7, 3.0, 4.6, [[("0.6 vs 1.1", {"bold": True, "size": 32, "colour": TEAL, "font": HEAD})],
                              "average drop: ByT5 vs best subword model (D1, all rates)",
                              [("p = 1 × 10⁻⁴", {"bold": True, "size": 22, "colour": TEAL})],
                              "Wilcoxon, 45 paired conditions",
                              [("CANINE is not more robust", {"bold": True, "colour": ORANGE})],
                              "tokenizer-free input alone is not enough"], size=15)
footer(s, 6)
s.notes_slide.notes_text_frame.text = (
    "Drops are small for every model, under about 4 points even at 30% noise. ByT5 degrades least on both datasets, "
    "and on Hindi-English the difference to the most robust subword model is highly significant. CANINE also has no "
    "tokenizer but is not more robust, so pre-training matters, not just the input unit.")

# ------------------------------------------------------------------ 7 NAFT method
s = slide_with_title("Proposed method: Noise-Aware Fine-Tuning (NAFT)")
steps = [("1", "Take a sentence", "from the training set; its label stays the same"),
         ("2", "Corrupt or not", "corrupt it with probability q = 0.5"),
         ("3", "Random family + rate", "KEY / ROM / SCR / SOC, p ~ U(0, 0.3)"),
         ("4", "Redraw every epoch", "a new noisy variant each pass")]
for i, (n, head, sub) in enumerate(steps):
    x = 0.6 + i * 3.1
    card(s, x, 1.6, 2.8, 2.5)
    pill(s, x + 0.25, 1.85, 0.6, 0.6, n, fill=ORANGE, size=18)
    text(s, x + 0.25, 2.65, 2.35, 0.6, head, size=18, bold=True, colour=TEAL)
    text(s, x + 0.25, 3.25, 2.35, 0.8, sub, size=14)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.83), Inches(2.7), Inches(0.24), Inches(0.3))
        a.fill.solid()
        a.fill.fore_color.rgb = SOFT
        a.line.fill.background()
bullets(s, 0.6, 4.6, 7.6, 2.2, [
    ("Zero inference cost:", "same model, same speed; no spell-checker or transliterator"),
    ("Hypothesis:", "byte models win only because subword models never saw noisy segmentations"),
    ("Applied identically", "to all five encoders, on both datasets, 3 seeds each")], size=16)
card(s, 8.7, 4.6, 4.0, 1.45, fill=RGBColor.from_string("FCEBDD"))
text(s, 8.95, 4.75, 3.5, 1.7, [[("What's new", {"bold": True, "colour": ORANGE})],
                               "Noise designed for Indian code-mixing, tested on noise types held out of training"],
     size=15)
footer(s, 7)
s.notes_slide.notes_text_frame.text = (
    "NAFT changes only the training data: half the sentences are corrupted on the fly with a random noise family and "
    "strength, redrawn every epoch. It is a targeted form of data augmentation. Because nothing changes at "
    "inference, it costs nothing in deployment. We test whether it lets cheap subword models match byte models.")

# ------------------------------------------------------------------ 8 NAFT vs baseline chart
s = slide_with_title("NAFT vs baseline: macro-F1 under MIX noise (p = 0.3)")
bar_chart(s, 0.4, 1.35, 6.3, 5.0, MODELS, [("Baseline", (67.6, 68.4, 67.7, 67.0, 68.8)),
                                           ("NAFT", (69.2, 65.7, 67.9, 66.4, 69.9))],
          [SOFT, TEAL], title="D1 Hindi–English", minv=60, maxv=72, label_size=10)
bar_chart(s, 6.7, 1.35, 6.3, 5.0, MODELS, [("Baseline", (48.9, 48.2, 47.3, 48.6, 44.3)),
                                           ("NAFT", (50.4, 47.3, 50.4, 47.4, 44.8))],
          [RGBColor.from_string("F6C3A2"), ORANGE], title="D2 Kannada–English", minv=40, maxv=53, label_size=10)
text(s, 0.6, 6.55, 12.1, 0.4, "Axes do not start at zero. MuRIL D1 NAFT includes one seed that early-stopped after "
     "a poor first epoch (the other two seeds gain slightly).", size=11, italic=True, colour=MUTED)
footer(s, 8)
s.notes_slide.notes_text_frame.text = (
    "NAFT-trained ByT5 is the best noisy model on Hindi-English at 69.9, and NAFT-trained IndicBERT v2 and XLM-R are "
    "the best on Kannada-English at 50.4, beating every byte or character model. XLM-R with NAFT beats baseline ByT5 "
    "on D1 (69.2 vs 68.8) at a thirteenth of the inference cost. Mention the MuRIL seed honestly.")

# ------------------------------------------------------------------ 9 who benefits
s = slide_with_title("Who benefits from NAFT")
rows = [("XLM-R", "+1.8", "8 × 10⁻¹¹", "+1.4", "6 × 10⁻⁸"), ("MuRIL", "−2.6†", "0.72", "−1.3", "1.00"),
        ("IndicBERT v2", "+0.2", "0.21", "+2.1", "7 × 10⁻¹³"), ("CANINE", "−0.3", "0.99", "−0.4", "0.96"),
        ("ByT5", "+1.2", "2 × 10⁻¹²", "−0.3", "0.68")]
tbl = s.shapes.add_table(6, 5, Inches(0.6), Inches(1.5), Inches(7.6), Inches(4.0)).table
for j, h in enumerate(["Encoder", "D1 gain", "D1 p", "D2 gain", "D2 p"]):
    tbl.cell(0, j).text = h
for i, row in enumerate(rows, 1):
    for j, v in enumerate(row):
        tbl.cell(i, j).text = v
for i in range(6):
    for j in range(5):
        c = tbl.cell(i, j)
        sig = i > 0 and j in (1, 3) and rows[i - 1][j + 1].count("10") == 1
        c.fill.solid()
        c.fill.fore_color.rgb = TEAL if i == 0 else (RGBColor.from_string("D7EBE5") if sig else WHITE)
        for p in c.text_frame.paragraphs:
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            for r in p.runs:
                r.font.size, r.font.name = Pt(17), BODY
                r.font.bold = i == 0 or sig
                r.font.color.rgb = WHITE if i == 0 else INK
text(s, 0.6, 5.7, 7.6, 0.9, "Gain = mean change in noisy macro-F1 over 45 noisy conditions (points); one-sided "
     "Wilcoxon. Green = significant. † one early-stopped seed.", size=12, italic=True, colour=MUTED)
bullets(s, 8.7, 1.6, 4.0, 4.8, [
    ("Significant gains:", "XLM-R (both), ByT5 (D1), IndicBERT v2 (D2)"),
    ("Clean accuracy rises too,", "so the curve lifts rather than flattens"),
    ("No gain:", "CANINE, MuRIL"),
    ("Stabilises training:", "XLM-R std 2.4 → 0.3")], size=16)
footer(s, 9)
s.notes_slide.notes_text_frame.text = (
    "NAFT helps the models it suits, with very small p-values, but not every model. It raises clean and noisy "
    "accuracy by similar amounts, so the drop itself barely changes; the exception is IndicBERT v2 on D2, whose MIX "
    "drop shrinks from 4.2 to 2.9.")

# ------------------------------------------------------------------ 10 ablations
s = slide_with_title("Ablations confirm the design choices")
stats = [("6 of 8", "held-out cases still beat baseline", "NAFT trained without a noise family still helps on that "
          "family (e.g. MuRIL script mixing 67.1 → 69.8), so it generalises rather than memorises"),
         ("≈ same", "results for q = 0.25 / 0.5 / 0.75", "How often we corrupt barely matters; CANINE slightly "
          "prefers lighter corruption (q = 0.25)"),
         ("49.8 vs 38.0", "macro-F1 with vs without class weights", "Same 59% accuracy either way: without weighting "
          "the model ignores rare classes on D2")]
for i, (big, label, sub) in enumerate(stats):
    x = 0.6 + i * 4.1
    card(s, x, 1.6, 3.8, 3.9)
    text(s, x + 0.3, 1.85, 3.3, 0.9, big, size=36, bold=True, colour=ORANGE if i == 0 else TEAL, font=HEAD)
    text(s, x + 0.3, 2.85, 3.3, 0.8, label, size=16, bold=True)
    text(s, x + 0.3, 3.75, 3.3, 2.3, sub, size=15)
footer(s, 10)
s.notes_slide.notes_text_frame.text = (
    "Three ablations. Held-out family: the strongest evidence that NAFT is not just memorising our generator. "
    "q sweep: the method is not sensitive to its main hyper-parameter. Class weighting: essential on the imbalanced "
    "Kannada data, and a clear example of why accuracy misleads.")

# ------------------------------------------------------------------ 11 cost
s = slide_with_title("The price of robustness")
ch = bar_chart(s, 0.5, 1.35, 8.0, 5.4, MODELS, [("Latency", (310, 337, 309, 451, 4041))], [TEAL],
               title="Inference latency on D1 (ms per 1,000 sentences)", fmt='#,##0', legend=False, minv=0)
pt = ch.plots[0].series[0].points[4]
pt.format.fill.solid()
pt.format.fill.fore_color.rgb = ORANGE
card(s, 9.0, 1.5, 3.7, 4.9)
text(s, 9.25, 1.7, 3.2, 4.6, [[("~13×", {"bold": True, "size": 40, "colour": ORANGE, "font": HEAD})],
                              "slower inference for ByT5 (fp32, long inputs)",
                              [("~3×", {"bold": True, "size": 32, "colour": TEAL, "font": HEAD})],
                              "longer inputs for byte/character models (117 vs 39 units)",
                              [("1.4×", {"bold": True, "size": 28, "colour": TEAL, "font": HEAD})],
                              "CANINE, thanks to 4× downsampling"], size=15)
footer(s, 11)
s.notes_slide.notes_text_frame.text = (
    "ByT5 buys about half a point of robustness for roughly 13 times the inference latency and about 4 times the "
    "training time. CANINE is only 1.4x slower because it downsamples characters internally. NAFT adds no "
    "inference cost at all.")

# ------------------------------------------------------------------ 12 explainability
s = slide_with_title("Why predictions flip: Integrated Gradients")
card(s, 0.6, 1.6, 4.0, 4.6)
text(s, 0.9, 1.85, 3.5, 4.2, [[("19%", {"bold": True, "size": 40, "colour": MUTED, "font": HEAD})],
                              "of words are corrupted…",
                              [("22–26%", {"bold": True, "size": 40, "colour": TEAL, "font": HEAD})],
                              "…of the attribution falls on them, in every model"], size=16)
bar_chart(s, 4.9, 1.35, 7.9, 4.95, MODELS, [("Prediction kept", (25.1, 22.4, 23.8, 21.9, 25.6)),
                                           ("Prediction flipped", (27.4, 26.1, 31.0, 23.2, 31.5))],
          [SOFT, ORANGE], title="Attribution share on corrupted words (%)", minv=0, maxv=36)
text(s, 0.6, 6.45, 12.1, 0.4, "200 D1 sentences changed by MIX noise, seed-1 models. ByT5 attends to noisy words "
     "most, yet flips least among the strong models (9.5%).", size=12, italic=True, colour=MUTED)
footer(s, 12)
s.notes_slide.notes_text_frame.text = (
    "All models notice the noise: corrupted words get more attribution than their share. When the prediction "
    "flips, attribution on corrupted words is clearly higher, which links the flips to the noise. ByT5 reads the "
    "noisy words most but is least often misled by them.")

# ------------------------------------------------------------------ 13 conclusion
s = slide_with_title("Takeaways and next steps", dark=True)
items = [("Byte-level ByT5 is the most robust,", "but only by ~0.5 points and at ~13× the inference cost"),
         ("Tokenizer-free alone is not enough:", "CANINE is not more robust"),
         ("NAFT improves clean and noisy accuracy by 1–2 points", "for XLM-R, ByT5 (D1) and IndicBERT v2 (D2), "
          "and generalises to unseen noise"),
         ("Practical choice:", "a subword encoder trained with NAFT")]
tb = s.shapes.add_textbox(Inches(0.6), Inches(1.6), Inches(7.6), Inches(4.8))
tf = tb.text_frame
tf.word_wrap = True
for i, (lead, rest) in enumerate(items):
    p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
    p.space_after = Pt(14)
    for t, b, c in (("•  ", False, ORANGE), (lead + " ", True, WHITE), (rest, False, RGBColor.from_string("CFE3E7"))):
        r = p.add_run()
        r.text = t
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(19), b, c, BODY
card(s, 8.7, 1.6, 4.0, 3.7, fill=RGBColor.from_string("16606F"))
text(s, 9.0, 1.85, 3.5, 4.2, [[("Next", {"bold": True, "size": 20, "colour": WHITE})],
                              "17 Dec: Draft 2 + frozen code (GitHub link)",
                              "28 Dec: final paper, slides, code link",
                              "29 Dec: presentation and viva",
                              [("Future work", {"bold": True, "size": 20, "colour": WHITE})],
                              "Token-level tasks (NER), real noisy test data, efficient byte models"],
     size=15, colour=RGBColor.from_string("CFE3E7"))
footer(s, 13)
s.notes_slide.notes_text_frame.text = (
    "Close on the practical message: byte models are robust but expensive, and our noise-aware fine-tuning gives "
    "cheap subword models comparable or better noisy accuracy with no deployment cost.")

prs.core_properties.author = prs.core_properties.last_modified_by = "Vishwa H, Varun T, Vikhyaath M"
prs.core_properties.title = "Bytes or Subwords? Review 3"
prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
