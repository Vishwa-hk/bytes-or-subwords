"""Plain report look for the project documents (write-up, proposal, context): one column, black text,
Times New Roman, simple numbered headings (1., 1.1), plain grid tables with 'Table 1.' captions, numbered
references. The paper itself keeps its IEEE layout (build_paper.py).

Inline markup in text:  {cite:a,b} numbered citation (keys from build_paper.REFS) · *italic* · **bold**
"""
import ast
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt


def _load_refs():
    """Read the verified REFS dict from build_paper.py without running that script."""
    src = (Path(__file__).with_name("build_paper.py")).read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "REFS":
            return ast.literal_eval(node.value)
    return {}


REFS = _load_refs()
LEFT = WD_ALIGN_PARAGRAPH.LEFT
TOKEN = re.compile(r"(\{cite:[^}]+\}|\*\*[^*]+\*\*|\*[^*]+\*)")


def author_year(key):
    """'Winata et al., 2023'-style short form of a REFS entry, for documents without a reference list."""
    ref = REFS[key]
    auth = ref.split('"')[0].replace("*et al.*", "et al.")
    first = auth.split(",")[0].replace(" et al.", "").strip()
    year = re.findall(r"(?:19|20)\d\d", ref)[-1]
    if " and " in first:  # exactly two authors: "I. Loshchilov and F. Hutter"
        a, b = (n.split()[-1] for n in first.split(" and "))
        return f"{a} and {b}, {year}"
    many = "et al." in auth or auth.count(",") > 1
    return f"{first.split()[-1]}{' et al.' if many else ''}, {year}"


class PlainDoc:
    def __init__(self, size=11.5, numbered_refs=True):
        """numbered_refs=False: citations print as (Author et al., year) and no reference list is added."""
        self.numbered_refs = numbered_refs
        self.doc = Document()
        self.size = size
        self.cites, self.n_h1, self.n_h2, self.n_tab, self.h1_numbered = [], 0, 0, 0, True
        sec = self.doc.sections[0]
        sec.page_width, sec.page_height = Mm(210), Mm(297)  # A4
        sec.top_margin = sec.bottom_margin = Inches(1.0)
        sec.left_margin = sec.right_margin = Inches(1.0)
        st = self.doc.styles["Normal"]
        st.font.name = "Times New Roman"
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        st.font.size = Pt(size)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.line_spacing = 1.15

    # ------------------------------------------------------------------ inline text
    def _cite(self, keys):
        if not self.numbered_refs:
            return "(" + "; ".join(author_year(k.strip()) for k in keys) + ")"
        nums = []
        for k in (k.strip() for k in keys):
            if k not in REFS:
                raise KeyError(f"unknown citation key {k}")
            if k not in self.cites:
                self.cites.append(k)
            nums.append(self.cites.index(k) + 1)
        return ", ".join(f"[{n}]" for n in sorted(nums))

    def runs(self, p, text, size=None, bold=False, italic=False):
        for part in TOKEN.split(text):
            if not part:
                continue
            t, b, it = part, bold, italic
            if part.startswith("{cite:"):
                t = self._cite(part[6:-1].split(","))
            elif part.startswith("**") and part.endswith("**") and len(part) > 4:
                t, b = part[2:-2], True
            elif part.startswith("*") and part.endswith("*") and len(part) > 2:
                t, it = part[1:-1], not italic
            r = p.add_run(t)
            r.bold, r.italic = b, it
            r.font.size = Pt(size or self.size)
        return p

    def _p(self, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=6, keep=False):
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.alignment, pf.space_before, pf.space_after, pf.keep_with_next = align, Pt(before), Pt(after), keep
        return p

    # ------------------------------------------------------------------ front matter
    def title(self, text, subtitle=None):
        p = self._p(WD_ALIGN_PARAGRAPH.CENTER, after=4)
        self.runs(p, text, size=17, bold=True)
        if subtitle:
            s = self._p(WD_ALIGN_PARAGRAPH.CENTER, after=10)
            self.runs(s, subtitle, size=12)

    def authors(self, names, lines=("Department of Artificial Intelligence and Machine Learning",
                                    "BMS College of Engineering, Bengaluru")):
        p = self._p(WD_ALIGN_PARAGRAPH.CENTER, after=0)
        self.runs(p, "Team: " + ", ".join(names), size=self.size, bold=True)
        for i, line in enumerate(lines):
            q = self._p(WD_ALIGN_PARAGRAPH.CENTER, after=14 if i == len(lines) - 1 else 0)
            self.runs(q, line)

    def columns(self, n=2):
        """Kept for interface compatibility: plain documents are single-column."""

    def lead_para(self, label, text, size=None):
        """'Summary' becomes a short unnumbered section; anything else (e.g. keywords) a labelled line."""
        if label.lower() in ("summary", "abstract"):
            self.h1(label, numbered=False)
            self.para(text)
        else:
            self.para(text, lead="Keywords" if label == "Index Terms" else label)

    # ------------------------------------------------------------------ body
    def h1(self, title, numbered=True):
        self.n_h2, self.h1_numbered = 0, numbered
        if numbered:
            self.n_h1 += 1
        p = self._p(LEFT, before=12, after=4, keep=True)
        self.runs(p, (f"{self.n_h1}. " if numbered else "") + title, size=self.size + 2, bold=True)

    def h2(self, title):
        self.n_h2 += 1
        p = self._p(LEFT, before=6, after=3, keep=True)
        label = f"{self.n_h1}.{self.n_h2} " if self.h1_numbered else ""
        self.runs(p, label + title, size=self.size + 0.5, bold=True)

    def para(self, text, indent=False, lead=None, after=6, size=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        """lead: bold run-in label followed by a colon."""
        p = self._p(align, after=after)
        if indent:
            p.paragraph_format.first_line_indent = Inches(0.3)
        if lead:
            self.runs(p, f"**{lead}:** ", size=size)
        self.runs(p, text, size=size)
        return p

    def item(self, text, mark="•", lead=None):
        p = self._p(after=3)
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        self.runs(p, f"{mark}\t")
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.35))
        if lead:
            self.runs(p, f"**{lead}:** ")
        self.runs(p, text)
        return p

    def items(self, entries, numbered=False):
        for i, e in enumerate(entries, start=1):
            lead, text = e if isinstance(e, tuple) else (None, e)
            self.item(text, mark=f"{i}." if numbered else "•", lead=lead)
        self.doc.paragraphs[-1].paragraph_format.space_after = Pt(6)

    def table(self, title, header, rows, note=None, widths=None, size=10):
        if title:
            self.n_tab += 1
            cap = self._p(WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3, keep=True)
            self.runs(cap, f"**Table {self.n_tab}.** {title}", size=size)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for ci, h in enumerate(header):
            c = t.rows[0].cells[ci]
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
            self.runs(c.paragraphs[0], h, size=size, bold=True)
        for ri, row in enumerate(rows, start=1):
            for ci, val in enumerate(row):
                c = t.rows[ri].cells[ci]
                c.paragraphs[0].paragraph_format.space_after = Pt(0)
                c.paragraphs[0].paragraph_format.alignment = LEFT
                self.runs(c.paragraphs[0], str(val), size=size)
        if widths:
            t.autofit = False
            scale = 6.27 / sum(widths)  # widths are relative; the table fills the A4 text width
            for row in t.rows:
                for c, w in zip(row.cells, widths):
                    c.width = Inches(w * scale)
        if note:
            self.para(note, after=8, size=size - 0.5)
        else:
            self._p(after=4)

    def references(self, extra=None):
        if not self.numbered_refs:
            return
        for k in extra or []:
            if k not in self.cites:
                self.cites.append(k)
        self.h1("References", numbered=False)
        for i, k in enumerate(self.cites, start=1):
            p = self._p(after=3)
            p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.4), Inches(-0.4)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(0.4))
            self.runs(p, f"[{i}]\t" + REFS[k], size=self.size - 1.5)

    def page_break(self):
        self.doc.add_page_break()

    def save(self, path):
        cp = self.doc.core_properties
        cp.author = cp.last_modified_by = "Vishwa H, Varun T, Vikhyaath M"
        cp.comments = ""
        self.doc.save(path)
        print("wrote", path)
