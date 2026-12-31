"""Build an editable Word version of deliverables/paper_v2/main.tex.

Text, headings, lists and tables become native Word content; display equations, the algorithm
box and the TikZ diagrams are compiled from the same LaTeX source (standalone, Tectonic) and
inserted as 300-dpi images; data figures use the PNG versions in docs/figures/revision. The
reference list comes from the BibTeX output (main.bbl), so it matches the PDF.

Run with a Python that has python-docx and pypdfium2:
    python scripts/build_paper_docx.py --tectonic <path to tectonic.exe>
Output: deliverables/paper_v2/Mem-RCA_paper_v2.docx
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import pypdfium2
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "deliverables" / "paper_v2"
FIGS = ROOT / "docs" / "figures" / "revision"
BUILD = PAPER / "docx_build"

GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "lambda": "λ", "lambda_r": "λ_r", "mu": "μ",
         "sigma": "σ", "tau": "τ", "phi": "φ", "omega": "ω", "pi": "π", "Sigma": "Σ", "ell": "ℓ", "theta": "θ"}
SYMBOLS = {r"\le": "≤", r"\leq": "≤", r"\ge": "≥", r"\geq": "≥", r"\ne": "≠", r"\to": "→", r"\in": "∈",
           r"\cup": "∪", r"\setminus": "∖", r"\times": "×", r"\cdot": "·", r"\pm": "±", r"\approx": "≈",
           r"\top": "ᵀ", r"\star": "*", r"\ast": "*", r"\|": "‖", r"\infty": "∞", r"\sum": "Σ", r"\prod": "Π",
           r"\emptyset": "∅", r"\ldots": "…", r"\dots": "…", r"\gets": "←", r"\rightarrow": "→",
           r"\triangleright": "▷", r"\sim": "∼", r"\mid": "|", r"\Vert": "‖", r"\colon": ":"}
SUPERS = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")


def balanced(s: str, i: int) -> int:
    """Index after the {...} group starting at s[i] == '{'."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(s)


def strip_cmd(s: str, cmd: str, keep: bool = True) -> str:
    """Replace \\cmd{x} by x (keep) or by nothing."""
    out, i = [], 0
    pat = "\\" + cmd + "{"
    while True:
        j = s.find(pat, i)
        if j < 0:
            out.append(s[i:])
            return "".join(out)
        out.append(s[i:j])
        k = balanced(s, j + len(pat) - 1)
        if keep:
            out.append(s[j + len(pat):k - 1])
        i = k


def math_to_text(m: str) -> str:
    # \\x01..\\x02 = subscript, \\x03..\\x02 = superscript, \\x04 / \\x05 = literal braces
    m = m.replace(r"\{", "\x04").replace(r"\}", "\x05")
    m = m.replace(r"\,", " ").replace(r"\!", "").replace(r"\;", " ").replace(r"\qquad", " ").replace(r"\quad", " ")
    m = re.sub(r"\\hat\s*\{?(\w)\}?",lambda g: g.group(1) + "\u0302", m)
    for k in sorted(SYMBOLS, key=len, reverse=True):
        m = re.sub(re.escape(k) + r"(?![A-Za-z])", SYMBOLS[k], m)
    for k, v in GREEK.items():
        m = re.sub(r"\\" + k + r"(?![A-Za-z])", v, m)
    for c in ("mathbf", "mathrm", "boldsymbol", "operatorname", "text", "mathcal", "emph", "textsc", "mathbb"):
        m = strip_cmd(m, c)
    m = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", m)
    m = re.sub(r"\\frac(\d)(\d)", r"\1/\2", m)
    m = re.sub(r"\\tfrac(\d)(\w)", r"\1/\2", m)
    m = m.replace(r"\novel", "NOVEL").replace(r"\big", "").replace(r"\Big", "")
    for k in sorted(SYMBOLS, key=len, reverse=True):
        m = re.sub(re.escape(k) + r"(?![A-Za-z])", SYMBOLS[k], m)
    for k, v in GREEK.items():
        m = re.sub(r"\\" + k + r"(?![A-Za-z])", v, m)
    m = re.sub(r"\^\{([0-9+-]+)\}", lambda g: g.group(1).translate(SUPERS), m)
    m = re.sub(r"\^([0-9])", lambda g: g.group(1).translate(SUPERS), m)
    m = re.sub(r"\^\{([^{}]*)\}|\^(\S)", lambda g: "\x03" + (g.group(1) or g.group(2)) + "\x02", m)
    m = re.sub(r"_\{([^{}]*)\}|_(\S)", lambda g: "\x01" + (g.group(1) or g.group(2)) + "\x02", m)
    m = re.sub(r"\\(arg|max|min|log|exp|sign|med)", r"\1", m)
    m = m.replace("{", "").replace("}", "").replace("\\", "")
    m = m.replace("\x04", "{").replace("\x05", "}").replace("-", "−").replace("ᵀ", "⊤")
    return m.strip()


def inline(text: str) -> list[tuple[str, str]]:
    """Paragraph LaTeX -> runs [(style, text)] with style in {'', 'b', 'i'}."""
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\$([^$]+)\$", lambda g: "\x00M" + math_to_text(g.group(1)) + "\x00", text)
    for ref in ("ref", "label"):
        text = re.sub(r"\\" + ref + r"\{[^}]*\}", "" if ref == "label" else "\x00R\x00", text)
    text = text.replace("{,}", ",")
    text = re.sub(r"\{\\scriptsize(\[[^\]]*\])\}", r"\1", text)
    text = text.replace("~", " ").replace("--", "–").replace("``", "“").replace("''", "”").replace("`", "‘").replace("'", "’")
    text = text.replace(r"\{", "{").replace(r"\}", "}")
    text = text.replace(r"\%", "%").replace(r"\,", " ").replace(r"\&", "&").replace(r"\_", "_").replace(r"\ ", " ")
    text = text.replace(r"vs.\ ", "vs. ").replace(r"\novel{}", "NOVEL").replace(r"\novel", "NOVEL")
    text = text.replace(r"\IEEEPARstart{A}{}", "A").replace(r"\emph{et al.}", "et al.").replace("\\\\", " ")
    text = strip_cmd(text, "texttt")
    text = strip_cmd(text, "url")
    runs: list[tuple[str, str]] = []
    i = 0
    pat = re.compile(r"\\(textbf|emph|textit)\{")
    while i < len(text):
        m = pat.search(text, i)
        if not m:
            runs.append(("", text[i:]))
            break
        runs.append(("", text[i:m.start()]))
        k = balanced(text, m.end() - 1)
        inner = text[m.end():k - 1]
        style = "b" if m.group(1) == "textbf" else "i"
        for st, t in inline(inner):
            runs.append((style if not st else st, t))
        i = k
    return [(s, t.replace("\x00M", "").replace("\x00", "")) for s, t in runs if t]


class Builder:
    def __init__(self, tectonic: str, preamble: str, cites: dict[str, int], labels: dict[str, str]):
        self.tectonic, self.preamble, self.cites, self.labels = tectonic, preamble, cites, labels
        self.n_snip = 0
        self.doc = Document()
        st = self.doc.styles["Normal"]
        st.font.name = "Times New Roman"
        st.font.size = Pt(10)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        for s in self.doc.sections:
            s.left_margin = s.right_margin = Inches(0.75)
            s.top_margin = s.bottom_margin = Inches(0.75)

    # -- rendering of LaTeX snippets as images
    def snippet(self, body: str, width_cm: float = 8.6) -> Path:
        self.n_snip += 1
        BUILD.mkdir(exist_ok=True)
        tex = BUILD / f"snip{self.n_snip:02d}.tex"
        doc = ("\\documentclass[varwidth=%.1fcm,border=3pt,10pt]{standalone}\n" % width_cm) + self.preamble + \
              "\\begin{document}\n" + body + "\n\\end{document}\n"
        tex.write_text(doc, encoding="utf-8")
        subprocess.run([self.tectonic, "-X", "compile", tex.name], cwd=BUILD, capture_output=True, check=True)
        png = tex.with_suffix(".png")
        pdf = pypdfium2.PdfDocument(str(tex.with_suffix(".pdf")))
        pdf[0].render(scale=300 / 72).to_pil().save(png)
        return png

    def image(self, path: Path, width_in: float) -> None:
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Inches(width_in))

    def para(self, latex: str, style: str | None = None, align=None, size=None, first_bold: bool = False) -> None:
        p = self.doc.add_paragraph(style=style)
        if align is not None:
            p.alignment = align
        self.fill(p, latex, size)

    def fill(self, p, latex: str, size=None) -> None:
        latex = self.resolve(latex)
        for st, t in inline(latex):
            script = None
            for part in re.split("([\x01\x02\x03])", t):
                if part in ("\x01", "\x02", "\x03"):
                    script = {"\x01": "sub", "\x03": "sup"}.get(part)
                    continue
                if not part:
                    continue
                r = p.add_run(part)
                r.bold = st == "b"
                r.italic = st == "i"
                if script:
                    setattr(r.font, "subscript" if script == "sub" else "superscript", True)
                if size:
                    r.font.size = Pt(size)

    def resolve(self, s: str) -> str:
        def cite(m):
            keys = [k.strip() for k in m.group(1).split(",")]
            return "[" + ", ".join(str(self.cites.get(k, "?")) for k in keys) + "]"
        s = re.sub(r"\\cite\{([^}]*)\}", cite, s)
        s = re.sub(r"\\eqref\{([^}]*)\}", lambda m: "(" + self.labels.get(m.group(1), "?") + ")", s)
        s = re.sub(r"\\ref\{([^}]*)\}", lambda m: self.labels.get(m.group(1), "?"), s)
        s = re.sub(r"(Eq\.|Eqs\.)\s*", r"\1 ", s)
        return s


def labels_from_aux(aux: Path) -> dict[str, str]:
    out = {}
    for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux.read_text(encoding="utf-8", errors="ignore")):
        out[m.group(1)] = m.group(2)
    return out


def bib_items(bbl: Path) -> tuple[dict[str, int], list[str]]:
    text = bbl.read_text(encoding="utf-8")
    items = re.split(r"\\bibitem\{", text)[1:]
    cites, refs = {}, []
    for n, it in enumerate(items, 1):
        key, _, body = it.partition("}")
        body = body.split("\\end{thebibliography}")[0]
        body = re.sub(r"\\BIBentry\w+", "", body)
        body = strip_cmd(body, "emph")
        body = strip_cmd(body, "url")
        body = body.replace("\\newblock", "").replace("\n", " ")
        body = re.sub(r"\s+", " ", body).strip()
        for a, u in ((r'{\"a}', "ä"), (r'{\"o}', "ö"), (r'{\"u}', "ü"), (r"{\i}", "ı"), (r"{\'c}", "ć"),
                     (r"{\v{c}}", "č"), (r"{\`o}", "ò"), (r"{\'e}", "é")):
            body = body.replace(a, u)
        body = body.replace("{", "").replace("}", "")
        cites[key] = n
        refs.append(body)
    return cites, refs


def split_blocks(body: str) -> list[tuple[str, str]]:
    """Top-level blocks of the document body in order."""
    envs = ("equation", "figure", "figure*", "table", "algorithm", "itemize", "enumerate", "abstract", "IEEEkeywords")
    blocks, i = [], 0
    pat = re.compile(r"\\begin\{(" + "|".join(re.escape(e) for e in envs) + r")\}")
    while i < len(body):
        m = pat.search(body, i)
        chunk = body[i:m.start()] if m else body[i:]
        for para in re.split(r"\n\s*\n", chunk):
            if para.strip():
                blocks.append(("text", para.strip()))
        if not m:
            break
        env = m.group(1)
        end = body.find("\\end{" + env + "}", m.end())
        blocks.append((env, body[m.end():end]))
        i = end + len("\\end{" + env + "}")
    return blocks


def add_table(b: Builder, content: str) -> None:
    cap = re.search(r"\\caption\{(.*?)\}\n", content)
    lab = re.search(r"\\label\{([^}]*)\}", content)
    num = b.labels.get(lab.group(1), "") if lab else ""
    p = b.doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"TABLE {to_roman(num)}\n")
    r.font.size = Pt(8)
    b.fill(p, cap.group(1) if cap else "", size=8)
    tab = re.search(r"\\begin\{tabular\}\{.*?\}\n(.*?)\\end\{tabular\}", content, re.S).group(1)
    rows = []
    for line in tab.split("\\\\"):
        line = re.sub(r"\\(toprule|midrule|bottomrule)", "", line)
        line = re.sub(r"\\cmidrule(\([a-z]*\))?\{[^}]*\}", "", line).strip()
        if not line:
            continue
        cells = [c.strip() for c in line.split("&")]
        expanded = []
        for c in cells:
            mc = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", c)
            mr = re.match(r"\\multirow\{\d+\}\{\*\}\{(.*)\}$", c)
            if mc:
                expanded += [mc.group(2)] + [""] * (int(mc.group(1)) - 1)
            elif mr:
                expanded.append(mr.group(1))
            else:
                expanded.append(c)
        rows.append(expanded)
    ncol = max(len(r) for r in rows)
    t = b.doc.add_table(rows=len(rows), cols=ncol)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j in range(ncol):
            cell = t.cell(i, j)
            cell.paragraphs[0].text = ""
            b.fill(cell.paragraphs[0], row[j] if j < len(row) else "", size=8)
            if i == 0:
                for r in cell.paragraphs[0].runs:
                    r.bold = True
    note = re.search(r"\\parbox\{\\columnwidth\}\{\\footnotesize(.*)\}\s*$", content.strip(), re.S)
    if note:
        b.para(note.group(1).strip(), size=8)


def to_roman(n: str) -> str:
    try:
        v = int(n)
    except ValueError:
        return n
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for k, r in vals:
        while v >= k:
            out += r
            v -= k
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tectonic", required=True)
    ap.add_argument("--paper", default="paper_v2", help="folder under deliverables/ holding main.tex")
    ap.add_argument("--out", default="Mem-RCA_paper_v2.docx")
    ap.add_argument("--keywords-label", default="Index Terms")
    args = ap.parse_args()
    global PAPER, BUILD
    PAPER = ROOT / "deliverables" / args.paper
    BUILD = PAPER / "docx_build"
    src = (PAPER / "main.tex").read_text(encoding="utf-8")
    pre = src.split("\\begin{document}")[0]
    preamble = "\n".join(l for l in pre.splitlines()[1:] if not l.startswith("\\graphicspath") and "hyperref" not in l and "IEEEkeywordsname" not in l)
    cites, refs = bib_items(PAPER / "main.bbl")
    labels = labels_from_aux(PAPER / "main.aux")
    b = Builder(args.tectonic, preamble, cites, labels)
    body = src.split("\\begin{document}")[1].split("\\bibliographystyle")[0]
    defs = dict(re.findall(r"\\newcommand\{\\(PROP\w+)\}\{((?:[^{}]|\{[^{}]*\})*)\}", pre))
    for k, v in sorted(defs.items(), key=lambda kv: -len(kv[0])):
        body = body.replace("\\" + k, v)

    title = re.search(r"\\title\{(.*?)\}\n", body).group(1)
    p = b.doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title)
    r.font.size = Pt(20)
    blocks = re.findall(r"\\IEEEauthorblockN\{(.*?)\}\s*\\IEEEauthorblockA\{(.*?)\}\s*(?:\\and|\\linebreakand|\n\})",
                        body, re.S)
    grid = b.doc.add_table(rows=(len(blocks) + 2) // 3, cols=3)
    grid.alignment = WD_TABLE_ALIGNMENT.CENTER
    rows = [blocks[i:i + 3] for i in range(0, len(blocks), 3)]
    for r_i, row in enumerate(rows):
        start = (3 - len(row)) // 2  # centre a short last row
        for c_i, (name, aff) in enumerate(row):
            cell = grid.cell(r_i, start + c_i)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(name.replace(r"\ ", " ").replace("~", " "))
            run.font.size = Pt(11)
            for line in aff.split("\\\\"):
                q = cell.add_paragraph()
                q.alignment = WD_ALIGN_PARAGRAPH.CENTER
                q.add_run(line.strip()).font.size = Pt(9)
    b.doc.add_paragraph()
    body = body.split("\\maketitle", 1)[1]

    sec_n, sub_n = 0, 0
    for kind, content in split_blocks(body):
        if kind == "abstract":
            p = b.doc.add_paragraph()
            r = p.add_run("Abstract—")
            r.bold = r.italic = True
            b.fill(p, content.strip(), size=9)
            for run in p.runs:
                run.bold = True
            continue
        if kind == "IEEEkeywords":
            p = b.doc.add_paragraph()
            r = p.add_run(args.keywords_label + "—")
            r.bold = r.italic = True
            b.fill(p, content.strip(), size=9)
            # two-column body after the front matter
            sect = b.doc.add_section(WD_SECTION.CONTINUOUS)
            cols = sect._sectPr.xpath("./w:cols")
            c = cols[0] if cols else OxmlElement("w:cols")
            c.set(qn("w:num"), "2")
            c.set(qn("w:space"), "360")
            if not cols:
                sect._sectPr.append(c)
            continue
        if kind == "equation":
            lab = re.search(r"\\label\{([^}]*)\}", content)
            eq = re.sub(r"\\label\{[^}]*\}", "", content)
            eq = "\n".join(line for line in eq.splitlines() if line.strip())
            png = b.snippet("\\begin{equation*}" + eq + "\\end{equation*}")
            tbl = b.doc.add_table(rows=1, cols=2)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.cell(0, 0).paragraphs[0].add_run().add_picture(str(png), width=Inches(2.9))
            tbl.cell(0, 1).paragraphs[0].add_run(f"({labels.get(lab.group(1), '')})" if lab else "")
            tbl.cell(0, 1).paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
            tbl.columns[0].width = Inches(3.0)
            tbl.columns[1].width = Inches(0.35)
            continue
        if kind in ("figure", "figure*"):
            cap = re.search(r"\\caption\{(.*)\}\s*\n\\label", content, re.S)
            lab = re.search(r"\\label\{([^}]*)\}", content)
            inc = re.search(r"\\includegraphics\[[^]]*\]\{([^}]*)\}", content)
            if inc:
                b.image(FIGS / (Path(inc.group(1)).stem + ".png"), 3.3)
            else:
                tikz = re.search(r"(\\begin\{tikzpicture\}.*\\end\{tikzpicture\})", content, re.S).group(1)
                b.image(b.snippet(tikz, 18 if kind == "figure*" else 8.6), 3.3)
            p = b.doc.add_paragraph()
            r = p.add_run(f"Fig. {labels.get(lab.group(1), '')}. ")
            r.font.size = Pt(8)
            b.fill(p, cap.group(1) if cap else "", size=8)
            continue
        if kind == "table":
            add_table(b, content)
            continue
        if kind == "algorithm":
            cap = re.search(r"\\caption\{(.*?)\}", content).group(1)
            alg = re.search(r"(\\begin\{algorithmic\}.*\\end\{algorithmic\})", content, re.S).group(1)
            p = b.doc.add_paragraph()
            r = p.add_run("Algorithm 1: " + cap)
            r.bold = True
            b.image(b.snippet(alg, 8.6), 3.3)
            continue
        if kind in ("itemize", "enumerate"):
            for n, item in enumerate(re.split(r"\\item", content)[1:], 1):
                style = "List Bullet" if kind == "itemize" else "List Number"
                b.para(item.strip(), style=style)
            continue
        # plain text: headings or paragraphs
        text = re.sub(r"^\s*%.*\n?", "", content, flags=re.M).strip()
        m = re.match(r"\\section\*?\{(.*?)\}(\\label\{[^}]*\})?", text)
        if m:
            star = text.startswith("\\section*")
            if not star:
                sec_n += 1
                sub_n = 0
            h = b.doc.add_heading(level=1)
            r = h.add_run(("" if star else to_roman(str(sec_n)) + ". ") + m.group(1).upper())
            r.font.size = Pt(10)
            text = text[m.end():].strip()
        m = re.match(r"\\subsection\{(.*?)\}(\\label\{[^}]*\})?", text)
        if m:
            sub_n += 1
            h = b.doc.add_heading(level=2)
            r = h.add_run(chr(64 + sub_n) + ". " + m.group(1))
            r.font.size = Pt(10)
            r.italic = True
            r.font.name = "Times New Roman"
            text = text[m.end():].strip()
        text = re.sub(r"^%.*$", "", text, flags=re.M).strip()
        if text:
            b.para(text, align=WD_ALIGN_PARAGRAPH.JUSTIFY)

    h = b.doc.add_heading(level=1)
    h.add_run("REFERENCES").font.size = Pt(10)
    for n, ref in enumerate(refs, 1):
        p = b.doc.add_paragraph()
        b.fill(p, f"[{n}] " + ref, size=8)
    for h in b.doc.styles:
        if h.name.startswith("Heading"):
            h.font.name = "Times New Roman"
            h.font.color.rgb = None
    out = PAPER / args.out
    b.doc.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
