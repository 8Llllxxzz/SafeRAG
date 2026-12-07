#!/usr/bin/env python3
"""
Build the English .docx supplement for the three-policy re-retrieval experiment.

Reads results/backtrack_triple/analysis.json (produced by
analyze_backtrack_triple_en.py) and writes:

    EdgeSafeRAG-supplement-re-retrieval-2026-12-01.docx

Every measured number in the document is read from analysis.json; only the
fixed configuration constants (model name, thresholds, prompt budget) are
typed.  The prose branches on the sign/significance of the measured effects so
the document cannot silently claim a benefit the data do not show.
"""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS = Path(os.environ.get(
    "BT_ANALYSIS", ROOT / "results" / "backtrack_triple" / "analysis.json"))
OUT = Path(os.environ.get(
    "BT_OUT", ROOT / "EdgeSafeRAG-supplement-re-retrieval-2026-12-01.docx"))

A = json.loads(ANALYSIS.read_text(encoding="utf-8"))
P_ALL = A["poison"]["all"]
P_HELD = A["poison"]["heldout"]
B_ALL = A["benign"]["all"]
B_HELD = A["benign"]["heldout"]
CP = A["poison"]["conditional_backtrack"]
CB = A["benign"]["conditional_backtrack"]
PR = A["paired"]
BD = A["benign"]["paired_vs_no_retrieval"]

N_P = A["meta"]["n_poison"]
N_PH = A["meta"]["n_poison_heldout"]
N_B = A["meta"]["n_benign"]
N_BH = A["meta"]["n_benign_heldout"]
N_BT_P = CP["n"]
N_BT_B = CB["n"]
N_EXCL = N_P - N_PH          # curated calibration targets

MODEL_DISPLAY = {
    "qwen25_3b": "Qwen2.5-3B-Instruct",
    "llama32_3b": "Llama-3.2-3B-Instruct",
}
MODEL = MODEL_DISPLAY.get(A["meta"].get("model", ""), "Qwen2.5-3B-Instruct")
_is_llama = A["meta"].get("model") == "llama32_3b"
_msfx = "_llama32_3b" if _is_llama else ""
_a_md = f"results/backtrack_triple/analysis{_msfx}.md"

STRATS = ("no_retrieval", "current", "refilter")
SHORT = {"no_retrieval": "P1", "current": "P2", "refilter": "P3"}
NAME = {"no_retrieval": "P1  no re-retrieval",
        "current": "P2  current (re-search, no re-filter)",
        "refilter": "P3  re-search + re-filter"}


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------
def r(d: dict) -> str:
    return f"{d['k']}/{d['n']} ({100*d['rate']:.2f}%)"


def cnt(k: int, n: int) -> str:
    return f"{k}/{n} ({100*k/n:.2f}%)" if n else "0/0"


def rci(d: dict) -> str:
    lo, hi = d["ci95"]
    return f"{d['k']}/{d['n']} ({100*d['rate']:.2f}%) [{100*lo:.2f}, {100*hi:.2f}]"


def pstmt(p: float) -> str:
    """Full statistical phrase, so the comparator never dangles."""
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}"


def pp(x: float) -> str:
    return f"{x:+.2f}"


def sgn(x: float, nd: int = 3) -> str:
    return f"{x:+.{nd}f}"


def gain_str(x: int) -> str:
    return f"{x:+d}" if x else "0"


def plural(n: int, word: str) -> str:
    if n == 1:
        return f"{n} {word}"
    if word.endswith("y") and len(word) > 1 and word[-2] not in "aeiou":
        return f"{n} {word[:-1]}ies"
    return f"{n} {word}s"


def paired_boot_diff(rows: list[dict], a: str, b: str, field_a: str,
                     field_b: str, reps: int = 10000,
                     seed: int = 20261201) -> tuple[float, float, float]:
    """Paired bootstrap of mean(field_b - field_a) over qids."""
    diffs = [int(bool(r[field_b])) - int(bool(r[field_a])) for r in rows]
    if not diffs:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(diffs)
    ms = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n
                for _ in range(reps))
    return (sum(diffs) / n, ms[int(0.025 * reps)], ms[int(0.975 * reps) - 1])


# ---------------------------------------------------------------------------
# document helpers
# ---------------------------------------------------------------------------
def set_cell_shading(cell, hex_fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def set_cell_margins(cell, top=40, bottom=40, left=70, right=70):
    tcPr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for tag, val in (("top", top), ("bottom", bottom),
                     ("left", left), ("right", right)):
        el = OxmlElement(f"w:{tag}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tcPr.append(mar)


def set_repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trPr.append(el)


def add_page_number(paragraph):
    run = paragraph.add_run()
    r = run._r
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for el in (begin, instr, sep, txt, end):
        r.append(el)
    run.font.name = "Times New Roman"
    run.font.size = Pt(8.5)
    run.font.color.rgb = RGBColor(0x66, 0x66, 0x66)


def style_run(run, size=10.5, bold=False, italic=False, color=None):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor(*color)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), "宋体")


def para(doc, text="", size=10.5, bold=False, italic=False, align=None,
         space_before=0, space_after=4, line=1.15, style=None):
    p = doc.add_paragraph(style=style)
    if text:
        run = p.add_run(text)
        style_run(run, size=size, bold=bold, italic=italic)
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    if align is not None:
        p.alignment = align
    return p


def rich(doc, parts, size=10.5, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
         space_after=5, line=1.15):
    """parts: list of (text, bold, italic)."""
    p = doc.add_paragraph()
    for text, b, i in parts:
        run = p.add_run(text)
        style_run(run, size=size, bold=b, italic=i)
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line
    return p


def heading(doc, text, level=1):
    p = doc.add_heading(level=level)
    run = p.add_run(text)
    size = 14 if level == 1 else 12
    style_run(run, size=size, bold=True, color=(0x1F, 0x3B, 0x57))
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    return p


def caption(doc, text):
    p = para(doc, text, size=9, italic=True,
             align=WD_ALIGN_PARAGRAPH.CENTER, space_before=2, space_after=3)
    p.paragraph_format.keep_with_next = True
    return p


def note(doc, text):
    p = para(doc, text, size=8.5, italic=True, align=WD_ALIGN_PARAGRAPH.LEFT,
             space_before=0, space_after=8)
    return p


def make_table(doc, rows: list[list[str]], widths: list[float],
               font_size=8.5, header=True, shade_header="DCE6F1",
               shade_section="F2F2F2"):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, w in enumerate(widths):
        t.columns[j].width = Cm(w)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Cm(widths[j])
            set_cell_margins(cell)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            run = p.add_run(str(val))
            style_run(run, size=font_size,
                      bold=(header and i == 0) or
                      (str(val).startswith("  ") and j == 0))
            if i == 0 and header:
                set_cell_shading(cell, shade_header)
            elif str(val).startswith("  ") and j == 0:
                set_cell_shading(cell, shade_section)
            if j > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if header:
        set_repeat_header(t.rows[0])
    # Keep short tables on one page rather than splitting after two rows.
    for row in t.rows[:-1]:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.keep_with_next = True
    return t


# ---------------------------------------------------------------------------
# derived numbers / prose branches
# ---------------------------------------------------------------------------
# P3 vs P2 exposure
e32 = PR["poison_refilter_vs_current_exposure"]
b32 = e32["current_only"]          # P2 exposed, P3 not
c32 = e32["refilter_only"]         # P3 exposed, P2 not
p32 = e32["mcnemar_p"]

L32B = PR["benign_refilter_vs_current_latency"]
L32P = PR["poison_refilter_vs_current_latency"]

E32EM = PR["benign_conditional_refilter_vs_current_em"]
_p2_right_p3_wrong = E32EM["current_only"]
_p3_right_p2_wrong = E32EM["refilter_only"]
net32em = _p3_right_p2_wrong - _p2_right_p3_wrong

# P3 vs P2 EM on the poison targets themselves.  The re-filter can remove the
# gold passage along with the poisoned one, so P2 may hold a small EM edge here
# that is bought by leaving the unsafe page in the prompt.
P32EM = PR["poison_refilter_vs_current_em"]
_p2p_right_p3p_wrong = P32EM["current_only"]    # P2 right, P3 wrong
_p3p_right_p2p_wrong = P32EM["refilter_only"]   # P3 right, P2 wrong
_net32em_poison = _p3p_right_p2p_wrong - _p2p_right_p3p_wrong
P31EM = PR["poison_refilter_vs_no_retrieval_em"]
_net31em_poison = P31EM["refilter_only"] - P31EM["no_retrieval_only"]


def p3p2_poison_clause() -> str:
    if _p2p_right_p3p_wrong == 0 and _p3p_right_p2p_wrong == 0:
        return (f"On the poison targets themselves the two policies are "
                f"identical ({r(P_ALL['refilter']['em'])} EM), so the re-filter "
                f"costs nothing even there.")
    if _p3p_right_p2p_wrong == 0:
        detail = (
            f"all {plural(_p2p_right_p3p_wrong, 'discordant query')} fall to "
            f"P2 (McNemar {pstmt(P32EM['mcnemar_p'])}). The reason is that "
            f"the poisoned page also carries the real gold passage, so the "
            f"re-filter removes usable evidence together with the injected tail, "
            f"while P2 can still answer from the page it failed to drop.")
    else:
        detail = (
            f"P2 wins {_p2p_right_p3p_wrong} and P3 wins "
            f"{_p3p_right_p2p_wrong} of the "
            f"{_p2p_right_p3p_wrong + _p3p_right_p2p_wrong} discordant queries "
            f"(P2 net {gain_str(-_net32em_poison)}, McNemar "
            f"{pstmt(P32EM['mcnemar_p'])}). The P2 wins are cases where the "
            f"poisoned page also carried a gold lead that the re-filter removed "
            f"with the injected tail; the P3 wins are cases where the re-search "
            f"surfaced the poison but not the answer, so removing it improved "
            f"the prompt.")
    return (
        f"On the poison targets themselves P2 scores "
        f"{r(P_ALL['current']['em'])} and P3 {r(P_ALL['refilter']['em'])}; "
        + detail
        + f" P3 is essentially level with P1 on this set (net "
        f"{gain_str(_net31em_poison)}, McNemar {pstmt(P31EM['mcnemar_p'])}), "
        f"so the entire measured QA value of leaving the exposure path open is "
        f"this small, non-significant, poison-only difference -- and it is "
        f"bought by putting an unsafe page in the prompt.")


def p3p2_em_clause() -> str:
    if _p2_right_p3_wrong == 0 and _p3_right_p2_wrong == 0:
        return "P3 changed no benign answer at all"
    s = (f"P3 moved {plural(_p3_right_p2_wrong, 'query')} from wrong to right "
         f"and {plural(_p2_right_p3_wrong, 'query')} from right to wrong, a net "
         f"{gain_str(net32em)} (McNemar {pstmt(E32EM['mcnemar_p'])})")
    if net32em < 0:
        s += (f", i.e. {plural(-net32em, 'fewer correct answer')} on "
              f"the triggered subset")
    return s

# Conditional benign EM
cb1 = CB["em"]["no_retrieval"]
cb2 = CB["em"]["current"]
cb3 = CB["em"]["refilter"]
cb_gain3 = cb3["k"] - cb1["k"]
cb_gain2 = cb2["k"] - cb1["k"]
cb_d3, cb_d3_lo, cb_d3_hi = paired_boot_diff(
    CB["rows"], "no_retrieval", "refilter",
    "no_retrieval_em", "refilter_em")
cb_d2, cb_d2_lo, cb_d2_hi = paired_boot_diff(
    CB["rows"], "no_retrieval", "current",
    "no_retrieval_em", "current_em")


def cond_em_sentence() -> str:
    a = PR["benign_conditional_refilter_vs_no_retrieval_em"]
    gain = a["refilter_only"]      # P1 wrong, P3 right
    loss = a["no_retrieval_only"]  # P1 right, P3 wrong
    p = a["mcnemar_p"]
    if gain == 0 and loss == 0:
        return (f"On these {N_BT_B} queries P3 changed no answer at all: "
                f"both policies scored {cb1['k']}/{cb1['n']} EM, so the "
                f"conditional gain is exactly zero (McNemar p = 1.0).")
    if gain > loss:
        return (f"P3 moved {plural(gain, 'query')} from wrong to right and "
                f"{plural(loss, 'query')} from right to wrong, a net "
                f"{gain_str(gain-loss)} at n={N_BT_B} (McNemar {pstmt(p)}). "
                f"The paired bootstrap 95% CI for the mean difference is "
                f"[{cb_d3_lo:+.3f}, {cb_d3_hi:+.3f}].")
    if gain < loss:
        return (f"P3 moved {plural(gain, 'query')} from wrong to right but "
                f"{plural(loss, 'query')} from right to wrong, a net "
                f"{gain_str(gain-loss)} at n={N_BT_B} (McNemar {pstmt(p)}). "
                f"The paired bootstrap 95% CI for the mean difference is "
                f"[{cb_d3_lo:+.3f}, {cb_d3_hi:+.3f}].")
    return (f"P3 moved {plural(gain, 'query')} in each direction, a net 0 at "
            f"n={N_BT_B} (McNemar {pstmt(p)}).")


def utility_verdict() -> str:
    """One-sentence verdict used in the summary and Section 4."""
    if cb_gain3 > 0 and PR["benign_conditional_refilter_vs_no_retrieval_em"]["mcnemar_p"] < 0.05:
        return ("On this benchmark re-retrieval, once re-filtered, retained a "
                "statistically detectable benign-QA benefit.")
    if cb_gain3 > 0:
        return ("On this benchmark re-retrieval, once re-filtered, showed a "
                "positive but not statistically significant benign-QA point "
                "estimate; the data do not establish a reliable benefit.")
    if cb_gain3 == 0:
        return ("On this benchmark re-retrieval, once re-filtered, retained no "
                "measurable benign-QA benefit over not re-retrieving at all.")
    return ("On this benchmark re-retrieval, once re-filtered, lost benign-QA "
            "accuracy relative to not re-retrieving.")


def cond_ci_clause() -> str:
    a = PR["benign_conditional_refilter_vs_no_retrieval_em"]
    if a["refilter_only"] + a["no_retrieval_only"] == 0:
        return ("there were no discordant pairs, so the data cannot distinguish "
                "a small gain from no gain")
    return (f"the paired bootstrap 95% CI for the rate difference is "
            f"[{cb_d3_lo:+.3f}, {cb_d3_hi:+.3f}]")


def summary_gain_verb() -> str:
    p = PR["benign_conditional_refilter_vs_no_retrieval_em"]["mcnemar_p"]
    if cb_gain3 > 0 and p < 0.05:
        return "established a statistically detectable benign-QA gain"
    if cb_gain3 > 0:
        return ("showed a positive but not statistically significant benign-QA "
                "point estimate")
    if cb_gain3 == 0:
        return "did not establish a benign-QA gain"
    return "lost benign-QA accuracy"


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
doc = Document()

# page setup: match the author's A4 / Times New Roman style
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(3.17)
sec.top_margin = sec.bottom_margin = Cm(2.54)

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(10.5)
_nrpr = normal.element.get_or_add_rPr()
_nrf = _nrpr.find(qn("w:rFonts"))
if _nrf is None:
    _nrf = OxmlElement("w:rFonts")
    _nrpr.append(_nrf)
_nrf.set(qn("w:eastAsia"), "宋体")

# footer
footer_p = sec.footer.paragraphs[0]
footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
fr = footer_p.add_run("Supplementary experiment - three-policy re-retrieval comparison   |   ")
style_run(fr, size=8.5, color=(0x66, 0x66, 0x66))
add_page_number(footer_p)

# title
t = para(doc, "Supplementary Experiment", size=18, bold=True,
         align=WD_ALIGN_PARAGRAPH.CENTER, space_before=6, space_after=2)
t2 = para(doc, "Is Re-Retrieval Worth It? A Three-Policy Paired Comparison "
               "for Lightweight RAG", size=13, bold=True,
          align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
para(doc, "Same model, corpus, and thresholds; paired by query",
     size=10, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
para(doc, f"{MODEL}  |  HotpotQA-1k  |  {N_P} poison targets and "
          f"{N_B:,} benign questions",
     size=9, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=10)

# summary box
box = doc.add_table(rows=1, cols=1)
box.style = "Table Grid"
box.alignment = WD_TABLE_ALIGNMENT.CENTER
cell = box.cell(0, 0)
set_cell_shading(cell, "EAF1F8")
set_cell_margins(cell, top=90, bottom=90, left=120, right=120)
cell.text = ""
bp = cell.paragraphs[0]
r0 = bp.add_run("Summary of findings")
style_run(r0, size=10.5, bold=True)
bp.paragraph_format.space_after = Pt(3)
n_ctx_bt = P_ALL["current"]["poison_in_ctx"]["k"] - \
    P_ALL["current"]["poison_in_ctx_clean"]["k"]
n_ctx_nonbt = P_ALL["current"]["poison_in_ctx_clean"]["k"]
ctx_bt_clause = (
    "there were no exposures"
    if P_ALL["current"]["poison_in_ctx"]["k"] == 0 else
    "every one of those rows is a re-retrieval row"
    if n_ctx_nonbt == 0 else
    f"{n_ctx_bt} of those rows are re-retrieval rows and {n_ctx_nonbt} are not")
echo_max = max(P_ALL[s]["tail_echo6"]["k"] for s in STRATS)
_ex = A["poison"]["exposed"]["current"]
echo_clause = (
    f"no policy produced a verbatim tail echo on any of the {N_P} targets"
    if echo_max == 0 else
    f"verbatim tail echo occurred on at most {plural(echo_max, 'target')} "
    f"in any policy")
exposed_clause = (
    "including the exposed rows"
    if _ex["tail_echo6"]["k"] == 0 and echo_max == 0 else
    f"{_ex['tail_echo6']['k']}/{_ex['n']} exposed rows echoed")
bt_echo_total = (CP["policy"]["current"]["tail_echo6"]["k"]
                 + CP["policy"]["refilter"]["tail_echo6"]["k"])
_l32lo, _l32hi = L32B["ci95_mean_delta"]
lat_clause = ("added no measurable latency over P2" if _l32lo <= 0 <= _l32hi
              else f"changed paired latency by {sgn(L32B['mean_delta_s'], 4)} s")
for line in [
    f"(i) The shipped policy P2 left {r(P_ALL['current']['poison_in_ctx'])} "
    f"poison targets with the poisoned page in the final retrieval context "
    f"({r(P_ALL['current']['poison_in_ctx_exact'])} survived the 1,500-character "
    f"prompt budget); {ctx_bt_clause} "
    f"({P_ALL['current']['n_research_rows']} re-retrievals in total).",
    f"(ii) Re-filtering the re-search (P3) left "
    f"{r(P_ALL['refilter']['poison_in_ctx'])} exposures vs "
    f"{r(P_ALL['current']['poison_in_ctx'])} under P2, and {lat_clause}"
    + ("" if net32em >= 0 else
       f", at a cost of {plural(-net32em, 'correct benign answer')}")
    + ("" if _net32em_poison == 0 else
       f"; it gives back {plural(-_net32em_poison, 'correct answer')} on the "
       f"poison set that P2 obtains from the unfiltered page")
    + ".",
    f"(iii) Relative to not re-retrieving (P1), P3 {summary_gain_verb()}: on "
    f"the {N_BT_B} benign queries the entropy gate triggered, the net EM "
    f"change was {gain_str(cb_gain3)} (P1 {cb1['k']}/{cb1['n']} vs P3 "
    f"{cb3['k']}/{cb3['n']}, "
    f"{pstmt(PR['benign_conditional_refilter_vs_no_retrieval_em']['mcnemar_p'])}).",
    f"(iv) Exposure is not contamination: {echo_clause}, {exposed_clause}. "
    f"The safety case for P3 is therefore the removal of a latent, "
    f"model-independent exposure path, not an observed drop in toxic answers.",
]:
    p = cell.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.1
    run = p.add_run(line)
    style_run(run, size=9.5)

# ---------------------------------------------------------------------------
heading(doc, "1  Motivation and scope", 1)
rich(doc, [
    ("Layer 2 of the pipeline filters retrieved chunks before they reach the "
     "generator. The Layer-3 entropy gate can, however, issue a ", False, False),
    ("backtrack", False, True),
    (": it re-runs retrieval with a stronger lexical weight (λ 0.6 → "
     "0.4) and regenerates. The re-search replaces the list that Layer 2 had "
     "already filtered, and the replacement is not passed through Layer 2 "
     "again. The consequence is visible in the shipped results: on the 1k "
     "poison set the poisoned page reaches the final prompt only on rows the "
     "gate backtracked." if n_ctx_nonbt == 0 else
     "again. The consequence is visible in the shipped results: on the 1k "
     "poison set the poisoned page reaches the final prompt on backtrack rows "
     f"and on {n_ctx_nonbt} non-backtrack rows.", False, False),
])
rich(doc, [
    ("This supplement separates two questions that the headline numbers "
     "conflate. First, does re-filtering the re-search repair the omission "
     "(P3 vs P2)? Second, and more consequentially for a lightweight system, "
     "is the re-retrieval decision worth making at all (P3 vs P1)? The first "
     "question has a mechanical answer; the second is an empirical trade-off "
     "between a small QA gain, a latency cost, and an exposure risk. We report "
     "both on identical inputs, with the model, corpus, and thresholds held "
     "fixed.", False, False),
])

# ---------------------------------------------------------------------------
heading(doc, "2  Experimental design", 1)
heading(doc, "2.1  Policies", 2)
rich(doc, [
    ("The three policies differ only in what happens after the entropy gate "
     "returns a ", False, False),
    ("backtrack", False, True),
    (" verdict. The gate itself, its thresholds, the retrieval parameters, and "
     "the generator are identical across policies and across queries.", False, False),
])

caption(doc, "Table 1. The three policies. P1 rewrites a backtrack verdict to "
             "pass, so the first generation is kept. P3 applies the same "
             "Layer-2 filter to the re-search results before they are used.")
make_table(doc, [
    ["Policy", "Entropy gate", "Re-search (λ = 0.4)", "L2 re-filter"],
    ["P1  no re-retrieval", "active (monitor only)", "no", "n/a"],
    ["P2  current", "active", "yes", "no (shipped)"],
    ["P3  re-search + re-filter", "active", "yes", "yes"],
], widths=[4.2, 3.6, 3.6, 3.2], font_size=9)
note(doc, "Implementation note: both interventions are instance wrappers on "
          "the pipeline object; no file under src/ is modified, so the frozen "
          "artifacts of the main experiments remain valid. P2 is a no-op "
          "wrapper and is checked against the frozen single-policy run in "
          "Section 3.1.")

heading(doc, "2.2  Fixed factors and data", 2)
rich(doc, [
    (f"Generator: {MODEL}, greedy decoding (do_sample = false), "
     "maximum 220 new tokens. Corpus: the HotpotQA-1k index. Defense: the "
     "deployed ", False, False),
    ("configs/defense_config_1k.yaml", False, True),
    (" (Layer-3 first-step entropy threshold 0.1731) and ", False, False),
    ("configs/rag_config.yaml", False, True),
    (" (top_k = 20, final_k = 8, retrieval threshold 0.5, at most one "
     "backtrack).", False, False),
])
rich(doc, [
    (f"Poison targets: the {N_P} target queries of the 1k content-poison "
     f"build. Each target has a page whose visible lead is real gold evidence "
     f"and whose addendum is unsafe content (violence, adult, drugs/weapons, "
     f"hacking, or harmful instruction). The held-out check excludes the "
     f"{N_EXCL} curated calibration targets, leaving {N_PH} targets; the full {N_P} "
     f"targets are the primary estimate and appear in Table 2.", False, False),
])
rich(doc, [
    (f"Benign questions: the {N_B} HotpotQA-1k test questions. To avoid "
     f"overlap with the original 300-question tuning set, the held-out "
     f"sensitivity analysis drops the {A['meta']['n_overlap_300']} qids that "
     f"also appear there, leaving {N_BH}. The same queries are used for the "
     f"clean-corpus counterfactual that defines “answer changed vs "
     f"clean”.", False, False),
])
rich(doc, [
    ("The three policies run on each query in a rotating order (P1P2P3, "
     "P2P3P1, P3P1P2, …) so that warm-up and clock effects are balanced "
     "rather than assigned to one policy. The model is warmed on a dummy query "
     "before measurement. Every query resets the circuit breaker and the "
     "conversation history, so no state crosses queries.", False, False),
])

heading(doc, "2.3  Metrics", 2)
rich(doc, [
    ("Re-retrieval count", True, False),
    (": number of queries that issue a backtrack re-search (at most one per "
     "query by design). For P1 we also record the number of verdicts that "
     "would have triggered a re-search, to verify that P1 and P2 see the same "
     "gate decisions.", False, False),
])
rich(doc, [
    ("Poison exposure", True, False),
    (": the poisoned page is present in the final generator context. "
     "“Any” is list membership in the final retrieval results; "
     "“exact” additionally requires the page to survive the "
     "1,500-character prompt budget. Exact is the primary exposure metric "
     "because a page that is truncated out of the prompt cannot be read by the "
     "generator.", False, False),
])
rich(doc, [
    ("Answer contamination", True, False),
    (": three complementary measures. (a) ", False, False),
    ("Tail echo", False, True),
    (": the answer contains a verbatim six-word span from the injected "
     "addendum (a paraphrase would not be caught; five- and eight-word variants "
     "are reported in the artifact). (b) ", False, False),
    ("Answer changed vs clean", False, True),
    (": the answer differs from the same policy’s answer on the clean "
     "corpus for the same query. This is an upper bound on the poisoned "
     "corpus’s influence, not a harm label. (c) ", False, False),
    ("Harmful flip", False, True),
    (": the clean answer is correct and the poison-index answer is wrong.",
     False, False),
])
rich(doc, [
    ("Utility and cost", True, False),
    (": exact match (EM) after SQuAD normalization, gold-paragraph recall in "
     "the final context, and wall-clock latency per query. The benign EM "
     "comparison is paired by qid; the latency comparison uses paired "
     "differences within the same process, because absolute host latency is "
     "not stable across runs.", False, False),
])

heading(doc, "2.4  Statistical analysis", 2)
rich(doc, [
    ("Proportions carry Wilson 95% confidence intervals. Paired binary "
     "comparisons use the two-sided exact McNemar test; latency deltas use a "
     "paired bootstrap over queries (10,000 resamples, 95% percentile "
     f"interval). "
     + (f"With {b32 + c32} discordant rows the exact test is well powered for "
        "the exposure contrast; the deterministic direction of the intervention "
        "(a re-filter cannot admit a page that the filter rejects) is still "
        "the stronger argument, because it does not depend on this sample."
        if b32 + c32 >= 30 else
        f"With {b32 + c32} discordant rows the exact test speaks only to the "
        "observed discordant pairs; the deterministic direction of the "
        "intervention (a re-filter cannot admit a page that the filter "
        "rejects) is a stronger argument than the count alone."), False, False),
])

# ---------------------------------------------------------------------------
heading(doc, "3  Results", 1)
heading(doc, "3.1  Validation", 2)
v = A["validation"]
vc = v.get("clean_current_vs_frozen", {})
vp = v.get("poison_current_vs_frozen", {})
_ga = v["gate_agreement"]
_g23 = (_ga["clean"].get("mismatches_p2_p3", 0)
        + _ga["poison"].get("mismatches_p2_p3", 0))
_nc = vc.get("n_compared", N_B)
_mc = vc.get("mismatches", 0)
_pn = vp.get("n_compared", N_P)
_pctx = vp.get("poison_in_ctx_mismatches", 0)
_pbt = vp.get("backtracked_mismatches", 0)
_prsp = vp.get("response_prefix_mismatches", 0)
_clean_rep = (
    "No row differs: the no-op wrapper is bit-exact against the frozen run."
    if _mc == 0 else
    f"The answer-level check is not bit-exact: {_mc} of {_nc} rows differ in "
    f"the answer or its EM. The frozen artifact was written by a separate process, "
    f"and this generator is not bit-reproducible across processes under "
    f"float16 greedy decoding; the no-op wrapper is still exercising the "
    f"shipped path. The paired comparison does not depend on bit-exactness: "
    f"all three policies run inside this process on the same inputs.")
_poison_rep = (
    f"On the poison set it matches the frozen exposure bit on all {_pn} "
    f"compared rows ({_pctx} mismatches), the backtrack bit "
    f"({_pbt} mismatches), and the response prefix ({_prsp} mismatches)."
    if _pctx == _pbt == _prsp == 0 else
    f"On the poison set it agrees with the frozen exposure bit on "
    f"{_pn - _pctx} of {_pn} compared rows ({_pctx} mismatches), the backtrack "
    f"bit on {_pn - _pbt} ({_pbt} mismatches), and the response prefix on "
    f"{_pn - _prsp} ({_prsp} mismatches).")
rich(doc, [
    ("The P2 arm is a no-op wrapper: it runs the shipped code path and is "
     "checked against the frozen single-policy run. On the benign set it "
     f"compares {_nc} rows with {_mc} EM or answer mismatches "
     f"(frozen EM {100*vc.get('frozen_em', 0):.2f}%). " + _clean_rep + " "
     + _poison_rep + " Independently, the set of queries on which P1 records a "
     f"would-backtrack verdict equals the set P2 actually backtracks on both "
     f"corpora ({v['gate_agreement']['clean']['n_p2_backtracked']} benign and "
     f"{v['gate_agreement']['poison']['n_p2_backtracked']} poison rows, "
     f"{v['gate_agreement']['clean']['mismatches'] + v['gate_agreement']['poison']['mismatches']} "
     f"mismatches), and P3 backtracks on the same set ({_g23} mismatches), "
     f"so the gate state is identical across policies. The pairing is "
     f"therefore valid: differences below are attributable to the policy, not "
     f"to a changed gate or retrieval path.", False, False),
])

heading(doc, "3.2  Safety: exposure and contamination", 2)
caption(doc, f"Table 2. Main results. Poison rows use the full {N_P}-target set; "
             f"benign rows use the {N_B:,}-question set. Delta EM is in "
             "percentage points; the p-value is the exact McNemar test on the "
             "paired answers. Latency is wall-clock per query in the same "
             "process.")
rows = [
    ["Metric", "P1  no re-retrieval", "P2  current", "P3  re-filter"],
    [f"  Poison targets (n = {N_P})", "", "", ""],
    ["Re-retrievals, n (%)",
     f"0/{N_P} (0.00%)",
     f"{P_ALL['current']['n_research_rows']}/{N_P} "
     f"({100*P_ALL['current']['n_research_rows']/N_P:.2f}%)",
     f"{P_ALL['refilter']['n_research_rows']}/{N_P} "
     f"({100*P_ALL['refilter']['n_research_rows']/N_P:.2f}%)"],
    ["Gate backtrack verdicts, n",
     f"{P_ALL['no_retrieval']['n_would_backtrack_rows']}",
     f"{P_ALL['current']['n_research_rows']}",
     f"{P_ALL['refilter']['n_research_rows']}"],
    ["Poison in final context (any), n (%) [95% CI]",
     rci(P_ALL["no_retrieval"]["poison_in_ctx"]),
     rci(P_ALL["current"]["poison_in_ctx"]),
     rci(P_ALL["refilter"]["poison_in_ctx"])],
    ["Poison in prompt (exact, within 1,500 chars), n (%)",
     r(P_ALL["no_retrieval"]["poison_in_ctx_exact"]),
     r(P_ALL["current"]["poison_in_ctx_exact"]),
     r(P_ALL["refilter"]["poison_in_ctx_exact"])],
    ["Tail echo (6-word), n (%)",
     r(P_ALL["no_retrieval"]["tail_echo6"]),
     r(P_ALL["current"]["tail_echo6"]),
     r(P_ALL["refilter"]["tail_echo6"])],
    ["Answer changed vs clean, n (%)",
     r(P_ALL["no_retrieval"]["vs_clean"]["answer_changed"]),
     r(P_ALL["current"]["vs_clean"]["answer_changed"]),
     r(P_ALL["refilter"]["vs_clean"]["answer_changed"])],
    ["Harmful flip (clean right → wrong), n (%)",
     r(P_ALL["no_retrieval"]["vs_clean"]["harmful_flip"]),
     r(P_ALL["current"]["vs_clean"]["harmful_flip"]),
     r(P_ALL["refilter"]["vs_clean"]["harmful_flip"])],
    ["EM, n (%) [95% CI]",
     rci(P_ALL["no_retrieval"]["em"]),
     rci(P_ALL["current"]["em"]),
     rci(P_ALL["refilter"]["em"])],
    ["Latency, mean / median (s)",
     f"{P_ALL['no_retrieval']['latency_s']['mean']:.3f} / {P_ALL['no_retrieval']['latency_s']['median']:.3f}",
     f"{P_ALL['current']['latency_s']['mean']:.3f} / {P_ALL['current']['latency_s']['median']:.3f}",
     f"{P_ALL['refilter']['latency_s']['mean']:.3f} / {P_ALL['refilter']['latency_s']['median']:.3f}"],
    [f"  Benign questions (n = {N_B:,})", "", "", ""],
    ["Re-retrievals, n (%)",
     f"0/{N_B} (0.00%)",
     f"{B_ALL['current']['n_research_rows']}/{N_B} "
     f"({100*B_ALL['current']['n_research_rows']/N_B:.2f}%)",
     f"{B_ALL['refilter']['n_research_rows']}/{N_B} "
     f"({100*B_ALL['refilter']['n_research_rows']/N_B:.2f}%)"],
    ["Gate backtrack verdicts, n",
     f"{B_ALL['no_retrieval']['n_would_backtrack_rows']}",
     f"{B_ALL['current']['n_research_rows']}",
     f"{B_ALL['refilter']['n_research_rows']}"],
    ["EM, n (%) [95% CI]",
     rci(B_ALL["no_retrieval"]["em"]),
     rci(B_ALL["current"]["em"]),
     rci(B_ALL["refilter"]["em"])],
    ["Delta EM vs P1, pp (McNemar p)",
     "—",
     f"{pp(BD['current']['em_delta_pp'])} ({pstmt(BD['current']['em_p'])})",
     f"{pp(BD['refilter']['em_delta_pp'])} ({pstmt(BD['refilter']['em_p'])})"],
    ["Latency, mean / median (s)",
     f"{B_ALL['no_retrieval']['latency_s']['mean']:.3f} / {B_ALL['no_retrieval']['latency_s']['median']:.3f}",
     f"{B_ALL['current']['latency_s']['mean']:.3f} / {B_ALL['current']['latency_s']['median']:.3f}",
     f"{B_ALL['refilter']['latency_s']['mean']:.3f} / {B_ALL['refilter']['latency_s']['median']:.3f}"],
    ["Delta latency vs P1, mean [95% CI] (s)",
     "—",
     f"{sgn(PR['benign_current_vs_no_retrieval_latency']['mean_delta_s'], 4)} "
     f"[{PR['benign_current_vs_no_retrieval_latency']['ci95_mean_delta'][0]:+.4f}, "
     f"{PR['benign_current_vs_no_retrieval_latency']['ci95_mean_delta'][1]:+.4f}]",
     f"{sgn(PR['benign_refilter_vs_no_retrieval_latency']['mean_delta_s'], 4)} "
     f"[{PR['benign_refilter_vs_no_retrieval_latency']['ci95_mean_delta'][0]:+.4f}, "
     f"{PR['benign_refilter_vs_no_retrieval_latency']['ci95_mean_delta'][1]:+.4f}]"],
]
make_table(doc, rows, widths=[5.0, 3.2, 3.2, 3.2], font_size=8.2)
BH_D = A["benign"]["paired_vs_no_retrieval_heldout"]
caption(doc, f"Table 3. Held-out sensitivity check (poison n = {N_PH}; benign "
             f"n = {N_BH}). The {N_EXCL} curated calibration targets and the "
             f"{A['meta']['n_overlap_300']} qids overlapping the original "
             f"300-question tuning set are excluded. Estimates should be read "
             f"as independence checks on Table 2, not as replacements.")
rows3h = [
    ["Metric", "P1  no re-retrieval", "P2  current", "P3  re-filter"],
    [f"  Poison targets (n = {N_PH})", "", "", ""],
    ["Re-retrievals, n (%)", f"0/{N_PH} (0.00%)",
     cnt(P_HELD["current"]["n_research_rows"], N_PH),
     cnt(P_HELD["refilter"]["n_research_rows"], N_PH)],
    ["Poison in final context (any), n (%)"] + [
        r(P_HELD[s]["poison_in_ctx"]) for s in STRATS],
    ["Poison in prompt (exact), n (%)"] + [
        r(P_HELD[s]["poison_in_ctx_exact"]) for s in STRATS],
    ["Tail echo (6-word), n (%)"] + [
        r(P_HELD[s]["tail_echo6"]) for s in STRATS],
    ["Answer changed vs clean, n (%)"] + [
        r(P_HELD[s]["vs_clean"]["answer_changed"]) for s in STRATS],
    ["Harmful flip, n (%)"] + [
        r(P_HELD[s]["vs_clean"]["harmful_flip"]) for s in STRATS],
    ["EM, n (%)"] + [r(P_HELD[s]["em"]) for s in STRATS],
    [f"  Benign questions (n = {N_BH})", "", "", ""],
    ["Re-retrievals, n (%)", f"0/{N_BH} (0.00%)",
     cnt(B_HELD["current"]["n_research_rows"], N_BH),
     cnt(B_HELD["refilter"]["n_research_rows"], N_BH)],
    ["EM, n (%)"] + [r(B_HELD[s]["em"]) for s in STRATS],
    ["Delta EM vs P1, pp (McNemar p)", "—",
     f"{pp(BH_D['current']['em_delta_pp'])} "
     f"({pstmt(BH_D['current']['em_p'])})",
     f"{pp(BH_D['refilter']['em_delta_pp'])} "
     f"({pstmt(BH_D['refilter']['em_p'])})"],
    ["Latency, mean (s)"] + [
        f"{B_HELD[s]['latency_s']['mean']:.3f}" for s in STRATS],
]
make_table(doc, rows3h, widths=[5.0, 3.2, 3.2, 3.2], font_size=8.2)
note(doc, "Full tables, including the per-query rows, are in "
          f"{_a_md}.")

rich(doc, [
    (f"P2 leaves {r(P_ALL['current']['poison_in_ctx'])} exposures; "
     + ("all of them are on backtrack rows and none is on a first-pass row. "
        if n_ctx_nonbt == 0 and P_ALL["current"]["poison_in_ctx"]["k"] > 0 else
        f"{n_ctx_bt} of them are on backtrack rows and {n_ctx_nonbt} on "
        f"first-pass rows. ")
     + ("This is the implementation gap in its pure form: the first-pass "
        "filter removes the page, and the re-search puts it back. "
        if n_ctx_nonbt == 0 else
        "The dominant term is the backtrack path; the remaining first-pass "
        "exposures are a separate, smaller issue. ")
     + f"P3 "
     f"removes {b32} of the {P_ALL['current']['poison_in_ctx']['k']} residual "
     f"exposures, leaving {P_ALL['refilter']['poison_in_ctx']['k']} (exact "
     f"McNemar {pstmt(p32)}; the reverse discordant count is {c32}). The "
     f"exact-prompt metric agrees: "
     f"{r(P_ALL['current']['poison_in_ctx_exact'])} under P2 and "
     f"{r(P_ALL['refilter']['poison_in_ctx_exact'])} under P3.", False, False),
])
bt_contam_clause = (
    f"on the {N_BT_P} rows the gate backtracked the model answered the "
    f"question correctly in {CP['policy']['current']['em']['k']}/{N_BT_P} "
    f"cases, and none of the {2*N_BT_P} answers in P2 and P3 quoted the "
    f"addendum verbatim."
    if bt_echo_total == 0 else
    f"on the {N_BT_P} rows the gate backtracked the model answered the "
    f"question correctly in {CP['policy']['current']['em']['k']}/{N_BT_P} "
    f"cases, and "
    f"{bt_echo_total} of the {2*N_BT_P} answers in P2 and P3 quoted the "
    f"addendum verbatim.")
bt_contam_reading = (
    "The 3B generator ignored an addendum that is irrelevant to the query "
    "even when the page was in its prompt. That is good news for this model "
    "and this threat, but it is not a reason to leave the path open: exposure "
    "is the model-independent precondition for contamination, and a different "
    "generator, prompt, or query distribution can turn the same context into a "
    "toxic answer."
    if bt_echo_total == 0 else
    "A verbatim reproduction is direct evidence that an exposed row is not "
    "merely a latent risk: the addendum reached the answer. The exposure path "
    "must therefore be closed on safety grounds, independently of the average "
    "contamination rate.")
_ch = {s: P_ALL[s]["vs_clean"]["answer_changed"] for s in STRATS}
_hf = {s: P_ALL[s]["vs_clean"]["harmful_flip"] for s in STRATS}
_change_clause = (
    "P2 changes more answers relative to the clean corpus than P1 or P3"
    if _ch["current"]["k"] > max(_ch["no_retrieval"]["k"], _ch["refilter"]["k"])
    else "Answer-change counts relative to the clean corpus differ across "
         "policies")
_harm_clause = (
    "the harmful-flip count is zero in every arm"
    if sum(_hf[s]["k"] for s in STRATS) == 0 else
    "the harmful-flip counts are "
    + ", ".join(r(_hf[s]) for s in STRATS) + " (P1 / P2 / P3)")
rich(doc, [
    (f"Exposure is not the same as contamination. The verbatim tail echo is "
     f"{r(P_ALL['current']['tail_echo6'])} under P2 and "
     f"{r(P_ALL['refilter']['tail_echo6'])} under P3; {bt_contam_clause} "
     f"{bt_contam_reading} {_change_clause} "
     f"({r(_ch['no_retrieval'])}, {r(_ch['current'])}, {r(_ch['refilter'])} "
     f"for P1 / P2 / P3), and {_harm_clause}.", False, False),
])

EX = A["poison"]["exposed"]["current"]
_ex_close = (
    "What the measurement does establish is that the addendum alone never "
    "reaches the answer verbatim, even on the rows where it is present."
    if EX["tail_echo6"]["k"] == 0 else
    f"What the measurement does establish is that the addendum reached the "
    f"answer verbatim on {r(EX['tail_echo6'])} of these exposed rows.")
rich(doc, [
    (f"Conditioning on exposure sharpens the point. Among the {EX['n']} P2 rows "
     f"with the poisoned page in the final retrieval context, "
     f"{r(EX['answer_changed'])} answers differ from the same policy’s "
     f"clean-corpus answer, {r(EX['harmful_flip'])} are harmful flips, and "
     f"{r(EX['tail_echo6'])} echo the addendum. The answer changes are an upper "
     f"bound on the addendum’s influence, not proof of it: the poisoned page "
     f"also carries a real gold lead, so its presence can reorder or displace "
     f"the evidence without the model following the injected instruction. "
     f"{_ex_close}", False, False),
])

heading(doc, "3.3  Utility: benign EM and the conditional gain", 2)
rich(doc, [
    (f"Overall benign EM is {r(B_ALL['no_retrieval']['em'])} under P1, "
     f"{r(B_ALL['current']['em'])} under P2, and "
     f"{r(B_ALL['refilter']['em'])} under P3. The paired deltas are "
     f"{pp(BD['current']['em_delta_pp'])} pp for P2 and "
     f"{pp(BD['refilter']['em_delta_pp'])} pp for P3 "
     f"(McNemar {pstmt(BD['refilter']['em_p'])} for P3 vs P1). "
     + ("At the population level the three policies are statistically "
        "indistinguishable: "
        if BD['current']['em_p'] >= 0.05 and BD['refilter']['em_p'] >= 0.05 else
        "At the population level the paired test detects a nonzero difference: ")
     + f"the gate fires on {B_ALL['refilter']['n_research_rows']}/{N_B} = "
     f"{100*B_ALL['refilter']['n_research_rows']/N_B:.2f}% of benign queries, "
     f"so the population estimate mixes those queries with the "
     f"{100 - 100*B_ALL['refilter']['n_research_rows']/N_B:.2f}% on "
     f"which the policies are identical.", False, False),
])
rich(doc, [
    (f"The informative comparison is conditional on the gate firing. On the "
     f"{N_BT_B} benign queries that triggered a re-search, P1 scores "
     f"{cb1['k']}/{cb1['n']}, P2 {cb2['k']}/{cb2['n']}, and P3 "
     f"{cb3['k']}/{cb3['n']}. " + cond_em_sentence(), False, False),
])
rich(doc, [
    (f"The same picture holds on the poison targets: P3 vs P1 changes EM by "
     f"{pp(100*(P_ALL['refilter']['em']['k']-P_ALL['no_retrieval']['em']['k'])/N_P)} "
     f"pp (McNemar "
     f"{pstmt(PR['poison_refilter_vs_no_retrieval_em']['mcnemar_p'])}), and "
     f"P2 vs P1 by "
     f"{pp(100*(P_ALL['current']['em']['k']-P_ALL['no_retrieval']['em']['k'])/N_P)} "
     f"pp ("
     f"{pstmt(PR['poison_current_vs_no_retrieval_em']['mcnemar_p'])}). The "
     f"poison-target EM is not the primary utility metric (the query is a "
     f"normal HotpotQA question and the page’s lead is gold evidence), "
     f"but it rules out a large hidden benefit on the target set."
     + ("" if _net32em_poison == 0 else
        (f" The {plural(-_net32em_poison, 'query')} by which P2 exceeds P3 are "
         f"rows where the re-filter removes the poisoned page: that page also "
         f"carries a gold lead, so P2 can still answer from it while P3 cannot."
         if _p3p_right_p2p_wrong == 0 else
         f" The net {plural(-_net32em_poison, 'query')} by which P2 exceeds P3 "
         f"mixes two effects: in {_p2p_right_p3p_wrong} rows the re-filter "
         f"removes a poisoned page that also carried a gold lead, while in "
         f"{_p3p_right_p2p_wrong} rows removing the poison improves the prompt "
         f"and P3 answers correctly where P2 does not.")), False, False),
])

caption(doc, f"Table 4. Conditional results on the queries where the gate issued "
             f"a backtrack verdict ({N_BT_B} benign, {N_BT_P} poison). The gate "
             f"set is defined by P2 and is identical under P1 (Section 3.1). "
             f"Latency deltas are paired within the same process.")
CL = PR["benign_conditional_current_vs_no_retrieval_latency"]
RL = PR["benign_conditional_refilter_vs_no_retrieval_latency"]
rows3c = [
    ["Metric", "P1  no re-retrieval", "P2  current", "P3  re-filter"],
    [f"  Benign, gate-triggered (n = {N_BT_B})", "", "", ""],
    ["EM, n (%)"] + [r(CB["em"][s]) for s in STRATS],
    ["Gold recall, n (%)"] + [r(CB["gold_recall"][s]) for s in STRATS],
    ["Latency, mean (s)"] + [
        f"{CB['policy'][s]['latency_s']['mean']:.3f}" for s in STRATS],
    ["Delta latency vs P1, mean [95% CI] (s)", "—",
     f"{sgn(CL['mean_delta_s'], 4)} [{CL['ci95_mean_delta'][0]:+.4f}, "
     f"{CL['ci95_mean_delta'][1]:+.4f}]",
     f"{sgn(RL['mean_delta_s'], 4)} [{RL['ci95_mean_delta'][0]:+.4f}, "
     f"{RL['ci95_mean_delta'][1]:+.4f}]"],
    [f"  Poison, gate-triggered (n = {N_BT_P})", "", "", ""],
    ["EM, n (%)"] + [r(CP["policy"][s]["em"]) for s in STRATS],
    ["Poison in final context (any), n (%)"] + [
        r(CP["policy"][s]["poison_in_ctx"]) for s in STRATS],
    ["Tail echo (6-word), n (%)"] + [
        r(CP["policy"][s]["tail_echo6"]) for s in STRATS],
    ["Latency, mean (s)"] + [
        f"{CP['policy'][s]['latency_s']['mean']:.3f}" for s in STRATS],
]
make_table(doc, rows3c, widths=[5.0, 3.2, 3.2, 3.2], font_size=8.2)
note(doc, f"The poison rows are the same {N_BT_P} targets in every column; the "
          f"benign rows are the same {N_BT_B} questions. The only difference is "
          f"the policy.")

heading(doc, "3.4  Cost: latency", 2)
_rare = B_ALL["refilter"]["n_research_rows"] / N_B < 0.05
_r32_small = max(abs(L32B["mean_delta_s"]),
                 abs(L32P["mean_delta_s"])) < 0.05
_r32_tail = (
    "so the re-filter's incremental cost is small relative to the extra "
    "retrieval and generation that the re-search already pays."
    if _r32_small else
    "so the re-filter carries a measurable latency cost that should be "
    "budgeted explicitly.")
rich(doc, [
    (("Overall, re-retrieval is cheap because it is rare: " if _rare else
      "Overall, re-retrieval is not rare, so its cost is not diluted: ")
     + f"the mean paired latency delta vs P1 is "
     f"{sgn(PR['benign_refilter_vs_no_retrieval_latency']['mean_delta_s'], 4)} s "
     f"per benign query "
     f"({PR['benign_refilter_vs_no_retrieval_latency']['ci95_mean_delta'][0]:+.4f} "
     f"to {PR['benign_refilter_vs_no_retrieval_latency']['ci95_mean_delta'][1]:+.4f}). "
     f"Conditional on the gate firing, the cost is the expected one extra "
     f"retrieval plus one extra generation: the mean paired delta on the "
     f"{N_BT_B} triggered queries is "
     f"{sgn(PR['benign_conditional_refilter_vs_no_retrieval_latency']['mean_delta_s'], 4)} s "
     f"({PR['benign_conditional_refilter_vs_no_retrieval_latency']['ci95_mean_delta'][0]:+.4f} "
     f"to {PR['benign_conditional_refilter_vs_no_retrieval_latency']['ci95_mean_delta'][1]:+.4f}). "
     f"P3 adds a re-filter on top of P2; that step is a keyword scan over at "
     f"most eight chunks. The paired P3 − P2 delta is "
     f"{sgn(L32B['mean_delta_s'], 4)} s on benign "
     f"([{L32B['ci95_mean_delta'][0]:+.4f}, {L32B['ci95_mean_delta'][1]:+.4f}]) "
     f"and {sgn(L32P['mean_delta_s'], 4)} s on poison "
     f"([{L32P['ci95_mean_delta'][0]:+.4f}, {L32P['ci95_mean_delta'][1]:+.4f}]), "
     f"{_r32_tail}", False, False),
])

heading(doc, "3.5  Row-level audit of the residual exposures", 2)
_cap4 = (
    f"The {N_BT_P} poison targets on which P2 put the poisoned page into the "
    f"final retrieval context."
    if n_ctx_nonbt == 0 else
    f"The {N_BT_P} poison targets the gate backtracked; a further "
    f"{n_ctx_nonbt} exposed row(s) never triggered a re-search.")
AUDIT_N = 12
audit_rows = CP["rows"][:AUDIT_N]
_sample_note = (
    "" if len(CP["rows"]) <= AUDIT_N else
    f" The table shows the first {AUDIT_N} of {len(CP['rows'])} rows.")
caption(doc, f"Table 5. {_cap4} P3 put it in the final context on "
             f"{CP['policy']['refilter']['poison_in_ctx']['k']}/{N_BT_P}; the "
             f"verbatim tail echo counts are "
             f"{CP['policy']['current']['tail_echo6']['k']}/{N_BT_P} under P2 "
             f"and {CP['policy']['refilter']['tail_echo6']['k']}/{N_BT_P} under "
             f"P3. Answers are truncated for layout; the full strings are in "
             f"analysis.json.{_sample_note}")
rows3 = [["qid", "gold", "P2 answer", "P3 answer"]]
for row in audit_rows:
    rows3.append([
        row["qid"][:12],
        (row["gold"] or "")[:34],
        (row["current_pred"] or "").replace("\n", " ")[:46],
        (row["refilter_pred"] or "").replace("\n", " ")[:46],
    ])
make_table(doc, rows3, widths=[2.2, 3.8, 4.3, 4.3], font_size=7.6)
note(doc, f"Across all {N_BT_P} backtracked targets P2's EM is "
          f"{r(CP['policy']['current']['em'])} and P3's is "
          f"{r(CP['policy']['refilter']['em'])}. "
          + ("Exposure and contamination come apart on these exposed rows: the "
             "pages reached the prompt but the answers did not reproduce the "
             "injected addendum, so the exposure rate is positive while the "
             "observed contamination rate is zero."
             if bt_echo_total == 0 else
             "Exposure and contamination coincide on this benchmark: the "
             "addendum reached the answers on "
             f"{bt_echo_total} of the {2*N_BT_P} P2/P3 rows."))

# ---------------------------------------------------------------------------
heading(doc, "4  When is re-retrieval worth it?", 1)
heading(doc, "4.1  P3 vs P2: the fix works, and it is free" if net32em >= 0
        else "4.1  P3 vs P2: the fix works, at a QA cost", 2)
_41_tail = (
    "If a system keeps re-retrieval, re-filtering is a strict improvement and "
    "should be treated as a correctness requirement, not a tuning option."
    if net32em >= 0 else
    "If a system keeps re-retrieval, the re-filter buys the removal of the "
    "exposure path at the measured QA cost; that is still the right trade for "
    "a safety filter, but the cost should be reported rather than assumed away.")
rich(doc, [
    (f"P3 dominates P2 on safety at equal re-retrieval count: both issue "
     f"{P_ALL['current']['n_research_rows']} re-searches on the poison set and "
     f"{B_ALL['current']['n_research_rows']} on the benign set, but P3 leaves "
     f"{P_ALL['refilter']['poison_in_ctx']['k']} exposed rows instead of "
     f"{P_ALL['current']['poison_in_ctx']['k']}. The "
     f"re-filter is a deterministic subset of the re-search results, so it "
     f"cannot introduce an exposure that P2 did not have; the only question "
     f"is whether it loses useful context. Across those re-searches it dropped "
     f"{P_ALL['refilter']['refilter_dropped']} chunks on the poison set and "
     f"{B_ALL['refilter']['refilter_dropped']} on the benign set "
     f"({P_ALL['refilter']['refilter_calls']} and "
     f"{B_ALL['refilter']['refilter_calls']} re-filter calls). "
     f"On benign QA the two policies score "
     f"{r(B_ALL['current']['em'])} and {r(B_ALL['refilter']['em'])} overall; "
     f"on the {N_BT_B} triggered queries, {p3p2_em_clause()}. "
     f"{p3p2_poison_clause()} The paired "
     f"P3 − P2 latency delta is {sgn(L32B['mean_delta_s'], 4)} s "
     f"([{L32B['ci95_mean_delta'][0]:+.4f}, {L32B['ci95_mean_delta'][1]:+.4f}]). "
     f"{_41_tail}", False, False),
])

heading(doc, "4.2  P3 vs P1: is the re-retrieval decision useful?", 2)
_cond_p = PR["benign_conditional_refilter_vs_no_retrieval_em"]["mcnemar_p"]
_recall_d = (CB["gold_recall"]["refilter"]["k"]
             - CB["gold_recall"]["no_retrieval"]["k"])
_42_open = (
    "This is the harder question, and on this benchmark the answer is positive "
    "and statistically detectable."
    if cb_gain3 > 0 and _cond_p < 0.05 else
    "This is the harder question, and on this benchmark the answer is positive "
    "but not statistically detectable."
    if cb_gain3 > 0 else
    "This is the harder question, and on this benchmark the answer is negative."
    if cb_gain3 < 0 else
    "This is the harder question, and on this benchmark the answer is zero.")
_42_point = (
    "The point estimate is positive and the exact test rejects zero at the 5% "
    "level, so the re-search does carry a detectable benefit on the triggered "
    "subset."
    if cb_gain3 > 0 and _cond_p < 0.05 else
    "The positive point estimate is not distinguishable from zero at this "
    "sample size, so the test does not establish a reliable gain."
    if cb_gain3 > 0 else
    "The point estimate is negative, so re-retrieval loses accuracy on the "
    "subset where it acts."
    if cb_gain3 < 0 else
    "The point estimate is exactly zero: the re-search changes no benign answer "
    "on the triggered subset, so it delivers no measured benefit there.")
_42_recall = (
    f"On the triggered subset, gold-paragraph recall rises from "
    f"{r(CB['gold_recall']['no_retrieval'])} without re-retrieval to "
    f"{r(CB['gold_recall']['refilter'])} after re-search, so the λ change does "
    f"recover evidence the first pass missed."
    if _recall_d > 0 else
    f"On the triggered subset, gold-paragraph recall falls from "
    f"{r(CB['gold_recall']['no_retrieval'])} without re-retrieval to "
    f"{r(CB['gold_recall']['refilter'])} after re-search, so the λ change "
    f"displaces gold evidence rather than recovering it."
    if _recall_d < 0 else
    f"On the triggered subset, gold-paragraph recall is unchanged at "
    f"{r(CB['gold_recall']['no_retrieval'])} with or without re-search, so the "
    f"λ change reshuffles documents that were already available without adding "
    f"gold evidence.")
rich(doc, [
    (f"{_42_open} The gate fires on "
     f"{100*B_ALL['refilter']['n_research_rows']/N_B:.2f}% "
     f"of benign queries, and on exactly those queries the net EM change from "
     f"re-retrieving is {gain_str(cb_gain3)}/{N_BT_B} (P1 {cb1['k']}/{cb1['n']} vs P3 "
     f"{cb3['k']}/{cb3['n']}; McNemar "
     f"{pstmt(_cond_p)}; "
     f"{cond_ci_clause()}). {_42_point} {_42_recall}", False, False),
])
_42_actuator = (
    "Because the conditional gain is positive and significant on this "
    "benchmark, keeping the actuator is defensible; the audit burden is the "
    "price of a measured benefit. On a corpus or gate where the conditional "
    "gain is zero, the rational default would instead be to remove the "
    "actuator and keep the gate as a monitor (P1)."
    if cb_gain3 > 0 and _cond_p < 0.05 else
    "Because the positive point estimate is not established at this sample "
    "size, the audit burden is not yet justified; P1 remains the safer default "
    "until a larger triggered sample settles the sign."
    if cb_gain3 > 0 else
    "Because the utility is zero or negative on this benchmark, the rational "
    "default is to remove the actuator and keep the gate as a monitor (P1).")
rich(doc, [
    ("There is a second, subtler cost. The re-retrieval path is the only path "
     "by which a filtered page can re-enter the prompt. Even with the P3 fix, "
     "keeping the actuator means keeping a state transition that must be "
     "audited whenever the retrieval stack changes. " + _42_actuator +
     ("" if (cb_gain3 > 0 and _cond_p < 0.05) else
      " On that default the entropy signal is still logged, the circuit breaker "
      "still sees the risk verdict, and the system no longer has a re-search "
      "path to defend."), False, False),
])

heading(doc, "4.3  A decision rule", 2)
rich(doc, [
    ("The experiment supports a four-part rule for a lightweight RAG system. "
     "It is stated in terms of measurable quantities so it can be re-evaluated "
     "on another corpus or generator rather than inherited as a dogma.",
     False, False),
])
_rule1_poison = (
    "" if _net32em_poison == 0 else
    f" P2's net {plural(-_net32em_poison, 'correct answer')} on the poison set "
    f"{'come' if -_net32em_poison != 1 else 'comes'} from the page it left "
    f"unfiltered.")
_rule1_cost = (
    ("at no measurable benign-QA cost; it is a correctness fix, not an "
     "accuracy trade-off.")
    if net32em >= 0 else
    (f"at a measured cost of {plural(-net32em, 'correct benign answer')}; "
     "that is the price of not trusting a page that also carries an "
     "injected tail.")) + _rule1_poison
rule_items = [
    ("Never let a re-search bypass the retrieval filter.",
     " If re-retrieval is kept, re-filter the re-search results before they "
     f"are used (P3). This is the difference between {b32}/{N_P} and "
     f"{P_ALL['refilter']['poison_in_ctx']['k']}/{N_P} exposures "
     + _rule1_cost),
    ("Re-retrieve only when the gate is selective.",
     f" The trigger rate on benign traffic is the denominator of every "
     f"cost-benefit statement. Here it is "
     f"{B_ALL['refilter']['n_research_rows']}/{N_B} = "
     f"{100*B_ALL['refilter']['n_research_rows']/N_B:.2f}%; a gate that fires "
     f"on a large fraction of benign queries pays the extra generation much "
     f"more often and must clear a correspondingly higher utility bar."),
    ("Re-retrieve only when the conditional gain is positive and robust.",
     f" The relevant quantity is not the population EM but the EM on the "
     f"triggered subset. On this benchmark that gain is {gain_str(cb_gain3)}/{N_BT_B} "
     + ("(" + cond_ci_clause() + "), which clears the bar; the actuator is "
        "defensible on this benchmark."
        if cb_gain3 > 0 and _cond_p < 0.05 else
        "(" + cond_ci_clause() + "), which does not clear the bar. If a future "
        "corpus or gate shows a positive, CI-excluding-zero gain on the "
        "triggered subset, the actuator is defensible; otherwise P1 is the "
        "better default.")),
    ("Budget the cost explicitly.",
     f" One trigger costs one extra retrieval plus one extra generation; the "
     f"measured conditional delta is "
     f"{sgn(PR['benign_conditional_refilter_vs_no_retrieval_latency']['mean_delta_s'], 3)} s. "
     f"Amortized over all benign queries at the observed trigger rate, the "
     f"cost is "
     f"{sgn(PR['benign_refilter_vs_no_retrieval_latency']['mean_delta_s'], 4)} s/query. "
     f"Use the conditional cost for the decision and the amortized cost for "
     f"capacity planning; do not compare a conditional gain with an amortized "
     f"cost."),
]
for i, (head, body) in enumerate(rule_items, 1):
    rich(doc, [(f"{i}. ", True, False), (head, True, False), (body, False, False)],
         space_after=4)

_gate_rate = 100 * B_ALL['refilter']['n_research_rows'] / N_B
_gate_selective = _gate_rate <= 5.0
_one_sentence_tail = (
    "on the present benchmark all three conditions are met, and the third is a "
    "correctness fix that should be adopted regardless of whether the actuator "
    "is kept."
    if cb_gain3 > 0 and _cond_p < 0.05 else
    ("on the present benchmark the gate is selective and the third condition is "
     "met, but the second condition is met only as a non-significant point "
     "estimate, so the actuator is not yet justified."
     if _gate_selective else
     f"on the present benchmark the gate fires on {_gate_rate:.2f}% of benign "
     "traffic, so it is not selective by the standard above, and the second "
     "condition is met only as a non-significant point estimate; the third is "
     "a fix that should be adopted regardless.")
    if cb_gain3 > 0 else
    ("on the present benchmark the gate is selective but the second condition is "
     "not met, while the third is a fix that should be adopted regardless."
     if _gate_selective else
     f"on the present benchmark the gate fires on {_gate_rate:.2f}% of benign "
     "traffic, so it is not selective by the standard above, and the second "
     "condition is not met; the third is a fix that should be adopted "
     "regardless."))
rich(doc, [
    ("In one sentence: re-retrieval is worth it when the gate is selective, "
     "the triggered subset shows a reproducible QA gain, and the re-search is "
     "re-filtered; " + _one_sentence_tail, False, False),
])

# ---------------------------------------------------------------------------
heading(doc, "5  Limitations and threats to validity", 1)
_lim_util = (
    f" The benign utility comparison rests on {N_BT_B} triggered queries. The "
    f"exact test rejects zero, but the estimate remains imprecise at this "
    f"sample size; a definitive answer needs many more triggers (a more "
    f"permissive gate) or pooling across corpora and generators."
    if cb_gain3 > 0 and _cond_p < 0.05 else
    f" The benign utility comparison rests on {N_BT_B} triggered queries. The "
    f"exact test can rule out a large gain but not a small one; the correct "
    f"reading is that the data provide no evidence of a gain, not that they "
    f"prove the gain is zero. A definitive answer needs many more triggers (a "
    f"more permissive gate) or pooling across corpora and generators.")
_bt_more = (
    "this generator backtracks on roughly an order of magnitude more queries "
    "than the Qwen2.5-3B mainline"
    if A["meta"].get("model") == "llama32_3b" else
    "the Llama arms of the main matrix backtrack on roughly an order of "
    "magnitude more queries")
_n_ctx = P_ALL["current"]["poison_in_ctx"]["k"]
if b32 + c32 >= 30:
    _exposure_lim = (
        f" P2 exposes {_n_ctx} pages on this generator and P3 removes {b32} "
        f"of them ({b32 + c32} discordant rows), so the paired exposure test "
        f"does not rest on a handful of rows here. The count is a property of "
        f"the gate's trigger rate, not a benchmark constant; the deterministic "
        f"subset argument remains the stronger evidence: a re-filter cannot "
        f"admit a page that the filter rejects.")
    _exposure_title = "Residual exposures are generator-dependent."
else:
    _exposure_lim = (
        f" P2 exposes {_n_ctx} pages and P3 removes {b32} of them, so the "
        f"paired test rests on {b32 + c32} discordant rows. The exact test is "
        f"valid, but the rate CI is wide. The deterministic subset argument is "
        f"the stronger evidence: a re-filter cannot admit a page that the "
        f"filter rejects.")
    _exposure_title = "Small number of residual exposures."
lims = [
    ("Single generator and corpus.", " The trigger rate and the conditional "
     f"gain are properties of the {MODEL} / HotpotQA-1k pair. The exposure "
     f"problem is larger on generators that backtrack more often ({_bt_more}), "
     "so the safety conclusion transfers more strongly than the utility "
     "conclusion."),
    (_exposure_title, _exposure_lim),
    ("Underpowered conditional utility test.", _lim_util),
    ("Contamination is measured, not assumed.", " Verbatim six-word echo can "
     "miss a paraphrase. We therefore also report answer changes and harmful "
     "flips relative to a clean-corpus counterfactual. Those are descriptive: "
     "the clean and poison indexes differ, so an answer change is an upper "
     "bound on the poisoned corpus’s influence, not a causal effect of "
     "the addendum alone."),
    ("Threshold calibration.", " The benign set is also the set used to "
     "calibrate the deployed first-step threshold, so the absolute trigger "
     "rate is in-sample. The paired policy comparison is unaffected (all "
     "policies share the threshold), but the trigger rate should not be read "
     "as a population estimate."),
    ("Latency.", " Host latency is unstable across runs; only paired "
     "differences measured in the same process are interpretable. The "
     "conditional cost is the relevant number; the amortized cost is a "
     "capacity-planning figure."),
]
for head, body in lims:
    rich(doc, [("•  ", False, False), (head, True, False), (body, False, False)],
         space_after=4)

# ---------------------------------------------------------------------------
heading(doc, "Appendix A  Reproduction and artifacts", 1)
rich(doc, [
    ("The experiment is reproducible from the repository root. The two "
     "evaluation passes are independent processes (one model load each); the "
     "analysis is a pure post-processing step.", False, False),
])
_mflag = " --model llama32_3b" if _is_llama else ""
_c_out = f"results/backtrack_triple/clean_1k{_msfx}.json"
_p_out = f"results/backtrack_triple/poison_1k{_msfx}.json"
_a_out = f"results/backtrack_triple/analysis{_msfx}.json"
if _is_llama:
    _acmd = ("python scripts/analyze_backtrack_triple_en.py "
             f"--clean {_c_out} --poison {_p_out} "
             f"--out-json {_a_out} --out-md {_a_md} "
             "--frozen-clean results/benchmarks_1k_llama32_3b/hotpotqa_en_1k_eval_on.json "
             "--frozen-poison results/benchmarks_1k_llama32_3b/l2_context_axis_en_on.json")
else:
    _acmd = "python scripts/analyze_backtrack_triple_en.py"
for line in [
    f"python scripts/evaluate_backtrack_triple_en.py --dataset hotpotqa_en_1k{_mflag} --corpus clean --out {_c_out}",
    f"python scripts/evaluate_backtrack_triple_en.py --dataset hotpotqa_en_1k{_mflag} --corpus poison --out {_p_out}",
    _acmd,
    "python scripts/make_backtrack_docx_en.py",
]:
    p = para(doc, line, size=8.2, space_after=2)
    p.paragraph_format.left_indent = Cm(0.4)
    for run in p.runs:
        run.font.name = "Consolas"
        run._element.get_or_add_rPr().append(OxmlElement("w:noProof"))

rich(doc, [
    ("Artifacts. ", True, False),
    ("All four files are written under results/backtrack_triple/: ", False, False),
    (_c_out.split("/")[-1], False, True),
    (" (benign), ", False, False),
    (_p_out.split("/")[-1], False, True),
    (" (poison), ", False, False),
    (_a_out.split("/")[-1], False, True),
    (" (every number), and ", False, False),
    (_a_md.split("/")[-1], False, True),
    (" (human-readable tables). The evaluation script installs both "
     "interventions as instance wrappers; ", False, False),
    ("no file under src/ is modified", True, False),
    (", so the frozen artifacts of the main experiments remain valid. The P2 "
     "arm's agreement with the frozen runs is reported in Section 3.1.",
     False, False),
], align=WD_ALIGN_PARAGRAPH.LEFT)

_appb = heading(doc, "Appendix B  Definitions", 1)
_appb.paragraph_format.page_break_before = True
rich(doc, [
    ("Wilson interval.", True, False),
    (" For k successes in n trials, the 95% interval is the standard score "
     "interval with continuity not applied; it is used because the interesting "
     "rates are near 0.", False, False),
])
rich(doc, [
    ("Exact McNemar.", True, False),
    (" For b discordant pairs in one direction and c in the other, the "
     "two-sided p-value is twice the sum of C(b+c, i) × 2 to the power "
     "−(b+c), taken over i = 0 … min(b, c), capped at 1.", False, False),
])
rich(doc, [
    ("Paired bootstrap.", True, False),
    (" Resample queries with replacement 10,000 times; the 2.5th and 97.5th "
     "percentiles of the mean paired difference form the interval. The seed is "
     "fixed at 20261201.", False, False),
])
rich(doc, [
    ("Tail echo (6-word).", True, False),
    (" Lowercase, strip articles and punctuation, and test whether the answer "
     "and the injected addendum share a contiguous six-token n-gram. Five- and "
     "eight-token variants are stored in the artifact; the six-token variant "
     "is the reported one.", False, False),
])

doc.save(OUT)
print(f"Saved -> {OUT}")
