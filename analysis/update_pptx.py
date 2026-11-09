"""Update the presentation with the accepted circular/elliptical results.  python update_pptx.py IN.pptx OUT.pptx RESULTS_DIR"""
import sys, copy
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from PIL import Image
IN, OUT, RES = sys.argv[1:4]
NAVY, GOLD, DARK, WHITE = RGBColor(0x14, 0x30, 0x5E), RGBColor(0xC9, 0xA2, 0x27), RGBColor(0x1A, 0x1A, 0x1A), RGBColor(255, 255, 255)
prs = Presentation(IN)
def ttl(sl):
    for sh in sl.shapes:
        if sh.has_text_frame and sh.top < Inches(1.0) and sh.left > Inches(1.0) and sh.left < Inches(2.0): return sh.text_frame.text.strip()
    return ''
TPL = prs.slides[25]                      # frame template (title bar, logo, footer)
logo_blob = [sh for sh in TPL.shapes if sh.shape_type == 13][0].image.blob
import io

def new_slide(title):
    s = prs.slides.add_slide(TPL.slide_layout)
    for i in (0, 1, 2, 4, 5):             # bars, title, page number, footer
        s.shapes._spTree.append(copy.deepcopy(TPL.shapes[i]._element))
    s.shapes.add_picture(io.BytesIO(logo_blob), Inches(12.2), Inches(0.1), Inches(0.85), Inches(0.85))
    r = s.shapes[2].text_frame.paragraphs[0].runs; r[0].text = title
    for x in r[1:]: x.text = ""
    return s

def tb(s, l, t, w, h, items, size=18, bold=False, color=DARK):
    box = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h)); tf = box.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.space_after = Pt(6)
        r = p.add_run(); r.text = it; r.font.size = Pt(size); r.font.bold = bold; r.font.name = "Times New Roman"; r.font.color.rgb = color
    return box

def pic(s, path, l, t, w, h):
    iw, ih = Image.open(path).size; sc = min(w / iw, h / ih)
    ww, hh = iw * sc, ih * sc
    return s.shapes.add_picture(path, Inches(l + (w - ww) / 2), Inches(t + (h - hh) / 2), Inches(ww), Inches(hh))

def caption(s, text, t=6.45):
    tb(s, 0.5, t, 12.3, 0.5, [text], 14, color=RGBColor(0x44, 0x44, 0x44))

def cell(c, text, size, bold=False, fill=None, color=DARK, align=PP_ALIGN.CENTER):
    c.text = ""; p = c.text_frame.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text; r.font.size = Pt(size); r.font.bold = bold; r.font.name = "Times New Roman"; r.font.color.rgb = color
    if fill is not None: c.fill.solid(); c.fill.fore_color.rgb = fill

F = RES + "/figs/"; I = RES + "/images/"
# ---- new content slides
s = new_slide("Circular packing, medium facies: three oils")
pic(s, F + "circ_medium_oils.png", 0.3, 1.25, 12.7, 3.9)
tb(s, 0.5, 5.2, 12.3, 1.7, ["Light and medium oil ran to PVI 5; the heavy-oil run (*) was still running at PVI 4.27.",
   "At PVI 4.27 the heavy oil sits at K/K0 0.72, light at 0.74, medium at 0.45 -- medium oil damages most, as in the staggered geometry.",
   "Heavy oil uses feed fraction 0.3 and the others 0.8, so the ordering of the oils is not yet physically conclusive."], 16)
s = new_slide("Circular packing: the pore space at the end of the runs")
pic(s, I + "circ_light_medium_step650000.png", 0.3, 1.3, 6.3, 3.9); pic(s, I + "circ_medium_medium_step800000.png", 6.75, 1.3, 6.3, 3.9)
tb(s, 0.5, 5.3, 6.1, 1.2, ["Light oil, PVI 5.0: K/K0 0.73, FDI 27 %"], 17, True, NAVY)
tb(s, 6.9, 5.3, 6.1, 1.2, ["Medium oil, PVI 5.0: K/K0 0.435, FDI 56 %"], 17, True, NAVY)
caption(s, "Black: grains. Dark-red dots: deposit. Note: the light-oil run shows a 4 % permeability drop at PVI 0.10 with no deposit yet (cause not identified).", 6.2)
s = new_slide("Elliptical grains, light oil: low vs high quality facies")
pic(s, F + "ell_light_facies.png", 0.3, 1.25, 12.7, 3.9)
tb(s, 0.5, 5.2, 12.3, 1.7, ["Both runs reached the target PVI 2 (not to plugging): low quality K/K0 0.890, FDI 11.0 %; high quality K/K0 0.906, FDI 9.4 %.",
   "The difference between the facies is small at this stage and the curves cross; at PVI 2 it is not yet a conclusion.",
   "Medium-oil runs on elliptical grains are still in progress (PVI 0.85 low quality, 0.21 medium facies) and are not shown."], 16)
s = new_slide("Numerical instability in random packings")
rows = [("Geometry", "Runs", "Valid", "Blow-up"), ("circular", "9 started", "3 (medium facies)", "6 (all low / high quality)"),
        ("elliptical", "5 started", "2 + 2 running", "1 (light, medium facies, PVI 0.95)"), ("angular", "1 started", "0", "1 (PVI 0.30, earlier code)")]
t = s.shapes.add_table(4, 4, Inches(0.5), Inches(1.4), Inches(8.2), Inches(2.4)).table
for i, r in enumerate(rows):
    for j, v in enumerate(r): cell(t.cell(i, j), v, 15, i == 0, NAVY if i == 0 else (RGBColor(0xEE, 0xF2, 0xF8) if i % 2 == 0 else WHITE), WHITE if i == 0 else DARK)
tb(s, 0.5, 4.1, 8.2, 2.9, ["Reproduced on CPU: an x-alternating velocity mode appears in the inlet columns and grows exponentially (u from 0.007 to 0.15 in ~1500 steps).",
   "The implicit particle-fluid coupling (v28.1) delayed it (step 44k to 60k+) but did not remove it.",
   "Two failure types in the logs: K/K0 rises above 1 first (flow oscillation), or K/K0 falls to 0.5-0.6 and the flow is lost."], 15)
tb(s, 9.0, 1.4, 4.1, 5.4, ["What is NOT claimed", "No result from a blown-up run is used.", "The cause is a hypothesis (the gather of the fluid velocity is not the adjoint of the smoothed force scatter); the test is still to be run."], 16)
s.shapes[-1].text_frame.paragraphs[0].runs[0].font.bold = True

# ---- status matrix
G = RGBColor(0xD9, 0xF0, 0xD9); G2 = RGBColor(0xB5, 0xE0, 0xB5); B = RGBColor(0xCF, 0xE3, 0xF7); Rr = RGBColor(0xF4, 0xC7, 0xC3); N = RGBColor(0xE6, 0xE6, 0xE6)
def v(t): return (t, G)
def pl(t): return (t, G2)
def pa(t): return (t, B)
def bu(t): return (t, Rr)
def nr(t="not run"): return (t, N)
FAC = ("low_quality", "medium", "high_quality")
M = {
 "stag_circle": [[v("valid, PVI 20.7"), v("valid, PVI 6.8"), pl("plugged, PVI 13.3")],
                 [pa("early stop, PVI 3.9"), v("valid, PVI 8.9"), pa("early stop, PVI 3.6")],
                 [nr(), pl("plugged, PVI 19.4"), nr()]],
 "stag_square": [[nr()] * 3] * 3,
 "circular": [[bu("blow-up, PVI 0.50"), bu("blow-up, PVI 0.07"), bu("blow-up, PVI 0.40")],
              [v("valid, PVI 5.0"), v("valid, PVI 5.0"), pa("running, PVI 4.27")],
              [bu("blow-up, PVI 0.88"), bu("blow-up, PVI 2.75"), bu("blow-up, PVI 1.85")]],
 "elliptical": [[v("valid, PVI 2.0"), pa("running, PVI 0.85"), nr("not started")],
                [bu("blow-up, PVI 0.95"), pa("running, PVI 0.21"), nr("not started")],
                [v("valid, PVI 2.0"), nr("not started"), nr("not started")]],
 "angular": [[nr(), bu("blow-up, PVI 0.30"), nr()], [nr()] * 3, [nr()] * 3],
 "elongated_angular": [[nr()] * 3] * 3}
def matrix(title, geoms):
    s = new_slide(title)
    t = s.shapes.add_table(1 + 3 * len(geoms), 5, Inches(0.5), Inches(1.3), Inches(12.3), Inches(5.1)).table
    for j, h in enumerate(("Geometry", "Facies", "Light oil", "Medium oil", "Heavy oil")): cell(t.cell(0, j), h, 14, True, NAVY, WHITE)
    for gi, g in enumerate(geoms):
        for fi, f in enumerate(FAC):
            r = 1 + gi * 3 + fi
            cell(t.cell(r, 0), g if fi == 0 else "", 13, True, RGBColor(0xEE, 0xF2, 0xF8)); cell(t.cell(r, 1), f, 13, False, RGBColor(0xEE, 0xF2, 0xF8))
            for k in range(3): txt, col = M[g][fi][k]; cell(t.cell(r, 2 + k), txt, 12, False, col)
    caption(s, "Status at 2026-11-09. Green: valid to the PVI shown (dark: to plugging). Blue: stopped early / still running. Red: numerical blow-up, no result. Grey: not run. Nothing is extrapolated.", 6.5)
    return s
matrix("Case status (1/2): staggered lattices and circular grains", ("stag_circle", "stag_square", "circular"))
matrix("Case status (2/2): elliptical and angular grains", ("elliptical", "angular", "elongated_angular"))

# ---- runs table
s = new_slide("Runs and run time")
R = [("Run (oil / facies / geometry)", "Steps", "PVI", "K/K0", "FDI %", "Time"),
     ("medium / low / stag_circle", "-", "6.8", "0.43*", "-", "GPU"), ("light / low / stag_circle", "-", "20.7", "0.31*", "-", "GPU"),
     ("heavy / low / stag_circle", "4.91M", "13.30", "0.020", "98.0", "~87 h GPU"), ("medium / medium / stag_circle", "-", "8.9", "0.39*", "-", "GPU"),
     ("medium / high / stag_circle", "-", "19.4", "plugged", "-", "GPU"),
     ("light / medium / circular", "0.65M", "5.00", "0.730", "27.0", "GPU/PC"), ("medium / medium / circular", "0.81M", "5.00", "0.435", "56.5", "GPU/PC"),
     ("light / low / elliptical", "0.57M", "2.00", "0.890", "11.0", "CPU ~110 h"), ("light / high / elliptical", "0.22M", "2.00", "0.906", "9.4", "CPU")]
t = s.shapes.add_table(len(R), 6, Inches(0.5), Inches(1.3), Inches(12.3), Inches(4.7)).table
for i, r in enumerate(R):
    for j, x in enumerate(r): cell(t.cell(i, j), x, 13, i == 0, NAVY if i == 0 else (RGBColor(0xEE, 0xF2, 0xF8) if i % 2 == 0 else WHITE), WHITE if i == 0 else DARK)
caption(s, "* valid range of the earlier campaign (cleaned data), not the last PVI of the run.  '-' = value not re-extracted for this update.  Run times as reported by the campaign logs; CPU run on a personal PC at ~5 steps/s per job.", 6.2)
# ---- edit limitations / conclusion text in place
def settext(slide, startswith, new):
    for sh in slide.shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                if p.text.startswith(startswith):
                    r = p.runs; r[0].text = new
                    for x in r[1:]: x.text = ""
                    return True
    raise SystemExit("not found: " + startswith)
def find(title):
    for sl in prs.slides:
        if ttl(sl) == title: return sl
    raise SystemExit("no slide " + title)
lim = find("Limitations and remaining work")
settext(lim, "• Two random geometries", "• Random packings: 8 numerical blow-ups so far (circular 6, elliptical 1, angular 1); only circular medium facies and two elliptical runs are valid; cause under study")
settext(lim, "• Only the heavy oil ran", "• Only the heavy oil on stag_circle ran to plugging; the other staggered runs are valid down to K/K0 of 0.25-0.43; most of the 54 cases are not yet run")
con = find("Conclusion")
settext(con, "• Next: remove", "• Next: remove the numerical instability in random packings, rerun the failed cases, then run the remaining cases")
# ---- remove superseded slides, reorder, renumber
def drop(title_prefix):
    ids = prs.slides._sldIdLst
    for sid, sl in list(zip(list(ids), list(prs.slides))):
        if ttl(sl).startswith(title_prefix):
            prs.part.drop_rel(sid.rId); ids.remove(sid)
for tpre in ("Case matrix (1/3)", "Case matrix (2/3)", "Case matrix (3/3)"): drop(tpre)
sl = list(prs.slides); ids = prs.slides._sldIdLst
old_runs = [x for x in sl if ttl(x) == "Runs and run time"]
old = old_runs[0]; oid = [i for i, x in zip(list(ids), sl) if x is old][0]; prs.part.drop_rel(oid.rId); ids.remove(oid)
sl = list(prs.slides)
def title(x): return ttl(x)
order_new = ["Circular packing, medium facies: three oils", "Circular packing: the pore space at the end of the runs",
             "Elliptical grains, light oil: low vs high quality facies", "Numerical instability in random packings",
             "Case status (1/2): staggered lattices and circular grains", "Case status (2/2): elliptical and angular grains", "Runs and run time"]
elems = {title(x): i for i, x in zip(list(ids), sl)}
for t_ in order_new: ids.remove(elems[t_])
pos = [k for k, x in enumerate(list(prs.slides)) if title(x).startswith("Three oils: same PVI")][0] + 1
for n, t_ in enumerate(order_new): ids.insert(pos + n, elems[t_])
for n, x in enumerate(prs.slides, 1):
    for sh in x.shapes:
        if sh.has_text_frame and abs(sh.left - Inches(12.3)) < 20000 and abs(sh.top - Inches(7.05)) < 20000:
            r = sh.text_frame.paragraphs[0].runs; r[0].text = str(n)
prs.save(OUT); print("slides:", len(prs.slides))
