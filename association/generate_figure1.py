#!/usr/bin/env python3
"""Regenerate the visible v35 Figure 1 as a standalone vector PDF.

The concept comes from make_concept_panel.py and the two data panels from
docs/figures/build_figure1_schedule_simulation_revised.py. Both are rendered
from the original inputs and combined as vector pages. No manuscript PDF is read.
"""
import argparse
import csv
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pypdf import PdfReader, PdfWriter, Transformation
from reportlab.lib.colors import HexColor, black, white
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from paths import REPO, audit_work


def schedule_simulation(study_run, target):
    TIMES = audit_work(study_run) / "reports/generated/STAGE3_TIME_VARIABLES.csv"
    SIM = (REPO / "reference" / "reports/publication_20261022/"
           "minimal_simulation_20261022/production_run_20261022/summary.csv")
    with TIMES.open(newline="") as f:
        time_rows = list(csv.DictReader(f))
    selected = []
    for r in time_rows:
        if r["scoring_included"] != "1":
            continue
        ds, cond = r["dataset"], r["condition"]
        if (ds == "WESAD" and cond in {"baseline", "stress"}) or (
            ds == "Non-EEG" and cond in {"relaxation", "cognitive_stress"}
        ):
            if ds == "Non-EEG" and cond == "relaxation" and r["block_id"] != "Relax_1":
                continue
            selected.append(r)

    support_specs = [
        ("WESAD", "baseline", "WESAD rest", 4, HexColor("#315f86")),
        ("WESAD", "stress", "WESAD stress", 3, HexColor("#bd6335")),
        ("Non-EEG", "relaxation", "Non-EEG R1", 2, HexColor("#315f86")),
        ("Non-EEG", "cognitive_stress", "Non-EEG stress", 1, HexColor("#bd6335")),
    ]
    supports = []
    for ds, cond, label, y, color in support_specs:
        vals = [float(r["normalized_session_midpoint"]) for r in selected
                if r["dataset"] == ds and r["condition"] == cond]
        supports.append((min(vals), max(vals), label, y, color, len(vals)))

    with SIM.open(newline="") as f:
        sim_rows = list(csv.DictReader(f))
    sim = {}
    for ds in ("WESAD", "Non-EEG"):
        for schedule in ("original", "partially_counterbalanced"):
            for generator in ("condition_only", "linear_time_only", "zero_signal"):
                for arm, key in (("actual_time_adjusted", "actual"), ("shuffled_time_adjusted", "shuffle")):
                    row = next(r for r in sim_rows if r["dataset"] == ds and r["schedule"] == schedule
                               and r["generator"] == generator and r["arm"] == arm)
                    sim[(ds, schedule, generator, key)] = (
                        float(row["mean_paired_change_BA"]), float(row["Monte_Carlo_SD_change_BA"])
                    )

    W, H = 252, 258
    font_dir = Path(matplotlib.get_data_path()) / "fonts/ttf"
    pdfmetrics.registerFont(TTFont("PlotSans", str(font_dir / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("PlotSans-Bold", str(font_dir / "DejaVuSans-Bold.ttf")))
    c = canvas.Canvas(target, pagesize=(W, H), pageCompression=1, initialFontName="PlotSans")
    c.setTitle("Selected session-time support and simulation results")
    blue = HexColor("#245780")
    orange = HexColor("#B4511F")
    gray = HexColor("#cccccc")
    def label(x, y, text, size=7, align="left", bold=False, color=black):
        c.setFillColor(color); c.setFont("PlotSans-Bold" if bold else "PlotSans", size)
        {"left":c.drawString,"right":c.drawRightString,"center":c.drawCentredString}[align](x,y,text)
    def line(x1,y1,x2,y2,color=gray,width=.5):
        c.setStrokeColor(color); c.setLineWidth(width); c.line(x1,y1,x2,y2)
    label(0, 248, "A  Selected session-time ranges", 8, bold=True)
    x0,x1=88,245
    for tick in (0,.5,1):
        x=x0+(x1-x0)*tick
        line(x, 192,x, 236)
        label(x,183,str(tick),6,"center")
    for lo,hi,name,y,_,n in supports:
        yy=197+(y-1)*11
        label(83,yy-2,name,6.7,"right")
        col=blue if "rest" in name.lower() or "R1" in name else orange
        line(x0+lo*(x1-x0), yy, x0+hi*(x1-x0), yy,col,2.4)
    label((x0+x1)/2,172,"Normalized session midpoint",6.6,"center")
    label(0,157,"B  Simulation: change in balanced accuracy",8,bold=True)
    label(130,145,"WESAD",7,"center",True)
    label(211,145,"Non-EEG",7,"center",True)
    cols={"WESAD":(96,164),"Non-EEG":(177,245)}
    low,high=-.36,.12
    def coord(v,a,b): return a+(v-low)/(high-low)*(b-a)
    for ds,(a,b) in cols.items():
        for tick in (-.3,0):
            x=coord(tick,a,b); line(x,42,x,139,gray,.45)
            label(x,32,("-0.3" if tick<0 else "0"),6,"center")
        line(a,42,b,42,black,.4)
    rows=[("original","condition_only","Observed: condition"),("original","linear_time_only","Observed: time"),("original","zero_signal","Observed: zero"),("partially_counterbalanced","condition_only","Alternative: condition"),("partially_counterbalanced","linear_time_only","Alternative: time"),("partially_counterbalanced","zero_signal","Alternative: zero")]
    for i,(schedule,generator,name) in enumerate(rows):
        y=133-i*15.5
        label(91,y-2,name,6.4,"right")
        if i==3: line(0,y+8,245,y+8,gray,.5)
        for ds,(a,b) in cols.items():
            for key,col,offset in (("actual",blue,1.8),("shuffle",orange,-1.8)):
                mean,sd=sim[(ds,schedule,generator,key)]; yy=y+offset
                left,right=coord(mean-sd,a,b),coord(mean+sd,a,b)
                if left<a or right>b: raise ValueError("Whisker outside plotting range")
                line(left,yy,right,yy,col,.8); line(left,yy-1,left,yy+1,col,.6); line(right,yy-1,right,yy+1,col,.6)
                c.setStrokeColor(col); c.setFillColor(col if key=="actual" else white)
                if key=="actual": c.circle(coord(mean,a,b),yy,1.5,fill=1,stroke=1)
                else: c.rect(coord(mean,a,b)-1.3,yy-1.3,2.6,2.6,fill=1,stroke=1)
    label(170,21,"Adjusted - original BA",6.5,"center")
    c.setFillColor(blue); c.circle(7,8,1.8,fill=1,stroke=0)
    label(12,6,"Actual time",6.5)
    c.setStrokeColor(orange); c.setFillColor(white); c.rect(83,6.5,3,3,fill=1,stroke=1)
    label(89,6,"Shuffled time",6.5)
    label(245,6,"Whiskers: Monte Carlo SD",6.2,"right")
    c.showPage(); c.save()


def concept_panel():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6,
                         "xtick.labelsize": 6, "ytick.labelsize": 6, "pdf.fonttype": 42, "axes.linewidth": 0.6})
    rng = np.random.default_rng(1)
    t0 = np.linspace(0.05, 0.3, 16); t1 = np.linspace(0.45, 0.65, 11)
    x0 = rng.normal(0, 0.35, t0.size); x1 = 1 + rng.normal(0, 0.35, t1.size)
    t = np.r_[t0, t1]; x = np.r_[x0, x1]; b1, b0 = np.polyfit(t, x, 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.35), sharey=True)
    for ax, (y0, y1, ttl) in zip((a, b), ((x0, x1, "Original features (illustrative)"), (x0 - (b0 + b1 * t0), x1 - (b0 + b1 * t1), "After removing the line"))):
        ax.scatter(t0, y0, s=7, color="#7f7f7f", label="Rest"); ax.scatter(t1, y1, s=7, color="#c0504d", label="Stress")
        ax.set_title(ttl, fontsize=7, pad=2); ax.set_xlabel("Session time"); ax.set_xlim(0, 0.7); ax.set_xticks([])
    a.plot([0, 0.7], [b0, b0 + 0.7 * b1], "k--", lw=0.8, label="Fitted time line"); a.set_ylabel("Feature"); a.set_yticks([])
    a.legend(frameon=False, loc="upper left", handletextpad=0.3, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    concept_pdf = BytesIO()
    fig.savefig(concept_pdf, format="pdf")
    plt.close(fig)
    concept_pdf.seek(0)
    return concept_pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data_pdf = BytesIO()
    schedule_simulation(args.study_run, data_pdf)
    data_pdf.seek(0)
    data = PdfReader(data_pdf).pages[0]
    top = PdfReader(concept_panel()).pages[0]

    width, panel_height = float(data.mediabox.width), float(data.mediabox.height)
    gap = 2
    writer = PdfWriter()
    page = writer.add_blank_page(width=width, height=panel_height + gap + float(top.mediabox.height))
    page.merge_page(data)
    page.merge_transformed_page(top, Transformation().translate(0, panel_height + gap))
    writer.add_metadata({"/Title": "Time support and known-origin simulations"})
    with args.output.open("xb") as handle:
        writer.write(handle)


if __name__ == "__main__":
    main()
