"""Everything about how the app LOOKS: colours, CSS, scan images, charts. No model code here."""

import base64
import io

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageFilter

# Two colours carry meaning everywhere in the app: orange = model, blue = doctor.
# The pair stays distinguishable for colour-blind viewers (red/green does not).
MODEL, DOCTOR = "#f47230", "#257de0"
DOCTOR_ON_BLACK = "#4da3ff"
MODEL_RGB, DOCTOR_RGB = (255, 122, 53), (77, 163, 255)      # a little brighter, for the black scan
BOTH, ONLY_MODEL, ONLY_DOCTOR = "#3ecf6b", "#ff4d4d", "#4da3ff"      # the difference map
BOTH_RGB, ONLY_MODEL_RGB, ONLY_DOCTOR_RGB = (62, 207, 107), (255, 77, 77), (77, 163, 255)
INK, MUTED, GRID, BAR, PAGE = "#16212a", "#56646e", "#dde3e6", "#3f525f", "#f4f6f7"
FONT = "'Atkinson Hyperlegible Next', sans-serif"

LOGO = f"""<svg xmlns="http://www.w3.org/2000/svg" width="260" height="32" viewBox="0 0 260 32">
<rect width="32" height="32" rx="6" fill="#000"/>
<circle cx="13" cy="16" r="7" fill="{MODEL}" fill-opacity=".55" stroke="{MODEL}" stroke-width="2"/>
<circle cx="19" cy="16" r="7" fill="none" stroke="{DOCTOR_ON_BLACK}" stroke-width="2"/>
<text x="43" y="22" font-family="Segoe UI, system-ui, sans-serif" font-size="17" font-weight="600"
 fill="{INK}">Liver Tumor Segmentation</text></svg>"""

CSS = f"""<style>
/* keep the page rigid: no elastic bounce at the edges, no sideways sliding, only up/down scrolling */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{ overscroll-behavior: none !important; }}
html, body {{ overflow: hidden !important; background: {PAGE}; }}
[data-testid="stMain"] {{ overflow-x: hidden !important; overflow-y: auto !important; scrollbar-gutter: stable; }}

.block-container {{ max-width: 1480px; padding-top: 4.5rem; padding-bottom: 2rem; }}
h1 {{ font-size: 1.75rem !important; font-weight: 650 !important; letter-spacing: -.01em; padding: 0 !important; margin: 0 !important; }}
h2 {{ font-size: 1.15rem !important; font-weight: 650 !important; padding: 0 !important; margin: 0 !important; }}
[data-testid="stMarkdownContainer"] h2 {{ margin-bottom: .6rem !important; }}
p.lead {{ color: {MUTED}; margin: .25rem 0 0 !important; max-width: 70ch; line-height: 1.5; }}

[data-testid="stButtonGroup"] button {{ min-height: 2.5rem; }}      /* same height as the patient box */

/* the black stage that holds the scans */
.stage {{ background: #000; border-radius: 8px; overflow: hidden; display: grid;
          grid-template-columns: repeat(var(--panes), minmax(0, 1fr)); }}
.pane {{ margin: 0; color: #e9eef1; }}
.pane + .pane {{ border-left: 1px solid #27323a; }}
.pane figcaption {{ display: flex; flex-wrap: wrap; gap: .2rem 1.1rem; padding: .7rem .9rem .3rem; font-size: .9rem; }}
.pane img {{ display: block; width: 100%; max-height: 560px; object-fit: contain; }}
.stage.single .pane img {{ height: clamp(340px, 100vh - 470px, 640px); max-height: none; }}
.key {{ display: inline-flex; align-items: center; gap: .45rem; }}
.key i {{ width: .75rem; height: .75rem; border-radius: 3px; border: 2px solid var(--c); background: var(--f, var(--c)); }}

.legend {{ display: flex; flex-wrap: wrap; gap: .3rem 1.2rem; font-size: .9rem; }}

/* findings */
.find {{ border-top: 2px solid {INK}; padding: .7rem 0 1.1rem; }}
.find .scope {{ color: {MUTED}; font-size: .9rem; }}
.find .level {{ font-size: 2.1rem; font-weight: 650; line-height: 1.15; letter-spacing: -.015em; }}
.scale {{ position: relative; margin: 1.15rem 0 2.3rem; display: grid; grid-template-columns: repeat(3, 1fr); gap: 2px; }}
.scale div {{ height: 8px; background: #cdd5da; }}
.scale div.on {{ background: {INK}; }}
.scale span {{ position: absolute; top: 15px; font-size: .78rem; color: {MUTED}; transform: translateX(-50%); }}
.scale b {{ position: absolute; top: -5px; width: 18px; height: 18px; border-radius: 50%; margin-left: -9px;
            border: 3px solid {PAGE}; background: var(--c); box-sizing: border-box; }}
.scale b.ring {{ background: none; border-color: var(--c); }}
.rows {{ display: grid; grid-template-columns: 1fr auto; row-gap: .4rem; margin: 0 !important; padding: 0 !important; font-variant-numeric: tabular-nums; }}
.rows dt, .rows dd {{ margin: 0 !important; padding: 0 !important; font-weight: 400; }}
.rows dd {{ text-align: right; font-weight: 600; }}

/* headline numbers */
.stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 1.2rem 2rem; margin: .8rem 0 1.4rem; }}
.stats div {{ border-top: 2px solid {INK}; padding-top: .6rem; }}
.stats strong {{ display: block; font-size: 2.1rem; font-weight: 650; line-height: 1.2; letter-spacing: -.015em; }}
.stats em {{ font-style: normal; font-weight: 600; }}
.stats p {{ margin: .15rem 0 0; color: {MUTED}; font-size: .9rem; line-height: 1.4; }}

/* plain tables */
.tbl {{ border-collapse: collapse; width: 100%; margin-top: .6rem; font-variant-numeric: tabular-nums; }}
.tbl th, .tbl td {{ border: 0; border-bottom: 1px solid {GRID}; padding: .55rem .6rem .55rem 0; text-align: left; }}
.tbl th {{ font-weight: 600; color: {MUTED}; font-size: .9rem; }}
.tbl .n {{ text-align: right; }}
.tbl small {{ display: block; color: {MUTED}; font-size: .85rem; }}
.tbl .big {{ font-size: 1.35rem; font-weight: 650; }}

.note {{ color: {MUTED}; font-size: .85rem; border-top: 1px solid {GRID}; padding-top: .8rem; margin-top: 1rem; }}
@media (max-width: 700px) {{
  .stage {{ grid-template-columns: 1fr; }}
  .pane + .pane {{ border-left: 0; border-top: 1px solid #27323a; }}
  .stage.single .pane img {{ height: auto; }}
  .st-key-viewer_title {{ min-width: 100%; }}
}}
</style>"""


def heading(title, lead):
    st.html(f'<h1>{title}</h1><p class="lead">{lead}</p>')


# ---------- scan images ----------

def square_crop(liver, pad=10):
    """Square box around the liver, so the scan fills the screen instead of black margin."""
    size = liver.shape[0]
    ys, xs = np.where(liver)
    if len(ys) == 0:
        return 0, 0, size, size
    side = int(min(max(np.ptp(ys), np.ptp(xs)) + 1 + 2 * pad, size))
    x0 = int(np.clip((xs.min() + xs.max() + 1 - side) // 2, 0, size - side))
    y0 = int(np.clip((ys.min() + ys.max() + 1 - side) // 2, 0, size - side))
    return x0, y0, x0 + side, y0 + side


def paint(img, box, layers=(), size=720, outline=True):
    """Crop + enlarge the CT, then draw masks on it. layers = [(mask, rgb, fill strength), ...]"""
    ct = Image.fromarray(img).crop(box).resize((size, size), Image.BICUBIC)
    rgb = np.array(ct.convert("RGB"), dtype=np.float32)
    for mask, color, fill in layers:
        big = Image.fromarray(((mask == 1) * 255).astype(np.uint8)).crop(box).resize((size, size), Image.BILINEAR)
        big = big.point(lambda v: 255 if v > 127 else 0)
        inside = np.array(big) > 0
        edge = inside & (np.array(big.filter(ImageFilter.MinFilter(7))) == 0)    # outline, 3 px wide
        rgb[inside] = rgb[inside] * (1 - fill) + np.array(color) * fill
        if outline:
            rgb[edge] = color
    return Image.fromarray(rgb.astype(np.uint8))


def key(label, color, filled=True):
    """Small colour swatch + name."""
    return f'<span class="key"><i style="--c:{color}{"" if filled else ";--f:transparent"}"></i>{label}</span>'


def stage(panes):
    """Show scans next to each other on one black stage. panes = [(caption html, alt text, PIL image), ...]"""
    html = ""
    for caption, alt, image in panes:
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=90)
        data = base64.b64encode(buf.getvalue()).decode()
        html += (f'<figure class="pane"><figcaption>{caption}</figcaption>'
                 f'<img alt="{alt}" src="data:image/jpeg;base64,{data}"></figure>')
    st.html(f'<div class="stage{" single" if len(panes) == 1 else ""}" style="--panes:{len(panes)}">{html}</div>')


# ---------- findings ----------

def scale_position(pct):
    """Low, Medium and High each get a third of the bar (they cover very different ranges)."""
    return float(np.interp(pct, [0, 5, 20, 100], [0, 100 / 3, 200 / 3, 100]))


def findings(scope, level, model_pct, rows, doctor_pct=None):
    """Level in words, where it falls on the Low/Medium/High scale, and the numbers behind it."""
    cells = "".join(f'<div class="{"on" if name == level else ""}"></div>' for name in ("Low", "Medium", "High"))
    ticks = "".join(f'<span style="left:{scale_position(v)}%">{v}%</span>' for v in (5, 20))
    marks = f'<b style="--c:{MODEL};left:{scale_position(model_pct)}%"></b>'
    if doctor_pct is not None:
        marks += f'<b class="ring" style="--c:{DOCTOR};left:{scale_position(doctor_pct)}%"></b>'
    body = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
    st.html(f'<section class="find"><div class="scope">{scope}</div><div class="level">{level}</div>'
            f'<div class="scale" title="Tumor share of the liver">{cells}{ticks}{marks}</div><dl class="rows">{body}</dl></section>')


def table(columns, rows):
    """Plain table. columns = headings after the first one, rows = [(name, value, value, ...), ...]"""
    head = "".join(f'<th class="n">{c}</th>' for c in columns)
    body = "".join(f"<tr><td>{name}</td>" + "".join(f'<td class="n">{v}</td>' for v in values) + "</tr>"
                   for name, *values in rows)
    st.html(f'<table class="tbl"><tr><th></th>{head}</tr>{body}</table>')


def stats(items):
    """Row of headline numbers. items = [(value, name, explanation), ...]"""
    st.html('<div class="stats">' + "".join(
        f"<div><strong>{v}</strong><em>{n}</em><p>{e}</p></div>" for v, n, e in items) + "</div>")


# ---------- charts ----------

def _style(fig, height, **layout):
    """Shared look: transparent background, thin grid, no zooming by accident."""
    base = dict(height=height, margin=dict(l=0, r=8, t=8, b=0), showlegend=False, dragmode=False,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family=FONT, size=13, color=MUTED),
                hoverlabel=dict(bgcolor="#fff", bordercolor=GRID, font=dict(family=FONT, size=13, color=INK)))
    fig.update_layout(**{**base, **layout})
    axis = dict(gridcolor=GRID, zeroline=False, fixedrange=True, automargin=True, title_standoff=14, title_font_size=13)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def _top_legend():
    return dict(orientation="h", x=0, y=1.02, yanchor="bottom", traceorder="normal", font=dict(color=INK),
                itemclick=False, itemdoubleclick=False)


def slice_chart(df, current):
    """Tumor share of every slice: this is the map you navigate a patient with."""
    fig = go.Figure()
    hidden = dict(marker=dict(opacity=0))           # markers are invisible, they only catch clicks
    for col, name, color, fill in [("true_pct", "Doctor", DOCTOR, "tozeroy"), ("pred_pct", "Model", MODEL, None)]:
        fig.add_scatter(x=df.index, y=df[col], name=name, mode="lines+markers", line=dict(color=color, width=2),
                        marker=dict(size=10, opacity=0), selected=hidden, unselected=hidden,
                        fill=fill, fillcolor="rgba(37,125,224,.16)", hovertemplate="%{y:.1f}%")
    fig.add_vline(x=current, line=dict(color=INK, width=2))
    _style(fig, 130, margin=dict(l=8, r=8, t=6, b=0), hovermode="x unified", clickmode="event+select")
    top = max(df[["true_pct", "pred_pct"]].max().max(), 1)
    fig.update_xaxes(range=[0, len(df) - 1], showgrid=False, showticklabels=False,
                     unifiedhovertitle=dict(text="Slice %{x}"))
    fig.update_yaxes(range=[0, top * 1.12], nticks=4, ticksuffix="%", side="right",
                     ticklabelposition="inside top")
    return fig


def dice_chart(df):
    """Patients ranked by overlap with the doctor's mask. Only the weak ones get a number."""
    df = df.sort_values("Dice")
    fig = go.Figure(go.Bar(
        x=df["Dice"], y=df["Patient"], orientation="h", width=0.68, marker=dict(color=BAR, cornerradius=3),
        text=[f"{d:.2f}" if d < 0.5 else "" for d in df["Dice"]], textposition="outside",
        textfont=dict(color=INK), cliponaxis=False, customdata=df[["Patient"]],
        unselected=dict(marker=dict(opacity=1)), hovertemplate="%{y}: Dice %{x:.3f}<extra></extra>"))
    _style(fig, 24 * len(df) + 50, clickmode="event+select")
    fig.update_xaxes(range=[0, 1], title_text="Dice (1 = perfect overlap)", dtick=0.25)
    fig.update_yaxes(showgrid=False, type="category", dtick=1, ticksuffix="  ")
    return fig


def burden_chart(df, height):
    """Predicted vs true tumor share. Grid lines at 5% and 20% are the level limits."""
    top = max(df["True tumor %"].max(), df["Predicted tumor %"].max()) * 1.08
    fig = go.Figure()
    fig.add_scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color=MUTED, width=1),
                    hoverinfo="skip", showlegend=False)
    labelled = set((df["True tumor %"] - df["Predicted tumor %"]).abs().nlargest(4).index)
    same = df["True level"] == df["Predicted level"]
    for part, name, fill in [(df[same], "Level matches the doctor", BAR), (df[~same], "Level differs", PAGE)]:
        fig.add_scatter(
            x=part["True tumor %"], y=part["Predicted tumor %"], name=name, mode="markers+text",
            marker=dict(size=12, color=fill, line=dict(color=BAR, width=2)),
            unselected=dict(marker=dict(opacity=1)), cliponaxis=False,
            text=[p if i in labelled else "" for i, p in part["Patient"].items()],
            textposition="bottom center", textfont=dict(color=INK),
            customdata=part[["Patient", "True level", "Predicted level"]],
            hovertemplate="<b>%{customdata[0]}</b><br>Doctor %{x:.1f}% (%{customdata[1]})"
                          "<br>Model %{y:.1f}% (%{customdata[2]})<extra></extra>")
    _style(fig, height, showlegend=True, clickmode="event+select", margin=dict(l=0, r=8, t=36, b=0),
           legend=_top_legend())
    axis = dict(tickvals=[0, 5, 20], ticksuffix="%", range=[-0.8, top])
    fig.update_xaxes(title_text="Doctor: tumor share of liver", **axis)
    fig.update_yaxes(title_text="Model: tumor share of liver", **axis)
    return fig


def split_chart(shares):
    """Share of slices with a tumor, per split. shares = [(split, % with tumor), ...]"""
    names, with_tumor = [s for s, _ in shares], [p for _, p in shares]
    fig = go.Figure()
    for label, values, color, text in [("With tumor", with_tumor, DOCTOR, "#fff"),
                                       ("No tumor", [100 - p for p in with_tumor], "#c3ccd2", INK)]:
        fig.add_bar(y=names, x=values, name=label, orientation="h", width=0.5,
                    marker=dict(color=color, line=dict(color=PAGE, width=2)),
                    text=[f"  {v:.0f}%" for v in values], textposition="inside", insidetextanchor="start",
                    textangle=0, textfont=dict(color=text, size=14),
                    hovertemplate="%{y}: %{x:.1f}%<extra>" + label + "</extra>")
    _style(fig, 220, barmode="stack", showlegend=True, margin=dict(l=0, r=8, t=36, b=0), legend=_top_legend())
    fig.update_xaxes(visible=False, range=[0, 100])
    fig.update_yaxes(autorange="reversed", ticksuffix="  ", showgrid=False, tickfont=dict(color=INK, size=14))
    return fig


def size_chart(values):
    """Histogram of tumor size. Binned here, so the browser gets 40 bars instead of 33,000 points."""
    counts, edges = np.histogram(values, bins=40)
    fig = go.Figure(go.Bar(
        x=(edges[:-1] + edges[1:]) / 2, y=counts, marker=dict(color=DOCTOR),
        customdata=np.c_[edges[:-1], edges[1:]],
        hovertemplate="%{customdata[0]:.2f}–%{customdata[1]:.2f}% of the image<br>%{y:,} slices<extra></extra>"))
    _style(fig, 300, bargap=0.12)
    fig.update_xaxes(title_text="Tumor share of the whole image", ticksuffix="%", showgrid=False)
    fig.update_yaxes(title_text="Slices", tickformat=",", ticksuffix="  ")
    return fig
