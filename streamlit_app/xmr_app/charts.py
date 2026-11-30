"""Plotly renderings of XmR results. Same visual grammar as the notebook: solid central line, dashed
limits, shaded baseline, hatched exclusions, hollow provisional points, and one marker shape per rule."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .registry import Metric
from .xmr_core import XmRResult

PAL = dict(series="#2a78d6", mr="#eb6834", cl="#0b0b0b", limit="#52514e", baseline="rgba(205,226,251,0.45)",
           excluded="rgba(137,135,129,0.25)", r1="#d03b3b", r2="#6250d6", r3="#fab219", r4="#ec835a", muted="#898781")
RULE_STYLE = {"r1": ("x", PAL["r1"], "Rule 1: outside limits"), "r2": ("square", PAL["r2"], "Rule 2: 8+ run"),
              "r3": ("triangle-up", PAL["r3"], "Rule 3: 3 of 4 beyond 1σ"), "r4": ("diamond", PAL["r4"], "Rule 4: 2 of 3 beyond 2σ")}
STATE_COLOR = {"shift": "#d03b3b", "one_off": "#ec835a", "watch": "#fab219", "ramping": "#cde2fb", "noise": "#dfe9d8", "insufficient": "#f1f0ec", None: "#f1f0ec"}


def _spans(mask: np.ndarray, weeks: pd.DatetimeIndex):
    """Contiguous True runs of a mask as (start, end) timestamps covering whole weeks."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((weeks[i], weeks[j] + pd.Timedelta(days=6)))
            i = j + 1
        else:
            i += 1
    return out


def xmr_figure(res: XmRResult, metric: Metric, title: str, hover_context: Optional[List[str]] = None,
               show_mr: bool = True, height: int = 420, subtitle: str = "") -> go.Figure:
    d = res.df
    weeks = d.index
    fmt = metric.format
    fig = make_subplots(rows=2 if show_mr else 1, cols=1, shared_xaxes=True,
                        row_heights=[0.7, 0.3] if show_mr else [1.0], vertical_spacing=0.06)
    # shaded windows
    for s, e in _spans(d["baseline"].values, weeks):
        fig.add_vrect(x0=s, x1=e, fillcolor=PAL["baseline"], line_width=0, layer="below", row=1, col=1)
    for s, e in _spans(d["excluded"].values, weeks):
        fig.add_vrect(x0=s, x1=e, fillcolor=PAL["excluded"], line_width=0, layer="below", row=1, col=1,
                      annotation_text="excluded", annotation_position="top left", annotation_font_size=10)
    # limits and centre line
    fig.add_trace(go.Scatter(x=weeks, y=d["unpl"], mode="lines", line=dict(color=PAL["limit"], dash="dash", width=1),
                             name="natural process limits", hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=weeks, y=d["lnpl"], mode="lines", line=dict(color=PAL["limit"], dash="dash", width=1),
                             showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=weeks, y=d["cl"], mode="lines", line=dict(color=PAL["cl"], width=1.3),
                             name="central line", hoverinfo="skip"), row=1, col=1)
    # the values, with hover text
    vals = [fmt(v) for v in d["x"]]
    cls = [fmt(v) for v in d["cl"]]
    los = [fmt(v) for v in d["lnpl"]]
    his = [fmt(v) for v in d["unpl"]]
    ctx = hover_context or ["" for _ in weeks]
    custom = np.array(list(zip(vals, cls, los, his, ctx,
                               ["provisional (still maturing)" if p else "" for p in d["provisional"]])), dtype=object)
    hover = ("<b>week of %{x|%Y-%m-%d}</b><br>value %{customdata[0]}<br>expected %{customdata[2]} to %{customdata[3]} "
             "(centre %{customdata[1]})<br><i>%{customdata[5]}</i>")
    if hover_context is not None:
        hover += "<br><b>Input context</b><br>%{customdata[4]}"
    hover += "<extra></extra>"
    marker_colors = ["white" if p else PAL["series"] for p in d["provisional"]]
    fig.add_trace(go.Scatter(x=weeks, y=d["x"], mode="lines+markers", name=metric.label,
                             line=dict(color=PAL["series"], width=1.5),
                             marker=dict(size=6, color=marker_colors, line=dict(color=PAL["series"], width=1.5)),
                             customdata=custom, hovertemplate=hover), row=1, col=1)
    for r, (sym, col, lab) in RULE_STYLE.items():
        m = d[r].values & ~np.isnan(d["x"].values)
        if m.any():
            fig.add_trace(go.Scatter(x=weeks[m], y=d["x"].values[m], mode="markers", name=lab,
                                     marker=dict(symbol=sym, size=11 if r == "r1" else 9, color=col,
                                                 line=dict(color="white", width=1)), hoverinfo="skip"), row=1, col=1)
    if show_mr:
        fig.add_trace(go.Scatter(x=weeks, y=d["mr"], mode="lines+markers", name="moving range",
                                 line=dict(color=PAL["mr"], width=1), marker=dict(size=4),
                                 hovertemplate="mR %{y:.3g}<extra></extra>"), row=2, col=1)
        fig.add_trace(go.Scatter(x=weeks, y=d["mr_url"], mode="lines", line=dict(color=PAL["limit"], dash="dash", width=1),
                                 name="upper range limit", hoverinfo="skip"), row=2, col=1)
        fig.add_trace(go.Scatter(x=weeks, y=d["mr_cl"], mode="lines", line=dict(color=PAL["cl"], width=1),
                                 showlegend=False, hoverinfo="skip"), row=2, col=1)
    full_title = title + (f"<br><sup>{subtitle}</sup>" if subtitle else "")
    fig.update_layout(title=dict(text=full_title, x=0.01, font=dict(size=14)), height=height,
                      margin=dict(l=50, r=20, t=70, b=30), legend=dict(orientation="h", y=-0.12, font=dict(size=10)),
                      hovermode="closest", plot_bgcolor="white", paper_bgcolor="white")
    fig.update_xaxes(showgrid=True, gridcolor="#eeede8")
    fig.update_yaxes(showgrid=True, gridcolor="#eeede8")
    if metric.fmt.endswith("%}"):
        fig.update_yaxes(tickformat=".0%", row=1, col=1)
    return fig


def state_heatmap(grid: pd.DataFrame, narr: Dict[tuple, str], title: str, height: Optional[int] = None) -> go.Figure:
    """Entity x metric heatmap of states. ``narr[(entity, metric)]`` supplies the hover sentence."""
    code = {"shift": 4, "one_off": 3, "ended": 2, "watch": 2, "ramping": 1, "noise": 0, None: -1}
    z = grid.applymap(lambda s: code.get(s, -1)) if hasattr(grid, "applymap") else grid.map(lambda s: code.get(s, -1))
    text = [[narr.get((e, m), "") for m in grid.columns] for e in grid.index]
    fig = go.Figure(go.Heatmap(
        z=z.values, x=list(grid.columns), y=list(grid.index), text=text, hovertemplate="%{y}<br>%{x}<br>%{text}<extra></extra>",
        zmin=-1, zmax=4, showscale=False,
        colorscale=[[0.0, "#f1f0ec"], [0.2, "#f1f0ec"], [0.2, "#dfe9d8"], [0.4, "#dfe9d8"], [0.4, "#cde2fb"], [0.6, "#cde2fb"],
                    [0.6, "#fde7a8"], [0.8, "#fde7a8"], [0.8, "#e07070"], [1.0, "#e07070"]],
        xgap=2, ygap=2))
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=14)), height=height or max(260, 28 * len(grid.index) + 120),
                      margin=dict(l=10, r=10, t=60, b=10), xaxis=dict(side="top", tickangle=-35, tickfont=dict(size=10)),
                      yaxis=dict(autorange="reversed", tickfont=dict(size=10)), plot_bgcolor="white", paper_bgcolor="white")
    return fig
