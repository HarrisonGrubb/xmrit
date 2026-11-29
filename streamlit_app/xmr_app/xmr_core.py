"""Pure XmR (individuals and moving range) chart mathematics.

Ported from the teaching notebook in ``notebooks/xmr_business_metrics_colab.ipynb``.
No Streamlit or Snowflake dependencies here, so it can be unit-tested on its own.

Conventions
-----------
* Limits: central line +/- 2.66 * mR-bar; upper range limit 3.268 * mR-bar.
* Detection rules (Wheeler): r1 point outside the limits; r2 eight successive points on one
  side of the central line; r3 three of four beyond one sigma; r4 two of three beyond two sigma.
* A *baseline* is the set of points the limits are computed from. Limits are then extended
  over every point, so later points are judged against the earlier baseline.
* *Excluded* points (known shocks) are plotted but never used for limits and never flagged.
* *Provisional* points (recent weeks whose conversions are still maturing) are flagged as usual
  but reported as provisional.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

XMR_X_CONST = 2.66     # 3 / d2(n=2) = 3 / 1.128
XMR_MR_CONST = 3.268   # D4 for n=2
RULES_DEFAULT: Tuple[str, ...] = ("r1", "r2")
RULES_SENSITIVE: Tuple[str, ...] = ("r1", "r2", "r3", "r4")


def detect_signals(dev: np.ndarray, sigma: float, rules: Sequence[str] = RULES_DEFAULT,
                   run_length: int = 8) -> Dict[str, np.ndarray]:
    """Apply Wheeler's detection rules to deviations from the central line.

    ``dev`` may contain NaN (missing weeks); NaN never fires a rule and breaks runs.
    """
    dev = np.asarray(dev, dtype=float)
    n = len(dev)
    out = {r: np.zeros(n, dtype=bool) for r in ("r1", "r2", "r3", "r4")}
    if n == 0 or not np.isfinite(sigma) or sigma <= 0:
        return out
    side = np.where(np.isnan(dev), 0, np.sign(dev)).astype(int)
    if "r1" in rules:
        out["r1"] = np.nan_to_num(np.abs(dev), nan=0.0) > 3 * sigma
    if "r2" in rules:
        i = 0
        while i < n:
            if side[i] == 0:
                i += 1
                continue
            j = i
            while j + 1 < n and side[j + 1] == side[i]:
                j += 1
            if j - i + 1 >= run_length:
                out["r2"][i:j + 1] = True
            i = j + 1
    if "r3" in rules:
        for i in range(n - 3):
            w = dev[i:i + 4]
            for s in (1, -1):
                beyond = np.nan_to_num(s * w, nan=-np.inf) > 1 * sigma
                if beyond.sum() >= 3:
                    out["r3"][i:i + 4] |= beyond
    if "r4" in rules:
        for i in range(n - 2):
            w = dev[i:i + 3]
            for s in (1, -1):
                beyond = np.nan_to_num(s * w, nan=-np.inf) > 2 * sigma
                if beyond.sum() >= 2:
                    out["r4"][i:i + 3] |= beyond
    return out


@dataclass
class XmRResult:
    """One chart. ``df`` is indexed by period (week start) and carries per-point columns."""
    df: pd.DataFrame
    cl: float
    mr_bar: float
    sigma: float
    name: str = ""
    mode: str = "flat"            # "flat" or "trend"
    slope_per_period: float = 0.0  # log-linear slope when mode == "trend"
    n_baseline: int = 0
    notes: List[str] = field(default_factory=list)

    @property
    def unpl(self) -> float:
        return float(self.df["unpl"].iloc[-1])

    @property
    def lnpl(self) -> float:
        return float(self.df["lnpl"].iloc[-1])

    def n_signals(self) -> Dict[str, int]:
        return {r: int(self.df[r].sum()) for r in ("r1", "r2", "r3", "r4")}


def _assemble(index, x, mr, cl, unpl, lnpl, sigma, mr_bar, bmask, flags, excluded, provisional) -> pd.DataFrame:
    """Build the per-point frame in one go (column-by-column insertion is the slow path in pandas)."""
    n = len(x)
    excluded = np.asarray(excluded, dtype=bool)
    cols = {"x": x, "mr": mr, "cl": np.broadcast_to(cl, n).copy(), "unpl": np.broadcast_to(unpl, n).copy(),
            "lnpl": np.broadcast_to(lnpl, n).copy(), "sigma": np.full(n, sigma), "mr_cl": np.full(n, mr_bar),
            "mr_url": np.full(n, XMR_MR_CONST * mr_bar), "baseline": bmask}
    any_sig = np.zeros(n, dtype=bool)
    for r in ("r1", "r2", "r3", "r4"):
        f = np.asarray(flags[r], dtype=bool) & ~excluded       # known-cause points are never flagged
        cols[r] = f
        any_sig |= f
    cols["excluded"] = excluded
    cols["provisional"] = np.asarray(provisional, dtype=bool)
    cols["mr_r1"] = np.nan_to_num(mr, nan=-np.inf) > XMR_MR_CONST * mr_bar
    cols["signal"] = any_sig
    return pd.DataFrame(cols, index=index)


def xmr(values: pd.Series, baseline: np.ndarray, excluded: Optional[np.ndarray] = None,
        provisional: Optional[np.ndarray] = None, rules: Sequence[str] = RULES_DEFAULT,
        run_length: int = 8, name: str = "") -> XmRResult:
    """Standard (flat central line) XmR chart.

    values    : Series indexed by period; NaN allowed (missing or suppressed weeks)
    baseline  : boolean mask of the points that define the central line and limits
    excluded  : boolean mask of known-cause points (kept out of limits, never flagged)
    """
    x = values.astype(float)
    n = len(x)
    excluded = np.zeros(n, dtype=bool) if excluded is None else np.asarray(excluded, dtype=bool)
    provisional = np.zeros(n, dtype=bool) if provisional is None else np.asarray(provisional, dtype=bool)
    bmask = np.asarray(baseline, dtype=bool) & ~excluded & x.notna().values
    mr = x.diff().abs()
    mr_in_base = bmask & np.roll(bmask, 1)
    mr_in_base[0] = False
    cl = float(x[bmask].mean()) if bmask.any() else np.nan
    mr_bar = float(mr[mr_in_base].mean()) if mr_in_base.sum() > 0 else np.nan
    if not mr_bar > 1e-12 * max(1.0, abs(cl)):   # constant series: no yardstick for variation
        mr_bar = np.nan
    sigma = XMR_X_CONST * mr_bar / 3.0
    xv = x.values
    flags = detect_signals(xv - cl, sigma, rules, run_length)
    df = _assemble(x.index, xv, mr.values, cl, cl + XMR_X_CONST * mr_bar, cl - XMR_X_CONST * mr_bar, sigma, mr_bar,
                   bmask, flags, excluded, provisional)
    return XmRResult(df, cl, mr_bar, sigma, name, "flat", 0.0, int(bmask.sum()))


def xmr_trend(values: pd.Series, baseline: np.ndarray, excluded: Optional[np.ndarray] = None,
              provisional: Optional[np.ndarray] = None, rules: Sequence[str] = RULES_DEFAULT,
              run_length: int = 8, name: str = "") -> XmRResult:
    """Trending XmR chart (Wheeler's half-average method) fitted on log(values).

    Falls back to the flat chart when the baseline has non-positive values or fewer than
    8 usable points. The central line and limits are exponentiated back to the original scale;
    the moving ranges are computed on the detrended log residuals.
    """
    x = values.astype(float)
    n = len(x)
    excluded = np.zeros(n, dtype=bool) if excluded is None else np.asarray(excluded, dtype=bool)
    provisional = np.zeros(n, dtype=bool) if provisional is None else np.asarray(provisional, dtype=bool)
    bmask = np.asarray(baseline, dtype=bool) & ~excluded & x.notna().values & (x.values > 0)
    if bmask.sum() < 8 or (x.values[x.notna().values] <= 0).any():
        res = xmr(values, baseline, excluded, provisional, rules, run_length, name)
        res.notes.append("trend fit not possible (non-positive values or too few baseline points); flat limits used")
        return res
    pos = np.arange(n, dtype=float)
    y = np.log(x.values)
    bp, by = pos[bmask], y[bmask]
    h = len(bp) // 2
    a1, a2 = by[:h].mean(), by[h:].mean()
    m1, m2 = bp[:h].mean(), bp[h:].mean()
    slope = (a2 - a1) / (m2 - m1) if m2 != m1 else 0.0
    cl_y = a1 + slope * (pos - m1)
    resid = y - cl_y
    mr_resid = pd.Series(resid).diff().abs().values
    mr_in_base = bmask & np.roll(bmask, 1)
    mr_in_base[0] = False
    mr_bar = float(np.nanmean(mr_resid[mr_in_base]))
    if not mr_bar > 1e-9:                      # no variation at all: limits are meaningless, flag nothing
        mr_bar = np.nan
    sigma = XMR_X_CONST * mr_bar / 3.0
    flags = detect_signals(resid, sigma, rules, run_length)
    df = _assemble(x.index, x.values, mr_resid, np.exp(cl_y), np.exp(cl_y + XMR_X_CONST * mr_bar),
                   np.exp(cl_y - XMR_X_CONST * mr_bar), sigma, mr_bar, bmask, flags, excluded, provisional)
    return XmRResult(df, float(df["cl"].iloc[-1]), mr_bar, sigma, name, "trend", float(slope), int(bmask.sum()))


# --------------------------------------------------------------------------- narration
@dataclass
class Narration:
    state: str          # "shift", "one_off", "ended", "watch", "noise", "insufficient" (analysis adds "ramping")
    sentence: str
    start: Optional[pd.Timestamp] = None
    periods: int = 0
    magnitude: float = 0.0        # in metric units (value minus central line), signed
    magnitude_pct: float = 0.0    # relative to the central line
    direction: str = ""           # "up" / "down"
    provisional: bool = False
    rules: str = ""               # which rules fired inside the judged window


def _change_point(dev: np.ndarray, lo: int, n: int) -> int:
    """Least-squares single change point in dev[lo:n]: split that minimises the two-mean SSE."""
    best, best_cost = lo, np.inf
    for k in range(lo + 2, n - 1):
        a, b = dev[lo:k], dev[k:n]
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        if len(a) < 2 or len(b) < 2:
            continue
        cost = ((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()
        if cost < best_cost:
            best, best_cost = k, cost
    return best


def narrate(res: XmRResult, metric: str = "the metric", period: str = "week", judge_mask: Optional[np.ndarray] = None,
            min_run: int = 8, min_run_after_r1: int = 3, fmt=None, watch: bool = True) -> Narration:
    """Translate a chart into one of a few plain-English statements.

    judge_mask : which points are "recent" (the review window). A Rule 1 point counts as a one-off
                 only when it falls in the judged window.
    """
    d = res.df
    x, cl = d["x"].values, d["cl"].values
    n = len(d)
    fmt = fmt or (lambda v: f"{v:,.2f}")
    if judge_mask is None:
        judge_mask = np.zeros(n, dtype=bool)
        judge_mask[-min(n, 8):] = True
    usable = ~np.isnan(x) & ~d["excluded"].values
    if not np.isfinite(res.cl) or usable.sum() < 6 or res.n_baseline < 6:
        return Narration("insufficient", f"Not enough usable {period}s to set limits for {metric} "
                                         f"(baseline has {res.n_baseline} points).")
    dev = np.where(usable, x - cl, np.nan)
    side = np.where(np.isnan(dev), 0, np.sign(dev)).astype(int)
    lo_hi = (float(d["lnpl"].iloc[-1]), float(d["unpl"].iloc[-1]))
    # current regime: walk back from the latest usable point; one isolated crossing is bridged
    last = n - 1
    while last >= 0 and side[last] == 0:
        last -= 1
    if last < 0:
        return Narration("insufficient", f"No usable recent {period}s for {metric}.")
    s_last = side[last]
    excl = d["excluded"].values
    L, i = 0, last
    while i >= 0:
        if excl[i]:                      # a known-cause window is a discontinuity: the regime cannot reach across it
            break
        if side[i] == s_last:
            L = last - i + 1
            i -= 1
        elif side[i] == 0:               # missing week: skip
            i -= 1
        elif i - 1 >= 0 and side[i - 1] == s_last and not excl[i - 1]:   # one isolated crossing is bridged
            i -= 1
        else:
            break
    run_start = last - L + 1
    excl_before = np.flatnonzero(excl[:run_start])
    floor = int(excl_before[-1]) + 1 if len(excl_before) else 0
    run = d.iloc[run_start:last + 1]
    r1_in_run = bool(run["r1"].any())
    r2_in_run = bool(run["r2"].any())
    rules_fired = ",".join(r for r in ("r1", "r2", "r3", "r4") if d[r].values[judge_mask].any())
    provisional_last = bool(d["provisional"].iloc[last])
    n_after_r1 = -1
    if r1_in_run:
        first_r1 = run_start + int(np.flatnonzero(run["r1"].values)[0])
        n_after_r1 = last - first_r1
    if (L >= min_run and r2_in_run) or (r1_in_run and n_after_r1 >= min_run_after_r1):
        k = _change_point(dev, max(floor, run_start - 8), last + 1)
        seg = d.iloc[k:last + 1]
        ok_mask = ~np.isnan(seg["x"].values) & ~seg["excluded"].values
        seg_ok = seg[ok_mask]
        start = d.index[k]
        r1_idx = np.flatnonzero(seg["r1"].values)
        if len(r1_idx) and not bool(seg["r1"].iloc[-1]):
            # the excursion outside the limits has ended; describe it, then the level since
            tail = seg.iloc[int(r1_idx[-1]) + 1:]
            tail_ok = tail[~np.isnan(tail["x"].values) & ~tail["excluded"].values]
            if len(tail_ok) >= 2:
                mag = float(tail_ok["x"].mean() - tail_ok["cl"].mean())
                pct = mag / tail_ok["cl"].mean() if tail_ok["cl"].mean() else 0.0
                direction = "up" if mag > 0 else "down"
                first_r1, last_r1 = seg.index[r1_idx[0]], seg.index[r1_idx[-1]]
                span = f"{period} of {first_r1.date()}" if len(r1_idx) == 1 else f"{len(r1_idx)} {period}s, {first_r1.date()} to {last_r1.date()}"
                sent = (f"{metric} was outside the expected range ({span}); "
                        f"since {tail.index[0].date()} it has run {direction} by about {fmt(abs(mag))} ({pct:+.0%}) "
                        f"versus the previous level of {fmt(tail_ok['cl'].mean())}.")
                if provisional_last:
                    sent += " Latest point is provisional (still maturing)."
                return Narration("shift", sent, first_r1, len(tail_ok), mag, pct, direction, provisional_last, rules_fired)
        mag = float(seg_ok["x"].mean() - seg_ok["cl"].mean())
        pct = mag / seg_ok["cl"].mean() if seg_ok["cl"].mean() else 0.0
        direction = "up" if mag > 0 else "down"
        periods = len(seg_ok)
        sent = (f"Something changed in {metric} around {start.date()}: {direction} for {periods} {period}s, "
                f"by about {fmt(abs(mag))} ({pct:+.0%}) versus the previous level of {fmt(seg_ok['cl'].mean())}.")
        if provisional_last:
            sent += " Latest point is provisional (still maturing)."
        return Narration("shift", sent, start, periods, mag, pct, direction, provisional_last, rules_fired)
    judged = d[judge_mask] if len(judge_mask) == n else d.iloc[-3:]
    if judged["r1"].any():
        r1_weeks = judged.index[judged["r1"].values]
        ix = r1_weeks[-1]
        val = float(d.loc[ix, "x"])
        direction = "up" if val > float(d.loc[ix, "cl"]) else "down"
        n_r1 = len(r1_weeks)
        sent = (f"One-off in {metric} on week of {ix.date()}: {fmt(val)} against an expected range of "
                f"{fmt(lo_hi[0])} to {fmt(lo_hi[1])}.")
        if n_r1 > 1:
            sent += f" ({n_r1} such {period}s in the review window, from {r1_weeks[0].date()}.)"
        prov = bool(d.loc[ix, "provisional"])
        if prov:
            sent += " Provisional: this week is still maturing."
        elif ix != d.index[last]:
            sent += f" The {period}s since have come back inside the range."
        return Narration("one_off", sent, ix, 1, val - float(d.loc[ix, "cl"]),
                         (val - float(d.loc[ix, "cl"])) / float(d.loc[ix, "cl"]) if d.loc[ix, "cl"] else 0.0,
                         direction, prov, rules_fired)
    if judged["r2"].any() and not r2_in_run:
        r2_weeks = judged.index[judged["r2"].values]
        ix = r2_weeks[-1]
        where = "above" if float(d.loc[ix, "x"]) > float(d.loc[ix, "cl"]) else "below"
        sent = (f"A sustained run in {metric} ({where} the central line) ended on week of {ix.date()}; "
                f"recent {period}s are back around {fmt(cl[last])}.")
        return Narration("ended", sent, r2_weeks[0], int(len(r2_weeks)), 0.0, 0.0, "up" if where == "above" else "down",
                         provisional_last, rules_fired)
    if watch and d.iloc[-4:][["r3", "r4"]].values.any():
        return Narration("watch", f"Watch {metric}: recent {period}s lean to one side of the expected range "
                                  f"(zone rule), nothing confirmed. Expected range {fmt(lo_hi[0])} to {fmt(lo_hi[1])}.",
                         None, 0, 0.0, 0.0, "", provisional_last, rules_fired)
    return Narration("noise", f"Nothing changed in {metric}: recent {period}s sit inside the expected range of "
                              f"{fmt(lo_hi[0])} to {fmt(lo_hi[1])} around {fmt(cl[last])}. Routine variation.",
                     None, 0, 0.0, 0.0, "", provisional_last, rules_fired)
