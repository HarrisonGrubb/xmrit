"""Paid search XmR: what moved this week, and which inputs moved with it.

Single-file Streamlit app for Streamlit in Snowflake. Paste the whole file into a new Streamlit app in
Snowsight (Projects > Streamlit > + Streamlit App) and run; no extra packages are needed (charts use Altair,
which ships with Streamlit). It also runs locally: ``streamlit run paid_search_xmr.py`` (with a Snowflake connection in secrets.toml) or
``XMR_DEMO=1 streamlit run paid_search_xmr.py`` for synthetic data.

Method: XmR (individuals and moving range) process-behaviour charts at the weekly grain, as in
``notebooks/xmr_business_metrics_colab.ipynb``. Limits are the central line +/- 2.66 x the average moving range;
Wheeler's Rule 1 (point outside the limits) and Rule 2 (eight in a row on one side) are on by default.

Layout of this file
    1. configuration            tables, scope, known-cause windows, settings
    2. XmR core                 limits, detection rules, narration (pure functions)
    3. metric registry          inputs and outputs, numerators and denominators
    4. campaign -> location     name parser now, governed mapping table later
    5. data                     SQL, demo data, calendar, scope aggregation
    6. analysis                 review windows, run every chart, hover context
    7. charts                   Altair renderings (no extra packages)
    8. UI                       main()
"""
from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

alt.data_transformers.disable_max_rows()

# =====================================================================================================
# 1. CONFIGURATION
# =====================================================================================================
HISTORY_TABLE = "RAW_FUNNEL.GOOGLE_PAID_SEARCH.TABLE_GOOGLE_PAID_SEARCH_CAMPAIGN_HISTORY"
FEED_TABLE = "RAW_FUNNEL.GOOGLE_PAID_SEARCH.TABLE_GOOGLE_PAID_SEARCH_CAMPAIGN_FEED"
# Optional governed mapping table (see section 4 for the expected columns). None = derive from campaign names.
LOCATION_MAP_TABLE: Optional[str] = None
# Scope is paid search only. Performance Max and YouTube have different economics and would swamp the inputs.
CAMPAIGN_TYPE = "SEARCH"


@dataclass
class Exclusion:
    """A known-cause window: plotted, kept out of every limit calculation, never flagged."""
    start: date
    end: date
    label: str


# Pre-populated from the data profile (2026-11-29). These are HYPOTHESES for the owner to confirm in the sidebar.
DEFAULT_EXCLUSIONS: List[Exclusion] = [
    Exclusion(date(2026, 6, 8), date(2026, 8, 9),
              "Reporting break: conversions, clicks, eligible impressions and lost-IS all fall for ~8 weeks while spend "
              "continues. Coincides with the feed/history switch-over on 2026-06-01: confirm outage vs export artefact."),
    Exclusion(date(2026, 8, 31), date(2026, 9, 20), "Call-tracking gap (CTM relevant calls 5-50% of normal for three weeks)"),
]
# Phase starts: a baseline never reaches back across one of these dates.
DEFAULT_PHASE_STARTS: List[Tuple[date, str]] = [
    (date(2025, 3, 10), "Conversion tracking step change (new conversion actions added)"),
]


@dataclass
class Settings:
    programs: List[str] = field(default_factory=list)           # empty = all programs
    rules: Tuple[str, ...] = ("r1", "r2")
    judge_weeks: int = 8                                        # the review window (up to 26)
    baseline_weeks: int = 26                                    # weeks before the review window used for limits (up to 78)
    min_weekly_spend: float = 0.0                               # hide entities averaging less than this in the review window
    baseline_end: Optional[date] = None                         # pin the baseline end; None = week before the review window
    trend_mode: str = "off"                                     # off | on  (volume metrics at aggregate scopes only)
    conversion_lag_days: int = 7                                # points younger than this are provisional
    maturity_weeks: int = 52                                    # location age to count as "same-store"
    exclusions: List[Exclusion] = field(default_factory=lambda: list(DEFAULT_EXCLUSIONS))
    phase_starts: List[Tuple[date, str]] = field(default_factory=lambda: list(DEFAULT_PHASE_STARTS))
    min_baseline_points: int = 12

    def cache_key(self) -> str:
        d = asdict(self)
        d["exclusions"] = [(str(e.start), str(e.end)) for e in self.exclusions]
        d["phase_starts"] = [str(p[0]) for p in self.phase_starts]
        return repr(sorted(d.items()))


# =====================================================================================================
# 2. XmR CORE (no Streamlit, no Snowflake)
# =====================================================================================================
XMR_X_CONST = 2.66     # 3 / d2(n=2) = 3 / 1.128
XMR_MR_CONST = 3.268   # D4 for n=2


def detect_signals(dev: np.ndarray, sigma: float, rules: Sequence[str] = ("r1", "r2"), run_length: int = 8) -> Dict[str, np.ndarray]:
    """Wheeler's detection rules on deviations from the central line. NaN never fires and breaks runs."""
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
    """One chart. ``df`` is indexed by week and carries per-point columns (x, cl, limits, rule flags...)."""
    df: pd.DataFrame
    cl: float
    mr_bar: float
    sigma: float
    name: str = ""
    mode: str = "flat"
    slope_per_period: float = 0.0
    n_baseline: int = 0
    notes: List[str] = field(default_factory=list)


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
        provisional: Optional[np.ndarray] = None, rules: Sequence[str] = ("r1", "r2"), run_length: int = 8,
        name: str = "") -> XmRResult:
    """Standard XmR chart. ``baseline`` selects the points that define the limits; limits are extended over all points."""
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
    if not mr_bar > 1e-12 * max(1.0, abs(cl)):                  # constant series: no yardstick for variation
        mr_bar = np.nan
    sigma = XMR_X_CONST * mr_bar / 3.0
    xv = x.values
    flags = detect_signals(xv - cl, sigma, rules, run_length)
    df = _assemble(x.index, xv, mr.values, cl, cl + XMR_X_CONST * mr_bar, cl - XMR_X_CONST * mr_bar, sigma, mr_bar,
                   bmask, flags, excluded, provisional)
    return XmRResult(df, cl, mr_bar, sigma, name, "flat", 0.0, int(bmask.sum()))


def xmr_trend(values: pd.Series, baseline: np.ndarray, excluded: Optional[np.ndarray] = None,
              provisional: Optional[np.ndarray] = None, rules: Sequence[str] = ("r1", "r2"), run_length: int = 8,
              name: str = "") -> XmRResult:
    """Trending XmR (Wheeler's half-average method) on log(values); falls back to flat when not possible."""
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
    if not mr_bar > 1e-9:
        mr_bar = np.nan
    sigma = XMR_X_CONST * mr_bar / 3.0
    flags = detect_signals(resid, sigma, rules, run_length)
    df = _assemble(x.index, x.values, mr_resid, np.exp(cl_y), np.exp(cl_y + XMR_X_CONST * mr_bar),
                   np.exp(cl_y - XMR_X_CONST * mr_bar), sigma, mr_bar, bmask, flags, excluded, provisional)
    return XmRResult(df, float(df["cl"].iloc[-1]), mr_bar, sigma, name, "trend", float(slope), int(bmask.sum()))


@dataclass
class Narration:
    state: str                    # shift | one_off | ended | watch | noise | insufficient (analysis adds ramping)
    sentence: str
    start: Optional[pd.Timestamp] = None
    periods: int = 0
    magnitude: float = 0.0
    magnitude_pct: float = 0.0
    direction: str = ""
    provisional: bool = False
    rules: str = ""


def _change_point(dev: np.ndarray, lo: int, n: int) -> int:
    """Least-squares single change point in dev[lo:n]: the split that minimises the two-mean squared error."""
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
            min_run: int = 8, min_run_after_r1: int = 3, fmt: Optional[Callable] = None, watch: bool = True) -> Narration:
    """One plain-English statement per chart, judged over the review window."""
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
    # A Rule 1 excursion counts as a shift only if the points after it stayed on the same side AND, once the excursion
    # is over, the level since is still displaced by at least one sigma (otherwise it was a one-off that recovered).
    r1_shift = False
    if r1_in_run:
        r1_pos = np.flatnonzero(run["r1"].values)
        first_r1, last_r1 = run_start + int(r1_pos[0]), run_start + int(r1_pos[-1])
        if last - first_r1 >= min_run_after_r1:
            tail_dev = dev[last_r1 + 1:last + 1]
            tail_dev = tail_dev[~np.isnan(tail_dev)]
            r1_shift = len(tail_dev) == 0 or abs(tail_dev.mean()) >= res.sigma
    if (L >= min_run and r2_in_run) or r1_shift:
        k = _change_point(dev, max(floor, run_start - 8), last + 1)
        seg = d.iloc[k:last + 1]
        seg_ok = seg[~np.isnan(seg["x"].values) & ~seg["excluded"].values]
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
                sent = (f"{metric} was outside the expected range ({span}); since {tail.index[0].date()} it has run "
                        f"{direction} by about {fmt(abs(mag))} ({pct:+.0%}) versus the previous level of {fmt(tail_ok['cl'].mean())}.")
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


# =====================================================================================================
# 3. METRIC REGISTRY
# =====================================================================================================
@dataclass(frozen=True)
class Metric:
    """One chartable metric. Rates are ratio-of-sums at whatever scope is charted, never averages of ratios.

    role     input (levers and upstream conditions) | output (what the spend buys)
    kind     volume (additive) | rate
    min_den  weeks whose denominator is below this are blanked rather than charted (rates only)
    matures  Google restates conversions for days after a week closes; such metrics get a provisional last point
    """
    key: str
    label: str
    role: str
    kind: str
    numerator: str
    denominator: Optional[str] = None
    fmt: str = "{:,.0f}"
    good: Optional[str] = None
    min_den: float = 0.0
    description: str = ""
    matures: bool = False

    def format(self, v) -> str:
        try:
            if v is None or (isinstance(v, float) and v != v):
                return "–"
            return self.fmt.format(v)
        except (ValueError, TypeError):
            return str(v)


METRICS: List[Metric] = [
    # ---- inputs: the levers the team actually sets (decision 2026-11-30: budget, pacing, allocation)
    Metric("spend", "Spend ($)", "input", "volume", "cost", None, "${:,.0f}", None, 0, "Weekly cost: what was actually spent."),
    Metric("budget", "Budget capacity ($/wk)", "input", "volume", "budget", None, "${:,.0f}", None, 0,
           "Sum of each day's campaign daily budget over the week: the ceiling you set."),
    Metric("pacing", "Pacing (spend ÷ budget)", "input", "rate", "cost", "budget", "{:.0%}", None, 100,
           "Spend as a share of budget capacity. Near or above 100% means the budget is binding; well below means underdelivery."),
    Metric("alpha_share", "Alpha share of spend", "input", "rate", "cost_alpha", "cost", "{:.0%}", None, 100,
           "Share of the entity's spend in Alpha campaigns."),
    Metric("broad_share", "Beta-Broad share of spend", "input", "rate", "cost_broad", "cost", "{:.0%}", None, 100,
           "Share of the entity's spend in Beta-Broad (and Beta) campaigns."),
    Metric("exact_share", "Beta-Exact share of spend", "input", "rate", "cost_exact", "cost", "{:.0%}", None, 100,
           "Share of the entity's spend in Beta-Exact campaigns."),
    # ---- outputs: what the levers produce in the auction and the funnel
    Metric("eligible_impressions", "Demand (eligible impressions)", "output", "volume", "eligible_impressions", None, "{:,.0f}", None, 0,
           "Google's estimate of auctions you were eligible for: a proxy for local search demand. External; shown as context on other outputs."),
    Metric("impressions", "Impressions", "output", "volume", "impressions", None, "{:,.0f}", None, 0, "Impressions served."),
    Metric("impression_share", "Impression share", "output", "rate", "impressions", "eligible_impressions", "{:.1%}", "up", 2000,
           "Impressions / eligible impressions."),
    Metric("budget_lost_is", "Lost IS (budget)", "output", "rate", "budget_lost_impressions", "eligible_impressions", "{:.1%}", "down", 2000,
           "Share of eligible impressions lost because the budget ran out. Up means the budget binds."),
    Metric("rank_lost_is", "Lost IS (rank)", "output", "rate", "rank_lost_impressions", "eligible_impressions", "{:.1%}", "down", 2000,
           "Share of eligible impressions lost to ad rank (bids, quality). Up means the auction got harder."),
    Metric("top_is_rate", "Top-of-page rate", "output", "rate", "top_impressions", "impressions", "{:.1%}", "up", 500,
           "Share of impressions shown above the organic results."),
    Metric("clicks", "Clicks", "output", "volume", "clicks", None, "{:,.0f}", "up", 0, "Clicks."),
    Metric("ctr", "CTR", "output", "rate", "clicks", "impressions", "{:.2%}", "up", 500, "Clicks / impressions."),
    Metric("cpc", "CPC ($)", "output", "rate", "cost", "clicks", "${:,.2f}", "down", 50, "Cost / clicks."),
    Metric("conversions", "Conversions (Google)", "output", "volume", "conversions", None, "{:,.0f}", "up", 0,
           "Google Ads primary conversions (CONVERSIONS__GOOGLE_ADS).", matures=True),
    Metric("conv_rate", "Conversion rate", "output", "rate", "conversions", "clicks", "{:.1%}", "up", 50,
           "Conversions / clicks.", matures=True),
    Metric("cost_per_conv", "Cost per conversion ($)", "output", "rate", "cost", "conversions", "${:,.2f}", "down", 10,
           "Cost / conversions.", matures=True),
]
CONTEXT_KEYS = [m.key for m in METRICS if m.role == "input"] + ["eligible_impressions"]   # what the output tooltips mention
METRIC_BY_KEY: Dict[str, Metric] = {m.key: m for m in METRICS}
INPUT_METRICS: List[Metric] = [m for m in METRICS if m.role == "input"]
OUTPUT_METRICS: List[Metric] = [m for m in METRICS if m.role == "output"]
ADDITIVE_COLUMNS: List[str] = sorted({m.numerator for m in METRICS} | {m.denominator for m in METRICS if m.denominator})
VARIANT_COST = {"cost_alpha": "alpha", "cost_broad": "broad", "cost_exact": "exact"}


# =====================================================================================================
# 4. CAMPAIGN -> LOCATION MAPPING
# =====================================================================================================
# Expected governed mapping table (one row per campaign and location it serves):
#   CAMPAIGN_ID TEXT, LOCATION_ID TEXT, LOCATION_NAME TEXT, ALLOCATION_WEIGHT FLOAT (1.0 = all of the campaign;
#   a campaign shared by two hospitals carries two rows of 0.5), EFFECTIVE_FROM DATE (nullable), EFFECTIVE_TO DATE (nullable)
_PROGRAM_TOKENS = {"VEG", "NBS", "PM", "PYT", "YT"}
_TIER_RE = re.compile(r"^(Tier\d+|20\d\d|YEAR)$", re.IGNORECASE)
_VARIANT_TOKENS = {"alpha", "beta", "beta-broad", "beta-exact", "brand", "exact/phrase", "symptomssurgery", "vrc", "vvc", "vcs",
                   "nonskippable", "reach", "denovo", "old", "new", "combined", "shared", "newlaunch", "expansion", "rebrand", "template"}
_VARIANT_VALUES = {"alpha", "beta-broad", "beta-exact", "beta", "brand", "exact/phrase", "vrc", "vvc", "vcs"}
PROGRAM_LABEL = {"NBS": "Search (non-brand)", "PM": "Performance Max", "PYT": "YouTube (new launch)", "YT": "YouTube (brand)", "OTHER": "Other"}


@dataclass
class ParsedCampaign:
    program: str
    location_key: str       # normalised, e.g. "chandleraz"; "" when not location-bound
    location_name: str      # display spelling, e.g. "ChandlerAZ"
    variant: str
    shared: bool
    is_new_launch: bool


def parse_campaign_name(name: str) -> ParsedCampaign:
    """``VEG_NBS_Tier2_ChandlerAZ_Beta-Broad`` -> program NBS, location chandleraz, variant Beta-Broad.

    Drop the program tokens, the tier/year token and the variant tokens; what remains is the location.
    A ``/`` in the location means a shared campaign; ``WashingtonDC_Georgetown/HStreet`` keeps the city prefix on both sides.
    """
    raw = (name or "").strip()
    tokens = [t.strip() for t in raw.split("_") if t.strip()]
    if not tokens or tokens[0].upper() != "VEG":
        return ParsedCampaign("OTHER", "", "", "", False, False)
    program = tokens[1].upper() if len(tokens) > 1 and tokens[1].upper() in _PROGRAM_TOKENS else "NBS"
    rest = [t for t in tokens[1:] if t.upper() not in _PROGRAM_TOKENS]
    rest = [t for t in rest if not _TIER_RE.match(t)]
    is_new = any(t.lower() in {"new", "newlaunch", "denovo"} for t in rest)
    variant_parts = [t for t in rest if t.lower() in _VARIANT_TOKENS]
    loc_parts = [t for t in rest if t.lower() not in _VARIANT_TOKENS]
    variant = next((t for t in reversed(variant_parts) if t.lower() in _VARIANT_VALUES), "")
    location_name = "_".join(loc_parts)
    shared = "/" in location_name
    if shared:
        left, right = location_name.split("/", 1)
        if "_" in left and "_" not in right:
            location_name = f"{left}/{left.rsplit('_', 1)[0]}_{right}"
    key = re.sub(r"[^a-z0-9/]", "", location_name.lower())
    if "template" in raw.lower():
        key, location_name = "", ""
    return ParsedCampaign(program, key, location_name, variant, shared, is_new)


def derive_location_map(campaigns: pd.DataFrame) -> pd.DataFrame:
    """Provisional mapping from campaign names. Shared campaigns get one row per side at 0.5 weight (a placeholder)."""
    rows: List[dict] = []
    display: Dict[str, str] = {}
    for cid, cname in campaigns[["campaign_id", "campaign_name"]].drop_duplicates("campaign_id").itertuples(index=False):
        p = parse_campaign_name(cname)
        if not p.location_key:
            rows.append(dict(campaign_id=cid, location_id="(unmapped)", location_name="(unmapped)", allocation_weight=1.0,
                             program=p.program, variant=p.variant, shared=False, is_new_launch=p.is_new_launch))
            continue
        sides = p.location_key.split("/") if p.shared else [p.location_key]
        names = p.location_name.split("/") if p.shared else [p.location_name]
        for side, nm in zip(sides, names):
            display.setdefault(side, nm)
            rows.append(dict(campaign_id=cid, location_id=side, location_name=display[side], allocation_weight=1.0 / len(sides),
                             program=p.program, variant=p.variant, shared=p.shared, is_new_launch=p.is_new_launch))
    out = pd.DataFrame(rows)
    out["map_source"] = "derived from campaign names"
    return out


# =====================================================================================================
# 5. DATA: SQL, demo data, calendar, scope aggregation
# =====================================================================================================
RAW_COLUMNS = {
    "cost": "COST__GOOGLE_ADS",
    "budget": "CAMPAIGN_DAILY_BUDGET__GOOGLE_ADS",
    "impressions": "IMPRESSIONS__GOOGLE_ADS",
    "clicks": "CLICKS__GOOGLE_ADS",
    "conversions": "CONVERSIONS__GOOGLE_ADS",
    "eligible_impressions": "TOTAL_ELIGIBLE_IMPRESSIONS__ESTIMATED__GOOGLE_ADS",
    "budget_lost_impressions": "TOTAL_BUDGET_LOST_IMPRESSIONS__ESTIMATED__GOOGLE_ADS",
    "rank_lost_impressions": "TOTAL_RANK_LOST_IMPRESSIONS__ESTIMATED__GOOGLE_ADS",
    "top_impressions": "TOTAL_TOP_IMPRESSIONS__GOOGLE_ADS",
}
DIM_COLUMNS = ["DATE", "CAMPAIGN_ID__GOOGLE_ADS", "CAMPAIGN__GOOGLE_ADS", "CAMPAIGN_TYPE__GOOGLE_ADS",
               "CAMPAIGN_STATUS__GOOGLE_ADS", "BIDDING_STRATEGY_TYPE__GOOGLE_ADS", "START_DATE_CAMPAIGN__GOOGLE_ADS"]


def weekly_sql(history_table: str = HISTORY_TABLE, feed_table: str = FEED_TABLE, campaign_type: str = CAMPAIGN_TYPE) -> str:
    """Weekly x campaign aggregation. HISTORY strictly before the feed's first date, FEED from there on (the feed is a full
    daily refresh with restated conversions; the history's tail is a stale snapshot). Weeks start on Monday."""
    cols = ", ".join(DIM_COLUMNS + list(RAW_COLUMNS.values()))
    sums = ",\n       ".join(f"SUM({raw}) AS {alias}" for alias, raw in RAW_COLUMNS.items())
    return f"""
WITH src AS (
    SELECT {cols} FROM {history_table}
    WHERE DATE < (SELECT MIN(DATE) FROM {feed_table}) AND CAMPAIGN_TYPE__GOOGLE_ADS = '{campaign_type}'
    UNION ALL
    SELECT {cols} FROM {feed_table}
    WHERE CAMPAIGN_TYPE__GOOGLE_ADS = '{campaign_type}'
)
SELECT DATEADD('day', -(DAYOFWEEKISO(DATE) - 1), DATE)::DATE AS week_start,
       CAMPAIGN_ID__GOOGLE_ADS AS campaign_id,
       MAX(CAMPAIGN__GOOGLE_ADS) AS campaign_name,
       MAX(CAMPAIGN_TYPE__GOOGLE_ADS) AS campaign_type,
       MAX(CAMPAIGN_STATUS__GOOGLE_ADS) AS campaign_status,
       MAX(BIDDING_STRATEGY_TYPE__GOOGLE_ADS) AS bidding_strategy,
       MIN(START_DATE_CAMPAIGN__GOOGLE_ADS) AS campaign_start_date,
       COUNT(DISTINCT DATE) AS days_in_week,
       {sums}
FROM src
GROUP BY 1, 2
"""


def status_sql(feed_table: str = FEED_TABLE) -> str:
    return f"SELECT MAX(DATE) AS max_date, MIN(DATE) AS feed_start FROM {feed_table}"


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]
    df["week_start"] = pd.to_datetime(df["week_start"])
    df["campaign_start_date"] = pd.to_datetime(df["campaign_start_date"], errors="coerce")
    df["campaign_id"] = df["campaign_id"].astype(str)
    for c in RAW_COLUMNS:
        # a NULL on an exported row is a zero (paused campaigns report NULL cost); absent weeks become NaN later
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float).fillna(0.0)
    return df


def load_weekly_snowflake(session) -> Tuple[pd.DataFrame, Dict[str, object]]:
    df = session.sql(weekly_sql()).to_pandas()
    stt = session.sql(status_sql()).to_pandas()
    stt.columns = [c.lower() for c in stt.columns]
    status = dict(max_date=pd.to_datetime(stt["max_date"].iloc[0]).date(),
                  feed_start=pd.to_datetime(stt["feed_start"].iloc[0]).date(), source="snowflake")
    return _normalise(df), status


def demo_weekly(seed: int = 7, n_locations: int = 36, weeks: int = 106) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Synthetic weekly x campaign frame in the SQL's shape, with known injected events: location 'Demoville00TX'
    budget-capped from week 92 (spend held 20% below demand, lost-IS budget up, conversions down, demand unchanged);
    'Springfield01CA' Alpha paused for 4 weeks from week 96; enterprise growth from openings."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(date.today() - timedelta(days=date.today().weekday() + 1))
    week_starts = pd.date_range(end=end - pd.Timedelta(days=6), periods=weeks, freq="7D")
    states = ["TX", "CA", "FL", "NY", "IL", "MA", "AZ", "CO", "WA", "GA"]
    towns = ["Demoville", "Springfield", "Riverton", "Fairview", "Oakridge", "Lakeside", "Hillcrest", "Maplewood", "Brookside", "Kingston"]
    rows = []
    for i in range(n_locations):
        loc = f"{towns[i % 10]}{i:02d}{states[i % 10]}"
        opened = week_starts[0] - pd.Timedelta(weeks=int(rng.integers(0, 60))) if i < n_locations - 6 else week_starts[int(rng.integers(20, 90))]
        plateau = rng.lognormal(np.log(4000), 0.35)
        for variant, share in (("Alpha", 0.6), ("Beta-Broad", 0.4)):
            cid = f"demo{i:03d}{variant[0]}"
            name = f"VEG_NBS_Tier3_{loc}_{variant}"
            for w in week_starts:
                age = (w - opened).days / 7
                if age < 0:
                    continue
                capped = loc.startswith("Demoville00") and w >= week_starts[92]
                paused = loc.startswith("Springfield01") and variant == "Alpha" and week_starts[96] <= w < week_starts[100]
                uncapped = plateau * share * (1 - np.exp(-max(age, 0.5) / 8)) * rng.lognormal(0, 0.06)
                spend = plateau * share * 0.80 * rng.lognormal(0, 0.04) if capped else uncapped   # the cap holds spend down
                if paused:
                    spend = 0.0
                cpc = rng.lognormal(np.log(9), 0.05)
                ctr = 0.08 * rng.lognormal(0, 0.05)
                clicks = spend / cpc
                impressions = clicks / ctr
                # demand does not care about our budget: eligible impressions follow the uncapped path
                eligible = (uncapped / cpc / ctr) / (0.55 * rng.lognormal(0, 0.04)) if not paused else 0.0
                rank_lost = eligible * 0.25 * rng.lognormal(0, 0.05)
                budget_lost = max(eligible - impressions - rank_lost, 0.0)
                conv_rate = 0.25 * rng.lognormal(0, 0.08)
                budget_cap = plateau * share * 0.85 if capped else uncapped * 1.15
                rows.append(dict(
                    week_start=w, campaign_id=cid, campaign_name=name, campaign_type="SEARCH", campaign_status="PAUSED" if paused else "ENABLED",
                    bidding_strategy="MAXIMIZE_CONVERSIONS", campaign_start_date=opened, days_in_week=7,
                    cost=spend, budget=budget_cap if not paused else plateau * share * 1.15, impressions=impressions, clicks=clicks,
                    conversions=clicks * conv_rate, eligible_impressions=eligible, budget_lost_impressions=budget_lost,
                    rank_lost_impressions=rank_lost, top_impressions=impressions * 0.7))
    df = pd.DataFrame(rows)
    status = dict(max_date=(week_starts[-1] + pd.Timedelta(days=6)).date(), feed_start=week_starts[-26].date(), source="demo")
    return _normalise(df), status


def complete_weeks(df: pd.DataFrame, max_date: date) -> pd.DatetimeIndex:
    """Weeks whose Sunday is strictly before the latest loaded day (the loaded day itself may be partial)."""
    weeks = pd.DatetimeIndex(sorted(df["week_start"].unique()))
    return weeks[(weeks + pd.Timedelta(days=6)) < pd.Timestamp(max_date)]


def provisional_weeks(weeks: pd.DatetimeIndex, max_date: date, lag_days: int) -> np.ndarray:
    """Weeks whose last day is within ``lag_days`` of the latest loaded day: conversions still maturing."""
    cutoff = pd.Timestamp(max_date) - pd.Timedelta(days=lag_days)
    return np.asarray((weeks + pd.Timedelta(days=6)) > cutoff)


def attach_mapping(weekly: pd.DataFrame, cmap: pd.DataFrame) -> pd.DataFrame:
    """Join the mapping (possibly many rows per campaign) and apply allocation weights to the additive columns.
    Also flags 'no spend' weeks: a campaign with zero spend that had spend in any of the previous 4 weeks (a pause)."""
    m = cmap[["campaign_id", "location_id", "location_name", "allocation_weight", "program", "variant", "shared", "is_new_launch"]]
    out = weekly.merge(m, on="campaign_id", how="left")
    out["location_id"] = out["location_id"].fillna("(unmapped)")
    out["location_name"] = out["location_name"].fillna("(unmapped)")
    out["allocation_weight"] = out["allocation_weight"].fillna(1.0)
    out["program"] = out["program"].fillna("OTHER")
    v = out["variant"].fillna("").str.lower()
    vclass = np.where(v == "alpha", "alpha", np.where(v.isin(["beta-broad", "beta"]), "broad", np.where(v == "beta-exact", "exact", "other")))
    out["variant_class"] = vclass
    for col, cls in VARIANT_COST.items():
        out[col] = np.where(vclass == cls, out["cost"], 0.0)
    out = out.sort_values(["campaign_id", "week_start"])
    prior = out.groupby("campaign_id")["cost"].transform(lambda s: s.shift(1).rolling(4, min_periods=1).max())
    out["no_spend"] = (out["cost"] <= 0) & (prior > 0)
    out["had_spend"] = (out["cost"] > 0) | out["no_spend"]
    for c in ADDITIVE_COLUMNS:
        out[c] = out[c] * out["allocation_weight"]
    return out


def aggregate(mapped: pd.DataFrame, level: str, weeks: pd.DatetimeIndex, judge_start: pd.Timestamp,
              maturity_weeks: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sum additive columns by (entity, week) for one scope level: enterprise | program | location | campaign.
    Returns (long frame, entity table with age and ramping flag)."""
    df = mapped[mapped["week_start"].isin(weeks)].copy()
    if level == "enterprise":
        starts = df.groupby("location_id")["campaign_start_date"].min()
        mature = starts[starts <= judge_start - pd.Timedelta(weeks=maturity_weeks)].index
        df["entity_id"] = np.where(df["location_id"].isin(mature), "same_store", "new")
        all_ = df.copy()
        all_["entity_id"] = "all"
        df = pd.concat([all_, df])
        names = {"all": "All locations", "same_store": f"Same-store (locations open ≥{maturity_weeks} wks)",
                 "new": f"New locations (<{maturity_weeks} wks)"}
        df["entity_name"] = df["entity_id"].map(names)
    elif level == "program":
        df["entity_id"] = df["program"]
        df["entity_name"] = df["program"].map(lambda p: PROGRAM_LABEL.get(p, p))
    elif level == "location":
        df["entity_id"] = df["location_id"]
        df["entity_name"] = df["location_name"]
    elif level == "campaign":
        for c in ADDITIVE_COLUMNS:          # a campaign's own series must not be weight-split
            df[c] = df[c] / df["allocation_weight"]
        df = df.drop_duplicates(["campaign_id", "week_start"])
        df["entity_id"] = df["campaign_id"]
        df["entity_name"] = df["campaign_name"]
    else:
        raise ValueError(level)
    agg = df.groupby(["entity_id", "entity_name", "week_start"], as_index=False).agg(
        **{c: (c, "sum") for c in ADDITIVE_COLUMNS}, no_spend_campaigns=("no_spend", "sum"), active_campaigns=("had_spend", "sum"))
    entities = (df.groupby(["entity_id", "entity_name"])
                  .agg(first_week=("week_start", "min"), start_date=("campaign_start_date", "min"),
                       spend_total=("cost", "sum"), n_campaigns=("campaign_id", "nunique")).reset_index())
    entities["start_date"] = entities["start_date"].fillna(entities["first_week"])
    entities["age_weeks"] = ((judge_start - entities["start_date"]).dt.days // 7).astype(int)
    entities["ramping"] = entities["age_weeks"] < maturity_weeks
    if level == "enterprise":
        entities["ramping"] = entities["entity_id"] == "new"
    return agg, entities


def entity_frames(agg: pd.DataFrame, weeks: pd.DatetimeIndex) -> Dict[str, pd.DataFrame]:
    """Pre-slice the aggregate once: entity_id -> frame on the full week index."""
    cols = ADDITIVE_COLUMNS + ["no_spend_campaigns", "active_campaigns"]
    return {ent: g.set_index("week_start")[cols].reindex(weeks).astype(float) for ent, g in agg.groupby("entity_id")}


def series_from_frame(g: pd.DataFrame, numerator: str, denominator: Optional[str], min_den: float = 0.0) -> pd.Series:
    """Metric series for one entity frame (NaN where absent or below the denominator floor)."""
    num = g[numerator]
    if denominator is None:
        return num
    den = g[denominator]
    return (num / den.where(den > 0)).where(den >= min_den)


# =====================================================================================================
# 6. ANALYSIS
# =====================================================================================================
STATE_ORDER = {"shift": 0, "one_off": 1, "ended": 2, "watch": 3, "ramping": 4, "noise": 5, "insufficient": 6}
STATE_LABEL = {"shift": "Shift", "one_off": "One-off", "ended": "Ended run", "watch": "Watch", "ramping": "Ramping",
               "noise": "Noise", "insufficient": "n/a"}
TREND_SCOPES = {"enterprise", "program"}


@dataclass
class Windows:
    weeks: pd.DatetimeIndex
    judge: np.ndarray
    baseline: np.ndarray
    excluded: np.ndarray
    provisional: np.ndarray
    judge_start: pd.Timestamp
    baseline_start: pd.Timestamp
    baseline_end: pd.Timestamp
    phase_note: str = ""


def build_windows(weeks: pd.DatetimeIndex, settings: Settings, provisional: np.ndarray) -> Windows:
    """Review window = last K complete weeks; baseline = the B weeks before it (or ending at the pinned date), never
    reaching back across a phase start; excluded weeks are known causes."""
    n = len(weeks)
    judge = np.zeros(n, dtype=bool)
    judge[-settings.judge_weeks:] = True
    judge_start = weeks[max(0, n - settings.judge_weeks)]
    if settings.baseline_end is not None:
        b_end_idx = int(np.searchsorted(weeks, pd.Timestamp(settings.baseline_end), side="right")) - 1
        b_end_idx = max(0, min(b_end_idx, n - settings.judge_weeks - 1))
    else:
        b_end_idx = n - settings.judge_weeks - 1
    b_start_idx = max(0, b_end_idx - settings.baseline_weeks + 1)
    note = ""
    for p_date, p_label in sorted(settings.phase_starts):
        p = pd.Timestamp(p_date)
        if weeks[b_start_idx] < p <= weeks[b_end_idx]:
            b_start_idx = int(np.searchsorted(weeks, p, side="left"))
            note = f"baseline starts at phase '{p_label}' ({p_date})"
    baseline = np.zeros(n, dtype=bool)
    baseline[b_start_idx:b_end_idx + 1] = True
    excluded = np.zeros(n, dtype=bool)
    for e in settings.exclusions:
        s, t = pd.Timestamp(e.start), pd.Timestamp(e.end)
        excluded |= np.asarray((weeks + pd.Timedelta(days=6)) >= s) & np.asarray(weeks <= t)
    return Windows(weeks, judge, baseline, excluded, provisional, judge_start, weeks[b_start_idx], weeks[b_end_idx], note)


def run_chart(values: pd.Series, metric: Metric, level: str, win: Windows, settings: Settings, entity_name: str) -> Tuple[XmRResult, Narration]:
    use_trend = metric.kind == "volume" and settings.trend_mode == "on" and level in TREND_SCOPES
    prov = win.provisional if metric.matures else np.zeros(len(win.provisional), dtype=bool)
    res = (xmr_trend if use_trend else xmr)(values, win.baseline, win.excluded, prov, settings.rules, 8, metric.label)
    res.notes.append(f"limits from {win.baseline_start.date()} to {win.baseline_end.date()} "
                     f"({res.n_baseline} points{', trend-adjusted' if res.mode == 'trend' else ''})")
    nar = narrate(res, f"{metric.label} · {entity_name}", "week", win.judge, fmt=metric.format)
    return res, nar


def run_level(entities: pd.DataFrame, frames: Dict[str, pd.DataFrame], level: str, win: Windows, settings: Settings,
              metrics: List[Metric]) -> Tuple[Dict[Tuple[str, str], XmRResult], pd.DataFrame]:
    """Every (entity, metric) chart plus a one-row-per-chart summary table, ranked by state then size of change."""
    results: Dict[Tuple[str, str], XmRResult] = {}
    rows: List[dict] = []
    for ent in entities.itertuples(index=False):
        g = frames.get(ent.entity_id)
        if g is None:
            continue
        for m in metrics:
            vals = series_from_frame(g, m.numerator, m.denominator, m.min_den)
            if vals.notna().sum() < settings.min_baseline_points:
                continue
            res, nar = run_chart(vals, m, level, win, settings, ent.entity_name)
            if ent.ramping and nar.state in ("shift", "one_off", "ended", "watch"):
                nar = Narration("ramping", f"{ent.entity_name} is {int(ent.age_weeks)} weeks old: still ramping, so standard limits "
                                           f"do not apply (a cohort chart is the right tool). Not counted as a signal.",
                                nar.start, nar.periods, nar.magnitude, nar.magnitude_pct, nar.direction, nar.provisional, nar.rules)
            results[(ent.entity_id, m.key)] = res
            d = res.df
            judged = d[win.judge]
            latest = judged["x"].dropna()
            latest_val = float(latest.iloc[-1]) if len(latest) else np.nan
            latest_cl = float(judged["cl"].iloc[-1]) if len(judged) else np.nan
            usable_j = judged[~np.isnan(judged["x"].values) & ~judged["excluded"].values]
            delta_sum = float((usable_j["x"] - usable_j["cl"]).sum()) if m.kind == "volume" and len(usable_j) else np.nan
            sig_j = judged["signal"].values
            new_this_week = bool(len(sig_j) and sig_j[-1] and not sig_j[:-1].any())
            rows.append(dict(
                entity_id=ent.entity_id, entity=ent.entity_name, metric_key=m.key, metric=m.label, role=m.role,
                state=nar.state, state_label=STATE_LABEL[nar.state], direction=nar.direction, magnitude_pct=nar.magnitude_pct,
                since=nar.start.date() if nar.start is not None else None, periods=nar.periods, rules=nar.rules,
                latest=latest_val, central_line=latest_cl, latest_vs_cl_pct=(latest_val - latest_cl) / latest_cl if latest_cl else np.nan,
                signal_weeks=int(judged["signal"].sum()), provisional=nar.provisional,
                low_volume=bool(m.kind == "volume" and np.isfinite(res.cl) and res.cl < 5), narration=nar.sentence,
                ramping=bool(ent.ramping), age_weeks=int(ent.age_weeks), latest_fmt=m.format(latest_val), cl_fmt=m.format(latest_cl),
                delta_sum=delta_sum, new_this_week=new_this_week))
    table = pd.DataFrame(rows)
    if len(table):
        table["_order"] = table["state"].map(STATE_ORDER)
        table["_mag"] = table["magnitude_pct"].abs().fillna(0)
        table = table.sort_values(["_order", "_mag"], ascending=[True, False]).drop(columns=["_order", "_mag"])
    return results, table


def input_context(results: Dict[Tuple[str, str], XmRResult], entity_id: str, frame: pd.DataFrame,
                  weeks: pd.DatetimeIndex, metrics: List[Metric]) -> Dict[pd.Timestamp, List[str]]:
    """Per week: the input metrics that fired a rule for this entity, plus campaigns with no spend (pauses)."""
    ctx: Dict[pd.Timestamp, List[str]] = {w: [] for w in weeks}
    for m in metrics:
        if m.key not in CONTEXT_KEYS:
            continue
        res = results.get((entity_id, m.key))
        if res is None:
            continue
        d = res.df
        for w, row in d[d["signal"]].iterrows():
            rules = "+".join(r.upper() for r in ("r1", "r2", "r3", "r4") if row[r])
            arrow = "▲" if row["x"] > row["cl"] else "▼"
            pct = (row["x"] - row["cl"]) / row["cl"] if row["cl"] else 0
            ctx[w].append(f"{m.label} {arrow} {pct:+.0%} ({rules})")
    if frame is not None and "no_spend_campaigns" in frame:
        for w, k, a in zip(frame.index, frame["no_spend_campaigns"].values, frame["active_campaigns"].values):
            if k and k > 0:
                ctx[w].append(f"No spend (paused?) in {int(k)} of {int(a)} campaigns")
    return ctx


def context_text(ctx: Dict[pd.Timestamp, List[str]], weeks: pd.DatetimeIndex) -> Tuple[List[str], List[str]]:
    """Tooltip text per week: (this week's input context, last week's entries not already listed this week)."""
    this_out, prev_out = [], []
    for i, w in enumerate(weeks):
        this = ctx.get(w, [])
        this_out.append(" · ".join(this) if this else "no input signals")
        prev = []
        if i > 0:
            seen = {s.split(" ▲")[0].split(" ▼")[0] for s in this}
            prev = [s for s in ctx.get(weeks[i - 1], []) if s.split(" ▲")[0].split(" ▼")[0] not in seen]
        prev_out.append(" · ".join(prev) if prev else "")
    return this_out, prev_out


def _conv_outcome(st: Dict[str, str]) -> str:
    c = st.get("conversions")
    return "conversions up" if c == "up" else "conversions down" if c == "down" else "conversions held"


PLAYBOOK = [
    # (name, test(st, extra), headline, action(st)). st maps metric_key -> direction for shift/one-off states. First match wins,
    # so the order is causal priority: a lever we moved, then demand, then the auction, then the funnel, then allocation.
    ("paused", lambda st, x: x.get("no_spend_latest", 0) > 0 and st.get("spend") == "down",
     "Campaign(s) paused: spend dropped to zero",
     lambda st: "Confirm the pause is intended; if not, re-enable. Expect conversions to recover with spend."),
    ("budget_cut_binding", lambda st, x: st.get("spend") == "down" and st.get("budget_lost_is") == "up",
     "Spend was cut and the budget now binds: losing impression share to budget",
     lambda st: ("Restore the budget if the cut was not intended; " + _conv_outcome(st) + " so far.")),
    ("lever_cut", lambda st, x: st.get("spend") == "down",
     "Spend was cut",
     lambda st: ("Conversions held: an efficiency gain; consider moving the freed budget to a budget-capped location."
                 if st.get("conversions") != "down" else
                 "Conversions fell with it: restore the budget if the cut was not intended.")),
    ("budget_capped", lambda st, x: st.get("budget_lost_is") == "up" and st.get("eligible_impressions") != "down",
     "Budget is binding: losing impression share to budget while demand holds or grows",
     lambda st: "Raise daily budgets, or move budget from the lower-converting variant; " + _conv_outcome(st) + " so far."),
    ("demand_down", lambda st, x: st.get("eligible_impressions") == "down" and st.get("conversions") == "down",
     "Demand fell: fewer eligible searches, conversions followed",
     lambda st: "No account-side lever; check seasonality or local events before cutting budget."),
    ("demand_up_unmet", lambda st, x: st.get("eligible_impressions") == "up" and st.get("impression_share") == "down",
     "Demand rose but impression share fell: capacity is not keeping up",
     lambda st: "Raise budgets or bids to capture the extra searches; " + _conv_outcome(st) + " so far."),
    ("auction_harder", lambda st, x: st.get("rank_lost_is") == "up" or (st.get("cpc") == "up" and st.get("impression_share") == "down"),
     "Auction got more expensive: rank-lost share or CPC up",
     lambda st: "Review bids, quality score and search terms; consider shifting toward Beta-Exact. " + _conv_outcome(st).capitalize() + "."),
    ("conv_rate_down", lambda st, x: st.get("conv_rate") == "down" and st.get("clicks") != "down",
     "Clicks hold but conversions fall",
     lambda st: "Check call handling, landing pages and conversion tracking before touching spend."),
    ("efficiency_down", lambda st, x: st.get("cost_per_conv") == "up" and st.get("conversions") != "up",
     "Paying more per conversion for the same or fewer conversions",
     lambda st: "Review allocation across Alpha / Beta, search terms and negatives; consider trimming the weakest variant."),
    ("scale_working", lambda st, x: st.get("spend") == "up" and st.get("conversions") == "up",
     "Spend increase is converting",
     lambda st: "Keep scaling while cost per conversion holds; set the next checkpoint."),
    ("scale_not_working", lambda st, x: st.get("spend") == "up" and st.get("conversions") != "up",
     "Spend increase is not converting yet",
     lambda st: "Pull back to the previous level or reallocate; check where the extra spend went."),
    ("efficiency_up", lambda st, x: st.get("conversions") == "up" and st.get("spend") != "up",
     "More conversions for the same spend",
     lambda st: "Consider raising budget while efficiency holds."),
    ("allocation_changed", lambda st, x: any(st.get(k) for k in ("alpha_share", "broad_share", "exact_share")),
     "Allocation across Alpha / Beta changed",
     lambda st: "Confirm the reallocation was intended; " + _conv_outcome(st) + " so far."),
]


def network_moves(table: pd.DataFrame, min_share: float = 0.5, min_entities: int = 3) -> pd.DataFrame:
    """Metrics that moved the same way at most entities in the review window: one decision, not one per entity.
    Returns metric_key, metric, direction, n_moved, n_entities, share."""
    if table.empty:
        return pd.DataFrame(columns=["metric_key", "metric", "direction", "n_moved", "n_entities", "share"])
    base = table[~table["ramping"]]
    n_ent = base["entity_id"].nunique()
    sig = base[base["state"].isin(("shift", "one_off")) & base["direction"].ne("")]
    rows = []
    for (mk, mlabel, direction), g in sig.groupby(["metric_key", "metric", "direction"]):
        n = g["entity_id"].nunique()
        if n_ent >= min_entities and n / n_ent >= min_share:
            rows.append(dict(metric_key=mk, metric=mlabel, direction=direction, n_moved=n, n_entities=n_ent, share=n / n_ent))
    return pd.DataFrame(rows).sort_values("share", ascending=False) if rows else pd.DataFrame(columns=["metric_key", "metric", "direction", "n_moved", "n_entities", "share"])


def diagnose(entity_rows: pd.DataFrame, no_spend_latest: int = 0, network: Optional[pd.DataFrame] = None) -> Tuple[str, str, str, str]:
    """Map an entity's chart states to a playbook line. Local moves (not shared with most entities) are tried first.
    Returns (pattern, headline, action, scope) with scope in {local, network-wide, mixed, none}."""
    moves = {r.metric_key: r.direction for r in entity_rows.itertuples() if r.state in ("shift", "one_off") and r.direction}
    net = set()
    if network is not None and len(network):
        net = {(r.metric_key, r.direction) for r in network.itertuples()}
    local = {k: v for k, v in moves.items() if (k, v) not in net}
    extra = {"no_spend_latest": no_spend_latest}

    def run(st):
        for name, test, headline, action in PLAYBOOK:
            try:
                if test(st, extra):
                    return name, headline, action(st)
            except Exception:
                continue
        return None

    hit = run(local) if local else None
    if hit:
        scope = "local" if len(local) == len(moves) else "mixed"
        return hit[0], hit[1], hit[2], scope
    hit = run(moves) if moves else None
    if hit:
        return hit[0], hit[1] + " (network-wide pattern)", hit[2], "network-wide"
    if moves:
        return "unclear", "Signals without a clear pattern", "Open the drill-down and read the input context on the output charts.", "local" if local else "network-wide"
    return "none", "Nothing changed", "No action; routine variation.", "none"


def priorities(table: pd.DataFrame, frames: Dict[str, pd.DataFrame], latest_week: pd.Timestamp,
               network: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per entity with a signal: diagnosis, scope, conversions and spend versus expected over the review window."""
    if network is None:
        network = network_moves(table)
    net = {(r.metric_key, r.direction) for r in network.itertuples()} if len(network) else set()
    rows = []
    for ent_id, sub in table.groupby("entity_id"):
        sig = sub[sub["state"].isin(("shift", "one_off", "ended"))]
        g = frames.get(ent_id)
        no_spend = 0
        if g is not None and latest_week in g.index and not np.isnan(g.loc[latest_week, "no_spend_campaigns"]):
            no_spend = int(g.loc[latest_week, "no_spend_campaigns"])
        if sig.empty and no_spend == 0:
            continue
        pattern, headline, action, scope = diagnose(sub, no_spend, network)
        conv = sub[sub["metric_key"] == "conversions"]
        spend = sub[sub["metric_key"] == "spend"]
        arrow = lambda d: "▲" if d == "up" else "▼" if d == "down" else "•"
        local_moves = [f"{r.metric} {arrow(r.direction)}" for r in sig.itertuples() if (r.metric_key, r.direction) not in net]
        n_net = sum(1 for r in sig.itertuples() if (r.metric_key, r.direction) in net)
        rows.append(dict(
            entity_id=ent_id, entity=sub["entity"].iloc[0], pattern=pattern, scope=scope, headline=headline, action=action,
            conversions_vs_expected=float(conv["delta_sum"].iloc[0]) if len(conv) else np.nan,
            spend_vs_expected=float(spend["delta_sum"].iloc[0]) if len(spend) else np.nan,
            new_this_week=bool(sig["new_this_week"].any()) if len(sig) else False,
            signals=int(len(sig)), network_moves=n_net, ramping=bool(sub["ramping"].iloc[0]),
            local_moves=", ".join(local_moves) + (f"  (+{no_spend} campaign(s) with no spend)" if no_spend else ""),
            metrics_moving=", ".join(f"{r.metric} {arrow(r.direction)}" for r in sig.itertuples()),
        ))
    out = pd.DataFrame(rows)
    if len(out):
        out["_rank"] = out["conversions_vs_expected"].abs().fillna(0) + out["new_this_week"].astype(int) * 1e-6
        out = out.sort_values(["ramping", "_rank"], ascending=[True, False]).drop(columns="_rank")
    return out


def state_grid(table: pd.DataFrame, metrics: List[Metric]) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame()
    g = table.pivot_table(index="entity", columns="metric", values="state", aggfunc="first")
    return g[[m.label for m in metrics if m.label in g.columns]]


def paused_campaigns(mapped: pd.DataFrame, week: pd.Timestamp) -> pd.DataFrame:
    """Campaigns with no spend in ``week`` that spent in the previous 4 weeks, with their last spend week."""
    w = mapped[(mapped["week_start"] == week) & mapped["no_spend"]][["campaign_id", "campaign_name", "location_name", "campaign_status"]]
    if w.empty:
        return w
    last = mapped[(mapped["cost"] > 0) & (mapped["week_start"] < week)].groupby("campaign_id")["week_start"].max().rename("last_spend_week")
    return w.drop_duplicates("campaign_id").merge(last, on="campaign_id", how="left").sort_values("location_name")


# =====================================================================================================
# 7. CHARTS (Altair: ships with Streamlit, so nothing to install in Snowflake)
# =====================================================================================================
PAL = dict(series="#2a78d6", mr="#eb6834", cl="#0b0b0b", limit="#52514e", baseline="#cde2fb", excluded="#898781",
           r1="#d03b3b", r2="#6250d6", r3="#fab219", r4="#ec835a")
RULE_LABEL = {"r1": "Rule 1: outside limits", "r2": "Rule 2: 8+ run", "r3": "Rule 3: 3 of 4 beyond 1σ", "r4": "Rule 4: 2 of 3 beyond 2σ"}
RULE_SHAPE = {"r1": "cross", "r2": "square", "r3": "triangle-up", "r4": "diamond"}
STATE_COLORS = {"shift": "#e07070", "one_off": "#f5b89a", "ended": "#fde7a8", "watch": "#fde7a8", "ramping": "#cde2fb",
                "noise": "#dfe9d8", "insufficient": "#f1f0ec"}


def _spans(mask: np.ndarray, weeks: pd.DatetimeIndex, kind: str) -> List[dict]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append(dict(start=weeks[i], end=weeks[j] + pd.Timedelta(days=7), kind=kind))
            i = j + 1
        else:
            i += 1
    return out


def xmr_figure(res: XmRResult, metric: Metric, title: str, hover_context: Optional[Tuple[List[str], List[str]]] = None,
               show_mr: bool = True, height: int = 300, subtitle: str = ""):
    """Altair XmR chart: value line and points (hollow = provisional), central line, dashed limits, shaded baseline,
    grey known-cause windows, one marker shape per rule, and a tooltip that carries the input context on output charts."""
    d = res.df
    weeks = d.index
    fmt = metric.format
    df = pd.DataFrame({
        "week": weeks, "value": d["x"].values, "cl": d["cl"].values, "unpl": d["unpl"].values, "lnpl": d["lnpl"].values,
        "mr": d["mr"].values, "mr_cl": d["mr_cl"].values, "mr_url": d["mr_url"].values,
        "week of": [w.strftime("%Y-%m-%d") for w in weeks],
        "value ": [fmt(v) for v in d["x"].values],
        "expected": [f"{fmt(lo)} to {fmt(hi)} (centre {fmt(c)})" for lo, hi, c in zip(d["lnpl"].values, d["unpl"].values, d["cl"].values)],
        "note": np.where(d["provisional"].values, "provisional (still maturing)", np.where(d["excluded"].values, "excluded (known cause)", "")),
        "fill": np.where(d["provisional"].values, "white", PAL["series"]),
    })
    tooltip = [alt.Tooltip("week of:N"), alt.Tooltip("value :N", title="value"), alt.Tooltip("expected:N"), alt.Tooltip("note:N")]
    if hover_context is not None:
        df["input context"] = hover_context[0]
        df["previous week"] = hover_context[1]
        tooltip += [alt.Tooltip("input context:N"), alt.Tooltip("previous week:N")]
    yfmt = ".0%" if metric.fmt.endswith("%}") else ("$,.0f" if metric.fmt.startswith("$") else ",.0f")
    x = alt.X("week:T", title=None)
    base = alt.Chart(df)
    spans = pd.DataFrame(_spans(d["baseline"].values, weeks, "baseline") + _spans(d["excluded"].values, weeks, "excluded"))
    layers = []
    if len(spans):
        layers.append(alt.Chart(spans).mark_rect(opacity=0.35).encode(
            x=alt.X("start:T"), x2="end:T",
            color=alt.Color("kind:N", scale=alt.Scale(domain=["baseline", "excluded"], range=[PAL["baseline"], PAL["excluded"]]), legend=None)))
    layers += [
        base.mark_line(strokeDash=[5, 4], color=PAL["limit"], size=1).encode(x=x, y="unpl:Q"),
        base.mark_line(strokeDash=[5, 4], color=PAL["limit"], size=1).encode(x=x, y="lnpl:Q"),
        base.mark_line(color=PAL["cl"], size=1.3).encode(x=x, y="cl:Q"),
        base.mark_line(color=PAL["series"], size=1.5).encode(x=x, y=alt.Y("value:Q", title=metric.label, axis=alt.Axis(format=yfmt))),
        base.mark_point(size=42, filled=True, opacity=1, stroke=PAL["series"], strokeWidth=1.5).encode(
            x=x, y="value:Q", fill=alt.Fill("fill:N", scale=None), tooltip=tooltip),
    ]
    # rule markers sit on top of the value points, so they carry the same tooltip plus the rule name
    sig_parts = []
    for r in ("r1", "r2", "r3", "r4"):
        m = d[r].values & ~np.isnan(d["x"].values)
        if m.any():
            part = df.loc[m].copy()
            part["rule"] = RULE_LABEL[r]
            sig_parts.append(part)
    if sig_parts:
        sig = pd.concat(sig_parts)
        present = [RULE_LABEL[r] for r in ("r1", "r2", "r3", "r4") if RULE_LABEL[r] in set(sig["rule"])]
        layers.append(alt.Chart(sig).mark_point(size=120, filled=True, opacity=1, stroke="white", strokeWidth=1).encode(
            x=x, y="value:Q", tooltip=[alt.Tooltip("rule:N")] + tooltip,
            shape=alt.Shape("rule:N", scale=alt.Scale(domain=present, range=[RULE_SHAPE[r] for r in ("r1", "r2", "r3", "r4") if RULE_LABEL[r] in present]),
                            legend=alt.Legend(title=None, orient="bottom")),
            color=alt.Color("rule:N", scale=alt.Scale(domain=present, range=[PAL[r] for r in ("r1", "r2", "r3", "r4") if RULE_LABEL[r] in present]), legend=None)))
    title_kw = dict(anchor="start", fontSize=14)
    if subtitle:
        title_kw.update(subtitle=subtitle, subtitleFontSize=11, subtitleColor="#52514e")
    top = alt.layer(*layers).properties(width="container", height=height, title=alt.TitleParams(title, **title_kw))
    if not show_mr:
        return top
    mr_panel = alt.layer(
        base.mark_line(color=PAL["mr"], size=1).encode(x=x, y=alt.Y("mr:Q", title="moving range")),
        base.mark_point(color=PAL["mr"], size=14).encode(x=x, y="mr:Q", tooltip=[alt.Tooltip("week of:N"), alt.Tooltip("mr:Q", title="mR", format=",.3g")]),
        base.mark_line(color=PAL["cl"], size=1).encode(x=x, y="mr_cl:Q"),
        base.mark_line(strokeDash=[5, 4], color=PAL["limit"], size=1).encode(x=x, y="mr_url:Q"),
    ).properties(width="container", height=max(90, height // 3))
    return alt.vconcat(top, mr_panel, spacing=4).resolve_scale(x="shared")


def state_heatmap(grid: pd.DataFrame, narr: Dict[tuple, str], title: str):
    """Entity x metric grid of states; hover shows the narration sentence."""
    long = grid.reset_index().melt(id_vars="entity", var_name="metric", value_name="state")
    long["state"] = long["state"].fillna("insufficient")
    long["narration"] = [narr.get((e, m), "") for e, m in zip(long["entity"], long["metric"])]
    long["state label"] = long["state"].map(STATE_LABEL)
    order = list(STATE_COLORS)
    chart = alt.Chart(long).mark_rect(stroke="white", strokeWidth=2).encode(
        x=alt.X("metric:N", sort=list(grid.columns), title=None, axis=alt.Axis(orient="top", labelAngle=-35, labelLimit=160, labelOverlap=False)),
        y=alt.Y("entity:N", sort=list(grid.index), title=None, axis=alt.Axis(labelLimit=220, labelOverlap=False)),
        color=alt.Color("state:N", scale=alt.Scale(domain=order, range=[STATE_COLORS[k] for k in order]),
                        legend=alt.Legend(title=None, orient="bottom", labelExpr="{'shift':'Shift','one_off':'One-off','ended':'Ended run','watch':'Watch','ramping':'Ramping','noise':'Noise','insufficient':'n/a'}[datum.label]")),
        tooltip=[alt.Tooltip("entity:N"), alt.Tooltip("metric:N"), alt.Tooltip("state label:N", title="state"), alt.Tooltip("narration:N")],
    ).properties(width="container", height=max(220, 24 * len(grid.index) + 60),
                 title=alt.TitleParams(title, anchor="start", fontSize=14))
    return chart


# =====================================================================================================
# 8. UI
# =====================================================================================================
LEVELS = {"enterprise": "Enterprise (all / same-store / new)", "program": "Program", "location": "Location", "campaign": "Campaign"}


def get_session():
    """Snowpark session: native in Streamlit in Snowflake, st.connection locally, else None (demo data)."""
    try:
        from snowflake.snowpark.context import get_active_session  # type: ignore
        return get_active_session()
    except Exception:
        pass
    try:
        return st.connection("snowflake").session()
    except Exception:
        return None


@st.cache_data(ttl=6 * 3600, show_spinner="Loading weekly campaign data from Snowflake…")
def load_data(source: str):
    if source == "demo":
        return demo_weekly()
    session = get_session()
    if session is None:
        raise RuntimeError("No Snowflake session available")
    return load_weekly_snowflake(session)


@st.cache_data(ttl=6 * 3600)
def load_mapping(campaigns: pd.DataFrame, table: Optional[str]):
    """Governed mapping table if configured and readable, else derive from campaign names."""
    derived = derive_location_map(campaigns)
    if table:
        session = get_session()
        if session is not None:
            try:
                m = session.sql(f"SELECT * FROM {table}").to_pandas()
                m.columns = [c.lower() for c in m.columns]
                m["campaign_id"] = m["campaign_id"].astype(str)
                keep = derived.drop(columns=["location_id", "location_name", "allocation_weight", "map_source"]).drop_duplicates("campaign_id")
                out = m.merge(keep, on="campaign_id", how="left")
                out["map_source"] = table
                return out
            except Exception as e:
                st.warning(f"Mapping table {table} not readable ({e}); deriving locations from campaign names.")
    return derived


@st.cache_data(show_spinner="Computing charts…")
def compute(level: str, settings_key: str, scope_hash: int, max_entities: int, _scope: pd.DataFrame, _settings: Settings, _win: Windows):
    agg, entities = aggregate(_scope, level, _win.weeks, _win.judge_start, _settings.maturity_weeks)
    alive = agg[agg["week_start"] >= _win.judge_start].groupby("entity_id")["cost"].sum()
    keep = alive[(alive > 0) & (alive / max(1, int(_win.judge.sum())) >= _settings.min_weekly_spend)].index
    entities = entities[entities["entity_id"].isin(keep)].sort_values("spend_total", ascending=False)
    if level == "campaign" and max_entities:
        entities = entities.head(max_entities)
    frames = entity_frames(agg[agg["entity_id"].isin(entities["entity_id"])], _win.weeks)
    results, table = run_level(entities, frames, level, _win, _settings, METRICS)
    return entities, frames, results, table


def _plot(chart):
    """st.altair_chart with the width argument this Streamlit version understands."""
    try:
        major, minor = (int(v) for v in st.__version__.split(".")[:2])
    except Exception:
        major, minor = 1, 0
    if (major, minor) >= (1, 49):
        st.altair_chart(chart, width="stretch")
    else:
        st.altair_chart(chart, use_container_width=True)


def _md(text: str) -> str:
    """Escape dollar signs so Streamlit's markdown does not render them as LaTeX."""
    return str(text).replace("$", "\\$")


def _metric_table(t: pd.DataFrame, role: str) -> pd.DataFrame:
    cols = ["entity", "metric", "state_label", "direction", "since", "periods", "latest_fmt", "cl_fmt", "latest_vs_cl_pct", "rules", "provisional", "low_volume"]
    tt = t[t["role"] == role][cols].rename(columns={"state_label": "state", "latest_fmt": "latest", "cl_fmt": "central line",
                                                     "latest_vs_cl_pct": "latest vs CL (%)", "periods": "weeks", "low_volume": "low volume"}).copy()
    tt["latest vs CL (%)"] = (tt["latest vs CL (%)"] * 100).round(1)
    return tt


def main():
    st.set_page_config(page_title="Paid search XmR", page_icon="📈", layout="wide")
    source = "demo" if os.environ.get("XMR_DEMO") == "1" else "snowflake"
    try:
        weekly, status = load_data(source)
    except Exception as e:
        st.warning(f"Snowflake not reachable ({e}). Showing synthetic demo data.")
        weekly, status = load_data("demo")
    cmap = load_mapping(weekly[["campaign_id", "campaign_name"]].drop_duplicates(), LOCATION_MAP_TABLE)
    mapped = attach_mapping(weekly, cmap)

    # ---------------------------------------------------------------- sidebar
    with st.sidebar:
        st.title("Paid search XmR")
        st.caption(f"Data to **{status['max_date']}** · source: {status['source']} · feed from {status['feed_start']} · "
                   f"campaign type: {CAMPAIGN_TYPE}")
        st.subheader("Scope")
        programs_all = sorted(mapped["program"].dropna().unique().tolist())
        programs = st.multiselect("Programs", programs_all, default=[], format_func=lambda p: PROGRAM_LABEL.get(p, p),
                                  help="Empty = all programs.")
        level = st.radio("Level", list(LEVELS), format_func=LEVELS.get, index=2)
        loc_options = (mapped.groupby(["location_id", "location_name"])["cost"].sum().sort_values(ascending=False).reset_index())
        loc_filter = st.multiselect("Locations (filter, any level)", loc_options["location_id"].tolist(), default=[],
                                    format_func=dict(zip(loc_options["location_id"], loc_options["location_name"])).get,
                                    help="Empty = all. With locations selected, every tab shows only entities inside them; "
                                         "at Campaign level that is the campaigns of those locations.")
        camp_pool = mapped[mapped["location_id"].isin(loc_filter)] if loc_filter else mapped
        camp_options = camp_pool.groupby(["campaign_id", "campaign_name"])["cost"].sum().sort_values(ascending=False).reset_index()
        camp_filter = st.multiselect("Campaigns (filter)", camp_options["campaign_id"].tolist(), default=[],
                                     format_func=dict(zip(camp_options["campaign_id"], camp_options["campaign_name"])).get)
        min_spend = st.number_input("Hide entities below this average weekly spend ($)", 0, 100000, 0, step=100,
                                    help="Averaged over the review window. Small entities produce noisy rates.")
        max_entities = 0
        if level == "campaign":
            max_entities = int(st.number_input("Campaigns to analyse (largest by spend)", 20, 1000, 150, step=10))

        st.subheader("Review window and limits")
        judge_weeks = st.slider("Review window (complete weeks)", 4, 26, 8)
        baseline_weeks = st.slider("Baseline length (weeks before the window)", 12, 78, 26,
                                   help="Up to 1.5 years. A long baseline is steadier but slower to notice a changed level; "
                                        "known-cause windows and phase starts still apply.")
        pin = st.toggle("Pin the baseline end date", value=False,
                        help="Off: the baseline is the weeks just before the review window and moves forward each week. "
                             "On: limits stay anchored until someone decides to move them.")
        baseline_end = None
        if pin:
            baseline_end = st.date_input("Baseline ends on", value=status["max_date"] - timedelta(weeks=judge_weeks + 1))
        sensitive = st.toggle("Sensitive rules (add Rules 3 and 4)", value=False,
                              help="Default is Wheeler's Rule 1 plus the 8-point run rule. Zone rules find smaller shifts at the cost of more false alarms.")
        trend_on = st.toggle("Trend-adjust volume metrics (enterprise / program)", value=False,
                             help="Log-linear baseline (Wheeler's half-average method). Off by default: fragile when growth is uneven.")
        lag_days = st.number_input("Conversion maturity lag (days)", 0, 21, 7,
                                   help="Conversion weeks ending within this many days of the latest load are drawn hollow and called provisional.")
        maturity_weeks = st.number_input("Same-store maturity (weeks since first campaign)", 26, 104, 52)
        with st.expander("Known-cause windows (excluded from limits)", expanded=False):
            st.caption("Pre-filled from the data profile; confirm, edit or delete. Nothing is auto-detected at run time.")
            ex_df = pd.DataFrame([dict(start=e.start, end=e.end, label=e.label) for e in DEFAULT_EXCLUSIONS])
            ex_df = st.data_editor(ex_df, num_rows="dynamic", use_container_width=True, hide_index=True,
                                   column_config={"start": st.column_config.DateColumn("start"), "end": st.column_config.DateColumn("end")})
            st.caption("Phase starts (a baseline never reaches back across one):")
            ph_df = pd.DataFrame([dict(start=p[0], label=p[1]) for p in DEFAULT_PHASE_STARTS])
            ph_df = st.data_editor(ph_df, num_rows="dynamic", use_container_width=True, hide_index=True,
                                   column_config={"start": st.column_config.DateColumn("start")})

    exclusions = [Exclusion(pd.Timestamp(r.start).date(), pd.Timestamp(r.end).date(), str(r.label))
                  for r in ex_df.dropna(subset=["start", "end"]).itertuples()]
    phases = [(pd.Timestamp(r.start).date(), str(r.label)) for r in ph_df.dropna(subset=["start"]).itertuples()]
    settings = Settings(programs=programs, rules=("r1", "r2", "r3", "r4") if sensitive else ("r1", "r2"),
                        judge_weeks=judge_weeks, baseline_weeks=baseline_weeks, baseline_end=baseline_end,
                        trend_mode="on" if trend_on else "off", conversion_lag_days=int(lag_days),
                        maturity_weeks=int(maturity_weeks), exclusions=exclusions, phase_starts=phases,
                        min_weekly_spend=float(min_spend))

    # ---------------------------------------------------------------- compute
    scope = mapped[mapped["program"].isin(settings.programs)] if settings.programs else mapped
    if loc_filter:
        scope = scope[scope["location_id"].isin(loc_filter)]
    if camp_filter:
        scope = scope[scope["campaign_id"].isin(camp_filter)]
    filters_active = bool(loc_filter or camp_filter)
    if scope.empty:
        st.error("No campaigns match the scope filters.")
        st.stop()
    weeks = complete_weeks(scope, status["max_date"])
    if len(weeks) < settings.judge_weeks + settings.min_baseline_points:
        st.error("Not enough complete weeks for a review window plus a baseline.")
        st.stop()
    win = build_windows(weeks, settings, provisional_weeks(weeks, status["max_date"], settings.conversion_lag_days))
    scope_hash = int(pd.util.hash_pandas_object(scope[["campaign_id", "week_start", "cost"]]).sum())
    entities, frames, results, table = compute(level, settings.cache_key(), scope_hash, max_entities, scope, settings, win)

    # ---------------------------------------------------------------- header
    latest_week = weeks[-1]
    st.title("What moved in paid search?")
    st.caption(f"Latest complete week: **{latest_week.date()} to {(latest_week + pd.Timedelta(days=6)).date()}** · "
               f"review window: last {settings.judge_weeks} weeks · limits from **{win.baseline_start.date()} to {win.baseline_end.date()}**"
               + (f" · {win.phase_note}" if win.phase_note else "")
               + f" · rules: {'1+2+3+4' if sensitive else '1+2'} · {len(entities)} {LEVELS[level].split(' ')[0].lower()} entities · "
               f"mapping: {cmap['map_source'].iloc[0]}")
    if (win.excluded & win.baseline).any():
        st.info(f"{int((win.excluded & win.baseline).sum())} baseline weeks fall inside known-cause windows and are excluded from the limits.")

    tab_prio, tab_over, tab_in, tab_out, tab_drill, tab_about = st.tabs(["Priorities", "Overview", "Inputs", "Outputs", "Drill-down", "Method & data"])

    def subtitle(res, m):
        return "; ".join(res.notes) + (f" · min denominator {m.min_den:g}" if m.min_den else "")

    def render_charts(role: str, with_context: bool, max_charts: int, only_signals: bool):
        sub = table[table["role"] == role]
        if only_signals:
            sub = sub[sub["state"].isin(["shift", "one_off", "ended", "watch"])]
        if sub.empty:
            st.success("Nothing to show: no signals in the review window." if only_signals else "No charts.")
            return
        for shown, r in enumerate(sub.itertuples()):
            if shown >= max_charts:
                st.caption(f"{len(sub) - shown} more not shown; raise the chart limit or narrow the scope.")
                break
            res, m = results[(r.entity_id, r.metric_key)], METRIC_BY_KEY[r.metric_key]
            ctx = context_text(input_context(results, r.entity_id, frames.get(r.entity_id), win.weeks, METRICS), win.weeks) if with_context else None
            st.markdown(_md(f"**{r.entity} · {m.label}** — {STATE_LABEL[r.state]}: {r.narration}"))
            _plot(xmr_figure(res, m, f"{m.label} · {r.entity}", hover_context=ctx, subtitle=subtitle(res, m)))

    with tab_prio:
        st.markdown("One line per entity with a signal in the review window, **ranked by conversions versus expected** over the window "
                    "(what the charts' central lines predicted minus what happened). The headline is a playbook pattern matched from the "
                    "chart states; treat it as a hypothesis to check in the drill-down, not a verdict.")
        network = network_moves(table)
        if len(network) and level != "campaign" or (len(network) and level == "campaign"):
            st.markdown("**Network-wide this window** — moved the same way at half or more of the entities; one decision, not one per entity:")
            st.markdown(_md("  ·  ".join(f"**{r.metric} {'▲' if r.direction == 'up' else '▼'}** ({r.n_moved} of {r.n_entities})" for r in network.itertuples())))
        prio = priorities(table, frames, latest_week, network)
        if prio.empty:
            st.success("No entity has a signal in the review window.")
        else:
            show = prio[~prio["ramping"]].copy()
            show["conversions vs expected"] = show["conversions_vs_expected"].round(0)
            show["spend vs expected ($)"] = show["spend_vs_expected"].round(0)
            show["new this week"] = show["new_this_week"].map({True: "✓", False: ""})
            st.dataframe(show[["entity", "scope", "headline", "action", "conversions vs expected", "spend vs expected ($)", "new this week",
                               "local_moves", "network_moves"]]
                         .rename(columns={"local_moves": "local moves", "network_moves": "network moves (n)"}),
                         use_container_width=True, hide_index=True, height=min(600, 40 + 36 * len(show)))
            n_ramp = int(prio["ramping"].sum())
            if n_ramp:
                st.caption(f"{n_ramp} ramping entities (younger than the maturity threshold) are listed last on the Overview and not ranked here.")
            st.markdown("**Top five, with the charts that matter for each**")
            for r in show.head(5).itertuples():
                with st.expander(f"{r.entity} — {r.headline} ({r.conversions_vs_expected:+,.0f} conversions vs expected)", expanded=False):
                    st.markdown(_md(f"**Suggested action:** {r.action}  \n**Local moves:** {r.local_moves or 'none'}  \n"
                                    f"**Network-wide moves at this entity:** {r.network_moves}"))
                    ctx = context_text(input_context(results, r.entity_id, frames.get(r.entity_id), win.weeks, METRICS), win.weeks)
                    keys = ["conversions", "cost_per_conv", "spend", "budget_lost_is", "pacing", "eligible_impressions"]
                    cols = st.columns(2)
                    for i, k in enumerate([k for k in keys if (r.entity_id, k) in results]):
                        m = METRIC_BY_KEY[k]
                        with cols[i % 2]:
                            _plot(xmr_figure(results[(r.entity_id, k)], m, m.label, hover_context=ctx if m.role == "output" else None,
                                             show_mr=False, height=220))

    with tab_over:
        c1, c2, c3, c4 = st.columns(4)
        sig = table[table["state"].isin(["shift", "one_off", "ended"])] if len(table) else table
        c1.metric("Charts", len(table))
        c2.metric("Sustained shifts", int((table["state"] == "shift").sum()) if len(table) else 0)
        c3.metric("One-offs / ended runs", int(table["state"].isin(["one_off", "ended"]).sum()) if len(table) else 0)
        c4.metric("Signals: inputs / outputs", f"{int((sig['role'] == 'input').sum())} / {int((sig['role'] == 'output').sum())}" if len(sig) else "0 / 0")
        st.markdown("**State grid** — one cell per entity and metric, judged over the review window. Hover for the sentence. "
                    "Inputs are the left block, outputs the right.")
        if len(table):
            grid = state_grid(table, INPUT_METRICS + OUTPUT_METRICS)
            narr = {(r.entity, r.metric): r.narration for r in table.itertuples()}
            if len(grid.index) > 60:
                st.caption(f"Showing the 60 largest of {len(grid.index)} entities by spend; use Drill-down for the rest.")
                top = entities.sort_values("spend_total", ascending=False)["entity_name"].head(60)
                grid = grid.loc[[e for e in top if e in grid.index]]
            _plot(state_heatmap(grid, narr, "State per entity and metric over the review window"))
            st.markdown("**Executive summary** — every sustained shift, one-off and ended run, in plain words:")
            for r in sig.head(40).itertuples():
                st.markdown(_md(f"- {'🟥' if r.state == 'shift' else '🟧'} **{r.entity} · {r.metric}** — {r.narration}"))
        paused = paused_campaigns(scope, latest_week)
        st.markdown(f"**Campaigns with no spend in the latest complete week** ({len(paused)}) — context, not signals: "
                    "a pause explains a drop and is listed in the hover text of the affected entity.")
        if len(paused):
            st.dataframe(paused, use_container_width=True, hide_index=True)

    with tab_in:
        st.markdown("Inputs are the levers you set: spend, budget capacity, pacing (spend ÷ budget) and the allocation of spend across "
                    "Alpha / Beta-Broad / Beta-Exact. Ranked by state, then size of change.")
        only_sig = st.toggle("Only entities and metrics with a signal", value=not filters_active, key="in_only")
        max_c = st.number_input("Max charts", 1, 60, 12, key="in_max")
        st.dataframe(_metric_table(table, "input"), use_container_width=True, hide_index=True)
        render_charts("input", with_context=False, max_charts=int(max_c), only_signals=only_sig)

    with tab_out:
        st.markdown("Outputs are everything the levers produce: demand captured, impression share and where it was lost, clicks, CTR, CPC, "
                    "Google conversions, conversion rate and cost per conversion. **Hover over a point** to see which levers (and demand) "
                    "moved for the same entity that week or the week before, and whether any of its campaigns had no spend.")
        only_sig_o = st.toggle("Only entities and metrics with a signal", value=not filters_active, key="out_only")
        max_o = st.number_input("Max charts", 1, 60, 12, key="out_max")
        st.dataframe(_metric_table(table, "output"), use_container_width=True, hide_index=True)
        render_charts("output", with_context=True, max_charts=int(max_o), only_signals=only_sig_o)

    with tab_drill:
        ent_names = entities["entity_name"].tolist()
        chosen = st.selectbox("Entity", ent_names, index=0 if ent_names else None)
        if chosen:
            ent_id = entities.loc[entities["entity_name"] == chosen, "entity_id"].iloc[0]
            sub = table[table["entity_id"] == ent_id]
            ctx = context_text(input_context(results, ent_id, frames.get(ent_id), win.weeks, METRICS), win.weeks)
            left, right = st.columns(2)
            with left:
                st.markdown("#### Inputs")
                for r in sub[sub["role"] == "input"].itertuples():
                    res, m = results[(r.entity_id, r.metric_key)], METRIC_BY_KEY[r.metric_key]
                    _plot(xmr_figure(res, m, f"{m.label} — {STATE_LABEL[r.state]}", show_mr=False, height=300, subtitle=subtitle(res, m)))
            with right:
                st.markdown("#### Outputs (hover for input context)")
                for r in sub[sub["role"] == "output"].itertuples():
                    res, m = results[(r.entity_id, r.metric_key)], METRIC_BY_KEY[r.metric_key]
                    _plot(xmr_figure(res, m, f"{m.label} — {STATE_LABEL[r.state]}", hover_context=ctx, show_mr=False, height=300,
                                     subtitle=subtitle(res, m)))
            st.markdown("#### Narration")
            for r in sub.itertuples():
                st.markdown(_md(f"- **{r.metric}** — {r.narration}"))

    with tab_about:
        st.markdown("""
#### How to read a chart
- **Central line** = the average of the baseline weeks; **dashed lines** = natural process limits at ± 2.66 × the average
  moving range. Together they are the *expected range* if nothing changes. The shaded band is the baseline; grey windows
  are known causes excluded from the limits; hollow points are provisional (conversions still maturing).
- **Rule 1** (red ×): a week outside the limits. **Rule 2** (violet square): eight or more weeks on one side of the central
  line. Rules 3 and 4 (zone rules) are off by default.
- **States**: *Shift* = a sustained change, dated by a least-squares change point (an excursion that has recovered is
  described as such); *One-off* = week(s) outside the limits not sustained; *Ended run* = an 8-week run that finished inside
  the review window; *Watch* = zone rules only; *Ramping* = the entity is younger than the maturity threshold, so standard
  limits do not apply; *Noise* = routine variation, no explanation owed.
- **Rates** (CTR, CPC, impression share, conversion rate, cost per conversion) are ratios of weekly sums; weeks whose
  denominator is below the metric's floor are blanked rather than charted.
- **Inputs vs outputs**: inputs are the levers you set (spend, budget capacity, pacing, allocation across Alpha / Beta-Broad /
  Beta-Exact); everything else, including demand, is an output. The Priorities tab matches the pattern of states across an
  entity's charts to a short playbook (budget-capped, demand fell, auction harder, conversion rate down, efficiency down,
  scale-up working or not, allocation changed) and ranks entities by conversions versus expected in the review window.
- **Paused campaigns** (no spend after spending in the previous four weeks) are context: listed on the Overview tab and in the
  hover text of the entity they belong to; a zero week still counts as a Rule 1 signal because it is a real change.

#### Metric registry
""")
        st.dataframe(pd.DataFrame([dict(key=m.key, label=m.label, role=m.role, kind=m.kind, numerator=m.numerator,
                                        denominator=m.denominator or "", min_denominator=m.min_den, matures=m.matures,
                                        description=m.description) for m in METRICS]), use_container_width=True, hide_index=True)
        st.markdown("#### Campaign → location mapping (current)")
        st.caption("Derived from campaign names until a governed mapping table is set in LOCATION_MAP_TABLE at the top of this file "
                   "(columns: CAMPAIGN_ID, LOCATION_ID, LOCATION_NAME, ALLOCATION_WEIGHT, EFFECTIVE_FROM, EFFECTIVE_TO). "
                   "Shared campaigns (A/B) are split 50/50 as a placeholder.")
        st.dataframe(cmap.sort_values(["location_id", "campaign_id"]), use_container_width=True, hide_index=True, height=300)
        st.markdown("#### SQL")
        st.code(weekly_sql(), language="sql")


def _running_under_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__" or _running_under_streamlit():
    main()
