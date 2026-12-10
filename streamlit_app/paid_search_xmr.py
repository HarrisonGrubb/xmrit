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
    5. data                     SQL, demo data, calendar, scope aggregation, change events
    6. analysis                 review windows, run every chart, hover context
    6b. decomposition           funnel stage and entity contributions (pure functions)
    6c. change events           per-entity roll-up, the moving-range rule for meaningful budget changes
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
    stage    funnel stage the metric belongs to: impressions | clicks | conversions | cost ("" = not charted in the funnel)
    scale    multiplier on a rate (1000 for cost per thousand impressions); cancels in every ratio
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
    stage: str = ""
    scale: float = 1.0

    def format(self, v) -> str:
        try:
            if v is None or (isinstance(v, float) and v != v):
                return "–"
            return self.fmt.format(v)
        except (ValueError, TypeError):
            return str(v)


METRICS: List[Metric] = [
    # ---- inputs: the levers the team actually sets (decision 2026-11-30: budget, pacing, allocation).
    # Spend is also the first cost-stage chart of the funnel (REDESIGN.md); budget, pacing and allocation leave in step 3.
    Metric("spend", "Spend ($)", "input", "volume", "cost", None, "${:,.0f}", None, 0, "Weekly cost: what was actually spent.", stage="cost"),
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
    # ---- outputs: the funnel. Stage 1 impressions (demand × share), 2 clicks, 3 conversions, 4 cost per action.
    Metric("eligible_impressions", "Demand (eligible impressions)", "output", "volume", "eligible_impressions", None, "{:,.0f}", None, 0,
           "Google's estimate of auctions you were eligible for: a proxy for local search demand. External; shown as context on other outputs.",
           stage="impressions"),
    Metric("impression_share", "Impression share", "output", "rate", "impressions", "eligible_impressions", "{:.1%}", "up", 2000,
           "Impressions / eligible impressions.", stage="impressions"),
    Metric("impressions", "Impressions", "output", "volume", "impressions", None, "{:,.0f}", None, 0, "Impressions served.", stage="impressions"),
    Metric("budget_lost_is", "Lost IS (budget)", "output", "rate", "budget_lost_impressions", "eligible_impressions", "{:.1%}", "down", 2000,
           "Share of eligible impressions lost because the budget ran out. Up means the budget binds.", stage="impressions"),
    Metric("rank_lost_is", "Lost IS (rank)", "output", "rate", "rank_lost_impressions", "eligible_impressions", "{:.1%}", "down", 2000,
           "Share of eligible impressions lost to ad rank (bids, quality). Up means the auction got harder.", stage="impressions"),
    Metric("top_is_rate", "Top-of-page rate", "output", "rate", "top_impressions", "impressions", "{:.1%}", "up", 500,
           "Share of impressions shown above the organic results."),
    Metric("ctr", "CTR", "output", "rate", "clicks", "impressions", "{:.2%}", "up", 500, "Clicks / impressions.", stage="clicks"),
    Metric("clicks", "Clicks", "output", "volume", "clicks", None, "{:,.0f}", "up", 0, "Clicks.", stage="clicks"),
    Metric("conv_rate", "Conversion rate", "output", "rate", "conversions", "clicks", "{:.1%}", "up", 50,
           "Conversions / clicks.", matures=True, stage="conversions"),
    Metric("conversions", "Conversions (Google)", "output", "volume", "conversions", None, "{:,.0f}", "up", 0,
           "Google Ads primary conversions (CONVERSIONS__GOOGLE_ADS).", matures=True, stage="conversions"),
    Metric("cpm", "Cost per 1,000 impressions ($)", "output", "rate", "cost", "impressions", "${:,.2f}", "down", 500,
           "Cost / impressions × 1,000: the price of an impression in the auction. Base factor of CPC and cost per conversion.",
           stage="cost", scale=1000.0),
    Metric("cpc", "CPC ($)", "output", "rate", "cost", "clicks", "${:,.2f}", "down", 50, "Cost / clicks.", stage="cost"),
    Metric("cost_per_conv", "Cost per conversion ($)", "output", "rate", "cost", "conversions", "${:,.2f}", "down", 10,
           "Cost / conversions.", matures=True, stage="cost"),
]
CONTEXT_KEYS = [m.key for m in METRICS if m.role == "input"] + ["eligible_impressions"]   # what the output tooltips mention
METRIC_BY_KEY: Dict[str, Metric] = {m.key: m for m in METRICS}
INPUT_METRICS: List[Metric] = [m for m in METRICS if m.role == "input"]
OUTPUT_METRICS: List[Metric] = [m for m in METRICS if m.role == "output"]
FUNNEL_KEYS: List[str] = [m.key for m in METRICS if m.stage]            # the eleven funnel charts plus the two lost-share explainers
ADDITIVE_COLUMNS: List[str] = sorted({m.numerator for m in METRICS} | {m.denominator for m in METRICS if m.denominator})
VARIANT_COST = {"cost_alpha": "alpha", "cost_broad": "broad", "cost_exact": "exact"}
TACTIC_LABEL = {"alpha": "Alpha", "broad": "Beta-Broad", "exact": "Beta-Exact", "other": "Other / unclassified"}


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


# ---- change events: what the three teams (and Google) did, from the daily feed
EVENT_LABEL = {"budget": "Budget edit", "status": "Status change", "strategy": "Bid strategy change", "launch": "Launch",
               "no_spend": "No spend (paused?)"}
EVENT_COLUMNS = ["campaign_id", "date", "week_start", "kind", "old", "new", "text"]


def changes_sql(history_table: str = HISTORY_TABLE, feed_table: str = FEED_TABLE, campaign_type: str = CAMPAIGN_TYPE) -> str:
    """Days on which a campaign's daily budget, status or bidding strategy differs from the previous reported day.
    Same source precedence as weekly_sql. Only the change days come back, so the result is small."""
    pick = ("DATE, CAMPAIGN_ID__GOOGLE_ADS AS campaign_id, MAX(CAMPAIGN_DAILY_BUDGET__GOOGLE_ADS) AS budget, "
            "MAX(CAMPAIGN_STATUS__GOOGLE_ADS) AS status, MAX(BIDDING_STRATEGY_TYPE__GOOGLE_ADS) AS strategy")
    return f"""
WITH src AS (
    SELECT {pick} FROM {history_table}
    WHERE DATE < (SELECT MIN(DATE) FROM {feed_table}) AND CAMPAIGN_TYPE__GOOGLE_ADS = '{campaign_type}'
    GROUP BY 1, 2
    UNION ALL
    SELECT {pick} FROM {feed_table}
    WHERE CAMPAIGN_TYPE__GOOGLE_ADS = '{campaign_type}'
    GROUP BY 1, 2
), lagged AS (
    SELECT src.*,
           LAG(budget) OVER (PARTITION BY campaign_id ORDER BY DATE) AS prev_budget,
           LAG(status) OVER (PARTITION BY campaign_id ORDER BY DATE) AS prev_status,
           LAG(strategy) OVER (PARTITION BY campaign_id ORDER BY DATE) AS prev_strategy
    FROM src
)
SELECT DATE AS change_date, campaign_id, budget, prev_budget, status, prev_status, strategy, prev_strategy
FROM lagged
WHERE prev_status IS NOT NULL
  AND (COALESCE(budget, 0) <> COALESCE(prev_budget, 0) OR status <> prev_status
       OR COALESCE(strategy, '') <> COALESCE(prev_strategy, ''))
ORDER BY 1, 2
"""


def _week_of(d: pd.Series) -> pd.Series:
    d = pd.to_datetime(d)
    return (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.normalize()


def _status_text(s0: str, s1: str) -> str:
    if s1.upper() == "PAUSED":
        return "paused"
    if s0.upper() == "PAUSED" and s1.upper() == "ENABLED":
        return "enabled again"
    return f"status {s0} → {s1}"


def events_from_changes(changes: pd.DataFrame) -> pd.DataFrame:
    """Daily change rows (changes_sql) -> one event per campaign, day and kind: budget | status | strategy."""
    if changes is None or changes.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    c = changes.copy()
    c.columns = [x.lower() for x in c.columns]
    c["campaign_id"] = c["campaign_id"].astype(str)
    c["change_date"] = pd.to_datetime(c["change_date"])
    rows = []
    for r in c.itertuples(index=False):
        b0 = float(r.prev_budget) if pd.notna(r.prev_budget) else 0.0
        b1 = float(r.budget) if pd.notna(r.budget) else 0.0
        if abs(b1 - b0) > 0.005:
            rows.append(dict(campaign_id=r.campaign_id, date=r.change_date, kind="budget", old=b0, new=b1,
                             text=f"daily budget ${b0:,.0f} → ${b1:,.0f}"))
        s0, s1 = str(r.prev_status or ""), str(r.status or "")
        if s0 != s1:
            rows.append(dict(campaign_id=r.campaign_id, date=r.change_date, kind="status", old=s0, new=s1, text=_status_text(s0, s1)))
        t0, t1 = str(r.prev_strategy or ""), str(r.strategy or "")
        if t0 and t1 and t0 != t1:
            rows.append(dict(campaign_id=r.campaign_id, date=r.change_date, kind="strategy", old=t0, new=t1, text=f"bid strategy {t0} → {t1}"))
    if not rows:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    out = pd.DataFrame(rows)
    out["week_start"] = _week_of(out["date"])
    return out[EVENT_COLUMNS]


def events_from_weekly(weekly: pd.DataFrame, min_pct: float = 0.005) -> pd.DataFrame:
    """Fallback at the weekly grain (demo data, or when the daily query is unavailable): a change in a campaign's average
    daily budget, status or strategy between consecutive reported weeks, dated to the week it first appears."""
    rows = []
    w = weekly.sort_values(["campaign_id", "week_start"])
    daily = (w["budget"] / w["days_in_week"].clip(lower=1)).values
    for (cid, g), dvals in zip(w.groupby("campaign_id", sort=False), np.split(daily, np.cumsum(w.groupby("campaign_id", sort=False).size().values)[:-1])):
        prev = None
        for r, d1 in zip(g.itertuples(index=False), dvals):
            if prev is not None:
                d0 = prev[1]
                if abs(d1 - d0) > max(0.005, min_pct * abs(d0)):
                    rows.append(dict(campaign_id=cid, date=r.week_start, week_start=r.week_start, kind="budget", old=d0, new=d1,
                                     text=f"daily budget ${d0:,.0f} → ${d1:,.0f}"))
                s0, s1 = str(prev[0].campaign_status or ""), str(r.campaign_status or "")
                if s0 != s1:
                    rows.append(dict(campaign_id=cid, date=r.week_start, week_start=r.week_start, kind="status", old=s0, new=s1, text=_status_text(s0, s1)))
                t0, t1 = str(prev[0].bidding_strategy or ""), str(r.bidding_strategy or "")
                if t0 and t1 and t0 != t1:
                    rows.append(dict(campaign_id=cid, date=r.week_start, week_start=r.week_start, kind="strategy", old=t0, new=t1,
                                     text=f"bid strategy {t0} → {t1}"))
            prev = (r, d1)
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def derive_events(mapped: pd.DataFrame, change_events: pd.DataFrame) -> pd.DataFrame:
    """Every campaign-level event: the reported changes plus two derived from spend, a launch (first week with spend, when
    that week is after the first week of data) and a no-spend week (zero spend after spend in the previous four weeks, unless a pause was reported that week).
    Adds the campaign name and ``always`` (True for everything but budget edits, which are judged per entity)."""
    base = mapped.drop_duplicates(["campaign_id", "week_start"]).sort_values(["campaign_id", "week_start"])
    rows = []
    first = base[base["cost"] > 0].groupby("campaign_id")["week_start"].min()
    data_start = base["week_start"].min()
    for cid, w in first.items():
        if w > data_start:                      # a campaign already spending in the first week of data was not launched then
            rows.append(dict(campaign_id=cid, date=w, week_start=w, kind="launch", old="", new="", text="first week with spend"))
    ce = change_events if change_events is not None and len(change_events) else pd.DataFrame(columns=EVENT_COLUMNS)
    paused = set(zip(ce.loc[(ce["kind"] == "status") & (ce["new"].astype(str).str.upper() == "PAUSED"), "campaign_id"],
                     pd.to_datetime(ce.loc[(ce["kind"] == "status") & (ce["new"].astype(str).str.upper() == "PAUSED"), "week_start"])))
    ns = base[base["no_spend"]]
    for cid, g in ns.groupby("campaign_id"):
        weeks = sorted(g["week_start"])
        prev = None
        for w in weeks:
            if (prev is None or (w - prev).days > 7) and (cid, w) not in paused:
                rows.append(dict(campaign_id=cid, date=w, week_start=w, kind="no_spend", old="", new="",
                                 text="no spend after spending in the previous four weeks"))
            prev = w
    derived = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    out = pd.concat([ce[EVENT_COLUMNS], derived], ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    out["week_start"] = pd.to_datetime(out["week_start"])
    out["campaign_id"] = out["campaign_id"].astype(str)
    names = base.groupby("campaign_id")["campaign_name"].last()
    out["campaign_name"] = out["campaign_id"].map(names).fillna(out["campaign_id"])
    out["always"] = out["kind"] != "budget"
    return out.sort_values(["week_start", "campaign_id", "kind"]).reset_index(drop=True)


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
    budget-capped from week 92 (budget cut, spend held 20% below demand, lost-IS budget up, conversions down, demand
    unchanged); 'Springfield01CA' Alpha paused for 4 weeks from week 96; 'Riverton02FL' budget raised 30% from week 98
    without binding (a lever moved, nothing happened); 'Oakridge04IL' budget raised 15% in the latest complete week (week
    104); enterprise growth from openings. Budgets are otherwise flat."""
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
                raised = loc.startswith("Riverton02") and w >= week_starts[98]
                raised_now = loc.startswith("Oakridge04") and w >= week_starts[104]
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
                budget_cap = plateau * share * (0.85 if capped else 1.15 * (1.3 if raised else 1.15 if raised_now else 1.0))
                rows.append(dict(
                    week_start=w, campaign_id=cid, campaign_name=name, campaign_type="SEARCH", campaign_status="PAUSED" if paused else "ENABLED",
                    bidding_strategy="MAXIMIZE_CONVERSIONS", campaign_start_date=opened, days_in_week=7,
                    cost=spend, budget=budget_cap, impressions=impressions, clicks=clicks,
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
    """Sum additive columns by (entity, week) for one scope level: enterprise | program | location | tactic | campaign.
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
    elif level == "tactic":
        # a shared campaign's two halves carry the same variant, so summing them restores the whole campaign
        df["entity_id"] = df["variant_class"]
        df["entity_name"] = df["variant_class"].map(TACTIC_LABEL)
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


def series_from_frame(g: pd.DataFrame, numerator: str, denominator: Optional[str], min_den: float = 0.0, scale: float = 1.0) -> pd.Series:
    """Metric series for one entity frame (NaN where absent or below the denominator floor)."""
    num = g[numerator]
    if denominator is None:
        return num
    den = g[denominator]
    return (num / den.where(den > 0) * scale).where(den >= min_den)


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
            vals = series_from_frame(g, m.numerator, m.denominator, m.min_den, m.scale)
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
# 6b. DECOMPOSITION (pure functions): which stage, then which entities, account for a move
# =====================================================================================================
# A multiplicative tree says target = product of stage ** sign on window totals. Because every rate is a ratio of window
# sums, the identity is exact for the review window and for the baseline window separately, so attribution needs no model.
TREES: Dict[str, List[Tuple[str, int]]] = {
    "impressions": [("eligible_impressions", 1), ("impression_share", 1)],
    "clicks": [("eligible_impressions", 1), ("impression_share", 1), ("ctr", 1)],
    "conversions": [("eligible_impressions", 1), ("impression_share", 1), ("ctr", 1), ("conv_rate", 1)],
    "spend": [("eligible_impressions", 1), ("impression_share", 1), ("ctr", 1), ("cpc", 1)],
    "cpc": [("cpm", 1), ("ctr", -1)],
    "cost_per_conv": [("cpm", 1), ("ctr", -1), ("conv_rate", -1)],
}
# An additive tree says the change in the target is the signed sum of the changes in its parts, plus a residual.
ADDITIVE_TREES: Dict[str, List[Tuple[str, int]]] = {
    "impression_share": [("budget_lost_is", -1), ("rank_lost_is", -1)],
}


@dataclass
class Part:
    key: str
    label: str
    base: float           # value over the baseline window (volumes scaled to the review window length)
    review: float         # value over the review window
    contribution: float   # in the target's units; the parts sum to the target's gap


@dataclass
class Decomposition:
    key: str
    label: str
    base: float           # expected: the baseline value (volumes scaled to the review window length)
    review: float         # actual over the review window
    gap: float            # review - base
    parts: List[Part]
    kind: str             # "log" | "additive"
    residual: float = 0.0


def window_masks(win: Windows) -> Tuple[np.ndarray, np.ndarray, float]:
    """(baseline mask, review mask, scale) with known-cause weeks removed; scale turns a baseline sum into the expected
    sum over the review window."""
    base = win.baseline & ~win.excluded
    review = win.judge & ~win.excluded
    return base, review, float(review.sum()) / max(1, int(base.sum()))


def window_sums(frame: pd.DataFrame, mask: np.ndarray) -> pd.Series:
    """Sum of the additive columns over the masked weeks. Absent weeks count as zero so that sums add across entities."""
    return frame.loc[mask, ADDITIVE_COLUMNS].fillna(0.0).sum()


def metric_from_sums(sums: pd.Series, m: Metric, scale: float = 1.0) -> float:
    """A metric on window totals: a volume is its sum times ``scale``; a rate is the ratio of sums (scale cancels)."""
    if m.denominator is None:
        return float(sums[m.numerator]) * scale
    den = float(sums[m.denominator])
    return float(sums[m.numerator]) / den * m.scale if den > 0 else np.nan


def log_mean(a: float, b: float) -> float:
    """Logarithmic mean L(a, b) = (a - b) / (ln a - ln b); equals a when a == b. Positive inputs only."""
    if not (a > 0 and b > 0):
        return np.nan
    return a if abs(a - b) < 1e-12 * max(a, b) else (a - b) / (np.log(a) - np.log(b))


def stage_decomposition(sums_base: pd.Series, sums_review: pd.Series, target: str, scale: float) -> Optional[Decomposition]:
    """How much of the target's gap (actual minus expected) each stage accounts for.

    Multiplicative trees use the log-mean Divisia form: contribution_k = sign_k * L(actual, expected) * ln(stage_k actual /
    stage_k expected). The contributions sum exactly to the gap. Returns None when the target or a stage is zero or
    missing at either end (no finite log); the caller then reports the gap without a stage split. Additive trees take
    signed differences and carry the remainder as ``residual``.
    """
    m = METRIC_BY_KEY[target]
    t0, t1 = metric_from_sums(sums_base, m, scale), metric_from_sums(sums_review, m)
    if not (np.isfinite(t0) and np.isfinite(t1)):
        return None
    if target in TREES:
        if t0 <= 0 or t1 <= 0:
            return None
        L = log_mean(t1, t0)
        parts: List[Part] = []
        for key, sign in TREES[target]:
            pm = METRIC_BY_KEY[key]
            v0, v1 = metric_from_sums(sums_base, pm, scale), metric_from_sums(sums_review, pm)
            if not (np.isfinite(v0) and np.isfinite(v1)) or v0 <= 0 or v1 <= 0:
                return None
            parts.append(Part(key, pm.label, v0, v1, sign * L * float(np.log(v1 / v0))))
        return Decomposition(target, m.label, t0, t1, t1 - t0, parts, "log")
    if target in ADDITIVE_TREES:
        parts = []
        for key, sign in ADDITIVE_TREES[target]:
            pm = METRIC_BY_KEY[key]
            v0, v1 = metric_from_sums(sums_base, pm, scale), metric_from_sums(sums_review, pm)
            if not (np.isfinite(v0) and np.isfinite(v1)):
                return None
            parts.append(Part(key, pm.label, v0, v1, sign * (v1 - v0)))
        resid = (t1 - t0) - sum(p.contribution for p in parts)
        return Decomposition(target, m.label, t0, t1, t1 - t0, parts, "additive", resid)
    return None


def entity_contributions(frames: Dict[str, pd.DataFrame], names: Dict[str, str], m: Metric, win: Windows) -> Tuple[pd.DataFrame, dict]:
    """Split the enterprise gap in metric ``m`` across entities, exactly.

    Volumes add: contribution = review sum - baseline sum scaled to the review window length, and the enterprise gap is
    the sum of the contributions. Rates do not add: the enterprise rate is sum(w_i * r_i) with w_i the entity's share of
    the denominator, and its change splits into within = mean(w_i) * (r_i1 - r_i0), the entity's own rate moving, and
    mix = (mean(r_i) - mean(r)) * (w_i1 - w_i0), the denominator shifting toward entities with a different rate. Within
    and mix sum exactly to the enterprise change. An entity with no denominator in one window takes its rate from the
    other window there, so its within term is zero.

    Returns (one row per entity, sorted by absolute contribution; totals for the enterprise).
    """
    base_mask, rev_mask, scale = window_masks(win)
    rows = []
    for ent, g in frames.items():
        s0, s1 = window_sums(g, base_mask), window_sums(g, rev_mask)
        rows.append(dict(entity_id=ent, entity=names.get(ent, ent),
                         num0=float(s0[m.numerator]) * scale, num1=float(s1[m.numerator]),
                         den0=float(s0[m.denominator]) * scale if m.denominator else np.nan,
                         den1=float(s1[m.denominator]) if m.denominator else np.nan))
    t = pd.DataFrame(rows)
    if t.empty:
        return t, dict(base=np.nan, review=np.nan, gap=np.nan, scale=scale, kind="volume" if m.denominator is None else "rate")
    if m.denominator is None:
        t["base"], t["review"] = t["num0"], t["num1"]
        t["contribution"] = t["review"] - t["base"]
        t["within"], t["mix"] = t["contribution"], 0.0
        t["weight_base"] = t["weight_review"] = np.nan
        total = dict(base=float(t["base"].sum()), review=float(t["review"].sum()), gap=float(t["contribution"].sum()),
                     scale=scale, kind="volume")
    else:
        D0, D1 = float(t["den0"].sum()), float(t["den1"].sum())
        R0 = float(t["num0"].sum()) / D0 * m.scale if D0 > 0 else np.nan
        R1 = float(t["num1"].sum()) / D1 * m.scale if D1 > 0 else np.nan
        den0, den1 = t["den0"].values, t["den1"].values
        with np.errstate(divide="ignore", invalid="ignore"):
            r0 = np.where(den0 > 0, t["num0"].values / np.where(den0 > 0, den0, 1.0) * m.scale, np.nan)
            r1 = np.where(den1 > 0, t["num1"].values / np.where(den1 > 0, den1, 1.0) * m.scale, np.nan)
        r0 = np.where(np.isnan(r0), r1, r0)
        r1 = np.where(np.isnan(r1), r0, r1)
        w0 = den0 / D0 if D0 > 0 else np.zeros(len(t))
        w1 = den1 / D1 if D1 > 0 else np.zeros(len(t))
        rbar = (R0 + R1) / 2 if np.isfinite(R0) and np.isfinite(R1) else np.nan
        t["base"], t["review"] = r0, r1
        t["weight_base"], t["weight_review"] = w0, w1
        t["within"] = (w0 + w1) / 2 * (r1 - r0)
        t["mix"] = ((r0 + r1) / 2 - rbar) * (w1 - w0)
        t["within"] = t["within"].fillna(0.0)
        t["mix"] = t["mix"].fillna(0.0)
        t["contribution"] = t["within"] + t["mix"]
        total = dict(base=R0, review=R1, gap=R1 - R0 if np.isfinite(R0) and np.isfinite(R1) else np.nan, scale=scale, kind="rate")
    t = t.sort_values("contribution", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    return t, total


def signed(m: Metric, v: float) -> str:
    """Format a signed change in the metric's units ("+$1,234", "-0.3 pts" for rates shown as percentages)."""
    if v is None or not np.isfinite(v):
        return "–"
    sign = "+" if v >= 0 else "-"
    f = m.fmt
    if f.endswith("%}"):
        decimals = int(re.search(r"\.(\d)%", f).group(1)) if re.search(r"\.(\d)%", f) else 0
        body = f"{abs(v) * 100:.{decimals}f} pts"
    else:
        body = f.replace("$", "").format(abs(v))
    if not re.search(r"[1-9]", body):            # rounds to zero: no sign
        sign = ""
    return f"{sign}${body}" if f.startswith("$") else f"{sign}{body}"


def breadth(table: pd.DataFrame, metric_key: str) -> str:
    """How many entities show a signal in this metric, and which way: the one-line replacement for the old
    network-wide check. A move shared by most entities is one decision, not one per entity."""
    sub = table[(table["metric_key"] == metric_key) & ~table["ramping"]]
    n = int(sub["entity_id"].nunique())
    sig = sub[sub["state"].isin(("shift", "one_off"))]
    up, down = int((sig["direction"] == "up").sum()), int((sig["direction"] == "down").sum())
    if n == 0:
        return "no entities judged"
    return f"{len(sig)} of {n} entities signal in this metric ({up} up, {down} down); the rest are routine variation"


# =====================================================================================================
# 6c. CHANGE EVENTS per entity (pure functions)
# =====================================================================================================

# ---- change events per entity, with the moving-range rule for what counts as a meaningful budget change
@dataclass
class EntityEvents:
    weekly: pd.DataFrame      # one row per week: budget, delta, pct, meaningful, n_edits, n_other, text
    events: pd.DataFrame      # the campaign events inside the entity, with a ``meaningful`` column
    url: float                # the upper range limit on weekly budget capacity used as the threshold


def budget_change_rule(budget: pd.Series, win: Windows, floor_abs: float = 1.0, floor_pct: float = 0.005) -> Tuple[pd.Series, pd.Series, float]:
    """Week-over-week change in budget capacity and whether it is meaningful: larger than the upper range limit of the
    entity's own moving-range chart over the baseline (3.268 × mean moving range), with a small floor. A flat history
    has a mean moving range of zero, so any real edit flags; a wobbly history filters small edits."""
    budget = budget.astype(float)
    res = xmr(budget, win.baseline, win.excluded)
    url = float(XMR_MR_CONST * res.mr_bar) if np.isfinite(res.mr_bar) else 0.0
    delta = budget.diff()
    thresh = np.maximum(url, np.maximum(floor_abs, floor_pct * budget.shift(1).abs()))
    meaningful = (delta.abs() > thresh).fillna(False).astype(bool)
    return delta, meaningful, url


def short_campaign_name(name: str) -> str:
    p = parse_campaign_name(name)
    return f"{p.location_name or name} {p.variant}".strip()


def entity_events(events: pd.DataFrame, campaign_ids, frame: Optional[pd.DataFrame], win: Windows, max_named: int = 3) -> EntityEvents:
    """Roll the campaign events inside an entity up to one line per week. Budget edits count only when the entity's
    budget capacity moved meaningfully that week (budget_change_rule); pauses, re-enables, strategy switches, launches
    and no-spend weeks always count."""
    ids = set(str(c) for c in campaign_ids)
    ev = events[events["campaign_id"].isin(ids)].copy() if len(events) else events.copy()
    weeks = win.weeks
    budget = frame["budget"].reindex(weeks) if frame is not None and "budget" in frame else pd.Series(np.nan, index=weeks)
    delta, meaningful, url = budget_change_rule(budget, win)
    if len(ev):
        ev["meaningful"] = np.where(ev["kind"] == "budget", ev["week_start"].map(meaningful).fillna(False).astype(bool), True)
    else:
        ev["meaningful"] = pd.Series(dtype=bool)
    by_week = {w: g for w, g in ev.groupby("week_start")} if len(ev) else {}
    prev_levels = budget.shift(1)
    rows = []
    for w in weeks:
        g = by_week.get(w)
        parts: List[str] = []
        n_edits = int((g["kind"] == "budget").sum()) if g is not None else 0
        n_other = int((g["kind"] != "budget").sum()) if g is not None else 0
        prev_level = float(prev_levels.get(w, np.nan))
        pct = float(delta.get(w)) / prev_level if prev_level and np.isfinite(prev_level) and prev_level > 0 else np.nan
        if bool(meaningful.get(w, False)):
            head = f"Budget capacity {'+' if delta[w] >= 0 else '-'}${abs(delta[w]):,.0f}/wk" + (f" ({pct:+.0%})" if np.isfinite(pct) else "")
            if n_edits:
                edits = g[g["kind"] == "budget"]
                named = [f"{short_campaign_name(r.campaign_name)} ${float(r.old):,.0f}→${float(r.new):,.0f}/day" for r in edits.head(max_named).itertuples()]
                head += ": " + " · ".join(named) + (f" (+{len(edits) - max_named} more)" if len(edits) > max_named else "")
            parts.append(head)
        if g is not None:
            for kind in ("status", "strategy", "launch", "no_spend"):
                sub = g[g["kind"] == kind]
                for r in sub.head(max_named).itertuples():
                    label = {"launch": "Launched", "no_spend": "No spend (paused?)"}.get(kind, str(r.text).capitalize())
                    parts.append(f"{label}: {short_campaign_name(r.campaign_name)}")
                if len(sub) > max_named:
                    parts.append(f"(+{len(sub) - max_named} more {EVENT_LABEL[kind].lower()}s)")
        rows.append(dict(week=w, budget=float(budget.get(w, np.nan)), delta=float(delta.get(w, np.nan)), pct=pct,
                         meaningful=bool(meaningful.get(w, False)), n_edits=n_edits, n_other=n_other, text=" · ".join(parts)))
    weekly = pd.DataFrame(rows).set_index("week")
    return EntityEvents(weekly, ev, url)


def event_context(ee: EntityEvents, weeks: pd.DatetimeIndex) -> Tuple[List[str], List[str]]:
    """Tooltip text per week: (this week's changes, last week's)."""
    txt = ee.weekly["text"].reindex(weeks).fillna("")
    this = [t if t else "no changes" for t in txt]
    prev = [""] + [txt.iloc[i - 1] for i in range(1, len(weeks))]
    return this, prev


def event_marks(ee: EntityEvents) -> pd.DataFrame:
    """Weeks with at least one meaningful change, for the markers under a chart."""
    m = ee.weekly[ee.weekly["text"] != ""]
    return pd.DataFrame({"week": m.index, "changes": m["text"].values})


def nearby_events(ee: EntityEvents, start: Optional[pd.Timestamp], lookback: int = 2) -> List[str]:
    """Changes in the signal's start week and the ``lookback`` weeks before it: the reading rule for causality.
    Alignment, not a model."""
    if start is None:
        return []
    w = ee.weekly
    idx = int(w.index.get_indexer([pd.Timestamp(start)])[0])
    if idx < 0:
        return []
    return [f"{w.index[i].date()}: {w['text'].iloc[i]}" for i in range(max(0, idx - lookback), idx + 1) if w["text"].iloc[i]]


def children_frames(rows: pd.DataFrame, weeks: pd.DatetimeIndex) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Per-campaign frames inside one entity, keeping the allocation weights as they are in the entity, so the children
    sum exactly to the parent: half of a shared campaign on the Locations path, the whole of it on the Tactics path."""
    cols = ADDITIVE_COLUMNS + ["no_spend_campaigns", "active_campaigns"]
    g = rows.groupby(["campaign_id", "week_start"], as_index=False).agg(
        **{c: (c, "sum") for c in ADDITIVE_COLUMNS}, no_spend_campaigns=("no_spend", "sum"), active_campaigns=("had_spend", "sum"))
    frames = {cid: sub.set_index("week_start")[cols].reindex(weeks).astype(float) for cid, sub in g.groupby("campaign_id")}
    names = rows.groupby("campaign_id")["campaign_name"].last().to_dict()
    return frames, names


# =====================================================================================================
# 7. CHARTS (Altair: ships with Streamlit, so nothing to install in Snowflake)
# =====================================================================================================
PAL = dict(series="#2a78d6", mr="#eb6834", cl="#0b0b0b", limit="#52514e", baseline="#cde2fb", excluded="#898781",
           r1="#d03b3b", r2="#6250d6", r3="#fab219", r4="#ec835a", mark="#8a6d00")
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
               show_mr: bool = True, height: int = 300, subtitle: str = "", compact: bool = False,
               context_label: str = "input context", marks: Optional[pd.DataFrame] = None):
    """Altair XmR chart: value line and points (hollow = provisional), central line, dashed limits, shaded baseline,
    grey known-cause windows, one marker shape per rule, a tooltip that carries ``hover_context`` under ``context_label``,
    and (``marks``: week, changes) triangles under the x-axis for weeks with changes."""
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
        df[context_label] = hover_context[0]
        df["previous week"] = hover_context[1]
        tooltip += [alt.Tooltip(f"{context_label}:N"), alt.Tooltip("previous week:N")]
    prec = re.search(r"\.(\d)[%f]", metric.fmt)
    digits = prec.group(1) if prec else "0"
    yfmt = f".{digits}%" if metric.fmt.endswith("%}") else (f"$,.{digits}f" if metric.fmt.startswith("$") else ",.0f")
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
        base.mark_line(color=PAL["series"], size=1.5).encode(
            x=x, y=alt.Y("value:Q", title=None if compact else metric.label, axis=alt.Axis(format=yfmt), scale=alt.Scale(zero=False))),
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
                            legend=None if compact else alt.Legend(title=None, orient="bottom")),
            color=alt.Color("rule:N", scale=alt.Scale(domain=present, range=[PAL[r] for r in ("r1", "r2", "r3", "r4") if RULE_LABEL[r] in present]), legend=None)))
    if marks is not None and len(marks):
        mk = pd.DataFrame({"week": pd.to_datetime(marks["week"]), "changes": marks["changes"].values})
        mk["week of"] = [w.strftime("%Y-%m-%d") for w in mk["week"]]
        layers.append(alt.Chart(mk).mark_point(shape="triangle-up", size=70, filled=True, color=PAL["mark"], opacity=0.9).encode(
            x=alt.X("week:T"), y=alt.value(height - 7), tooltip=[alt.Tooltip("week of:N"), alt.Tooltip("changes:N")]))
    title_kw = dict(anchor="start", fontSize=14)
    if subtitle:
        title_kw.update(subtitle=subtitle, subtitleFontSize=11, subtitleColor="#52514e")
    top = alt.layer(*layers).properties(width="container", height=height)
    if title and not compact:
        top = top.properties(title=alt.TitleParams(title, **title_kw))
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


def contribution_chart(dec: Decomposition, m: Metric, title: str, height: int = 200):
    """Horizontal bars: one per stage (or part) and one for the gap they sum to. Green pulls the target up, red down."""
    rows = [dict(part=p.label, value=p.contribution, kind="up" if p.contribution >= 0 else "down", order=i,
                 detail=f"{METRIC_BY_KEY[p.key].format(p.base)} → {METRIC_BY_KEY[p.key].format(p.review)}")
            for i, p in enumerate(dec.parts)]
    if dec.kind == "additive" and abs(dec.residual) > 1e-9 * max(1.0, abs(dec.gap)):
        rows.append(dict(part="Other", value=dec.residual, kind="up" if dec.residual >= 0 else "down", order=len(rows), detail=""))
    rows.append(dict(part=f"Gap in {dec.label}", value=dec.gap, kind="total", order=len(rows),
                     detail=f"expected {m.format(dec.base)}, actual {m.format(dec.review)}"))
    df = pd.DataFrame(rows)
    df["label"] = [signed(m, v) for v in df["value"]]
    lo, hi = min(0.0, float(df["value"].min())), max(0.0, float(df["value"].max()))
    pad = 0.25 * max(hi - lo, 1e-9)
    base = alt.Chart(df).encode(y=alt.Y("part:N", sort=list(df["part"]), title=None, axis=alt.Axis(labelLimit=220)))
    bars = base.mark_bar().encode(
        x=alt.X("value:Q", title=f"contribution to the gap ({m.label})", scale=alt.Scale(domain=[lo - pad, hi + pad], nice=False),
                axis=alt.Axis(format=",.2~f" if m.denominator else ",.0f")),
        color=alt.Color("kind:N", scale=alt.Scale(domain=["up", "down", "total"], range=["#3a9d5d", "#d03b3b", PAL["limit"]]), legend=None),
        tooltip=[alt.Tooltip("part:N"), alt.Tooltip("label:N", title="contribution"), alt.Tooltip("detail:N", title="expected → actual")])
    pos = base.transform_filter(alt.datum.value >= 0).mark_text(align="left", dx=4, fontSize=11).encode(x="value:Q", text="label:N")
    neg = base.transform_filter(alt.datum.value < 0).mark_text(align="right", dx=-4, fontSize=11).encode(x="value:Q", text="label:N")
    return (bars + pos + neg).properties(width="container", height=height, title=alt.TitleParams(title, anchor="start", fontSize=14))


# =====================================================================================================
# 8. UI
# =====================================================================================================
LEVELS = {"enterprise": "Enterprise (all / same-store / new)", "program": "Program", "location": "Location",
          "tactic": "Tactic (Alpha / Beta-Broad / Beta-Exact)", "campaign": "Campaign"}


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
    """Charts for the entities that pass the spend filters; frames and names for every entity, so that contributions
    add up exactly to the enterprise gap even when a small or closed entity is not charted."""
    agg, entities_all = aggregate(_scope, level, _win.weeks, _win.judge_start, _settings.maturity_weeks)
    alive = agg[agg["week_start"] >= _win.judge_start].groupby("entity_id")["cost"].sum()
    keep = alive[(alive > 0) & (alive / max(1, int(_win.judge.sum())) >= _settings.min_weekly_spend)].index
    entities = entities_all[entities_all["entity_id"].isin(keep)].sort_values("spend_total", ascending=False)
    if level == "campaign" and max_entities:
        entities = entities.head(max_entities)
    frames = entity_frames(agg, _win.weeks)
    results, table = run_level(entities, frames, level, _win, _settings, METRICS)
    names = dict(zip(entities_all["entity_id"], entities_all["entity_name"]))
    return entities, frames, results, table, names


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


def _df(data, **kw):
    """st.dataframe with the width argument this Streamlit version understands."""
    kw.pop("use_container_width", None)
    try:
        major, minor = (int(v) for v in st.__version__.split(".")[:2])
    except Exception:
        major, minor = 1, 0
    if (major, minor) >= (1, 49):
        st.dataframe(data, width="stretch", **kw)
    else:
        _df(data, **kw)


def _md(text: str) -> str:
    """Escape dollar signs so Streamlit's markdown does not render them as LaTeX."""
    return str(text).replace("$", "\\$")


def _metric_table(t: pd.DataFrame, role: str) -> pd.DataFrame:
    cols = ["entity", "metric", "state_label", "direction", "since", "periods", "latest_fmt", "cl_fmt", "latest_vs_cl_pct", "rules", "provisional", "low_volume"]
    tt = t[t["role"] == role][cols].rename(columns={"state_label": "state", "latest_fmt": "latest", "cl_fmt": "central line",
                                                     "latest_vs_cl_pct": "latest vs CL (%)", "periods": "weeks", "low_volume": "low volume"}).copy()
    tt["latest vs CL (%)"] = (tt["latest vs CL (%)"] * 100).round(1)
    return tt


STATE_BADGE = {"shift": "red", "one_off": "orange", "ended": "orange", "watch": "orange", "ramping": "blue", "noise": "green", "insufficient": "gray"}


def badge(state: str, direction: str = "") -> str:
    """Coloured state label for Streamlit markdown."""
    arrow = {"up": " ▲", "down": " ▼"}.get(direction, "")
    return f":{STATE_BADGE.get(state, 'gray')}[**{STATE_LABEL.get(state, state)}{arrow}**]"


def _ent_row(table: pd.DataFrame, key: str, entity_id: str = "all"):
    sub = table[(table["entity_id"] == entity_id) & (table["metric_key"] == key)] if len(table) else table
    return sub.iloc[0] if len(sub) else None


def _with_states(t: pd.DataFrame, table: pd.DataFrame, key: str) -> pd.DataFrame:
    """Attach each entity's chart state for ``key`` (from a run_level table) to a contributions table."""
    cols = ["entity_id", "state", "direction", "since", "ramping"]
    st_ = table[table["metric_key"] == key][cols] if len(table) else pd.DataFrame(columns=cols)
    out = t.merge(st_, on="entity_id", how="left")
    out["state"] = out["state"].fillna("insufficient")
    out["direction"] = out["direction"].fillna("")
    out["ramping"] = out["ramping"].fillna(False).astype(bool)
    arrow = out["direction"].map({"up": " ▲", "down": " ▼"}).fillna("")
    out["state_text"] = np.where(out["ramping"], "Ramping", out["state"].map(STATE_LABEL).fillna("n/a") + arrow)
    return out


CARDS = [("impressions", "1 · Impressions: more or fewer?", ["eligible_impressions", "impression_share"]),
         ("ctr", "2 · Clicks: are impressions converting?", ["clicks"]),
         ("conv_rate", "3 · Conversions: are clicks converting?", ["conversions"]),
         ("cost_per_conv", "4 · Cost: is any action costing more?", ["spend", "cpm", "cpc"])]
ALL_CAMPAIGNS = "__all__"


def render_funnel_cards(results, table: pd.DataFrame, entity_id: str, marks: Optional[pd.DataFrame] = None,
                        hover: Optional[Tuple[List[str], List[str]]] = None):
    """The four funnel questions for one entity: state badge, compact XmR chart, narration, secondary metrics."""
    for col, (key, title, secondary) in zip(st.columns(4), CARDS):
        with col:
            st.markdown(f"**{title}**")
            r = _ent_row(table, key, entity_id)
            if r is None or (entity_id, key) not in results:
                st.caption("Not enough data to judge.")
                continue
            st.markdown(_md(f"{badge(r.state, r.direction)} · latest {r.latest_fmt}, expected {r.cl_fmt}"))
            _plot(xmr_figure(results[(entity_id, key)], METRIC_BY_KEY[key], "", show_mr=False, height=170, compact=True,
                             marks=marks, hover_context=hover, context_label="changes"))
            st.caption(_md(r.narration))
            for sk in secondary:
                rs = _ent_row(table, sk, entity_id)
                if rs is not None:
                    st.markdown(_md(f"{METRIC_BY_KEY[sk].label}: {rs.latest_fmt} · {badge(rs.state, rs.direction)}"))


def render_stage_bars(frame: pd.DataFrame, win: Windows, keys: Sequence[str] = ("conversions", "cost_per_conv"), height: int = 200):
    """Stage contribution bars for one entity, one chart per target metric, side by side."""
    base_mask, rev_mask, scale = window_masks(win)
    s0, s1 = window_sums(frame, base_mask), window_sums(frame, rev_mask)
    for col, key in zip(st.columns(len(keys)), keys):
        with col:
            m = METRIC_BY_KEY[key]
            dec = stage_decomposition(s0, s1, key, scale)
            if dec is None:
                t0, t1 = metric_from_sums(s0, m, scale), metric_from_sums(s1, m)
                st.caption(_md(f"{m.label}: gap {signed(m, t1 - t0)} without a stage split (a stage is zero or missing in one of the windows)."))
            else:
                _plot(contribution_chart(dec, m, f"Why {m.label} moved: {signed(m, dec.gap)} vs expected", height=height))
                lead = max(dec.parts, key=lambda p: abs(p.contribution))
                st.caption(_md(f"Largest term: **{lead.label}** ({signed(m, lead.contribution)}), "
                               f"{METRIC_BY_KEY[lead.key].format(lead.base)} expected → {METRIC_BY_KEY[lead.key].format(lead.review)} actual."))


@st.cache_data(ttl=6 * 3600, show_spinner="Loading campaign changes…")
def load_changes(source: str, weekly: pd.DataFrame) -> pd.DataFrame:
    """Reported budget, status and strategy changes: from the daily tables in Snowflake, else derived at the weekly grain."""
    if source != "demo":
        session = get_session()
        if session is not None:
            try:
                df = session.sql(changes_sql()).to_pandas()
                return events_from_changes(df)
            except Exception as e:                     # the weekly fallback still gives budget edits dated to their week
                st.warning(f"Daily change query failed ({e}); deriving changes from the weekly data instead.")
    return events_from_weekly(weekly)


@st.cache_data(show_spinner=False)
def compute_events(level: str, settings_key: str, scope_hash: int, _events: pd.DataFrame, _scope: pd.DataFrame,
                   _frames: Dict[str, pd.DataFrame], _win: Windows) -> Dict[str, EntityEvents]:
    """Per-entity event roll-ups for one level (location or tactic)."""
    id_col = {"location": "location_id", "tactic": "variant_class"}[level]
    groups = _scope.groupby(id_col)["campaign_id"].unique()
    return {ent: entity_events(_events, groups.get(ent, []), fr, _win) for ent, fr in _frames.items()}


def _changes_table(ee: EntityEvents, since: pd.Timestamp) -> pd.DataFrame:
    """The change log for one entity from ``since`` on, newest first."""
    ev = ee.events[ee.events["week_start"] >= since].sort_values(["week_start", "kind"], ascending=[False, True])
    if ev.empty:
        return pd.DataFrame(columns=["week", "campaign", "change", "counts"])
    return pd.DataFrame({"week": [w.date() for w in ev["week_start"]], "campaign": [short_campaign_name(n) for n in ev["campaign_name"]],
                         "change": [f"{EVENT_LABEL[k]}: {t}" for k, t in zip(ev["kind"], ev["text"])],
                         "counts": np.where(ev["meaningful"], "✓", "below the entity's usual movement")})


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
    entities, frames, results, table, _names = compute(level, settings.cache_key(), scope_hash, max_entities, scope, settings, win)
    # the Overview and Explain tabs always work from the enterprise, location and tactic levels, whatever Level is set to
    ent_entities, ent_frames, ent_results, ent_table, ent_names = compute("enterprise", settings.cache_key(), scope_hash, 0, scope, settings, win)
    loc_entities, loc_frames, loc_results, loc_table, loc_names = compute("location", settings.cache_key(), scope_hash, 0, scope, settings, win)
    tac_entities, tac_frames, tac_results, tac_table, tac_names = compute("tactic", settings.cache_key(), scope_hash, 0, scope, settings, win)
    events = derive_events(scope, load_changes(source if status["source"] != "demo" else "demo", weekly))
    loc_events = compute_events("location", settings.cache_key(), scope_hash, events, scope, loc_frames, win)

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

    tab_over, tab_explain, tab_prio, tab_grid, tab_in, tab_out, tab_drill, tab_about = st.tabs(
        ["Overview", "Explain", "Priorities", "State grid", "Inputs", "Outputs", "Drill-down", "Method & data"])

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

    with tab_over:
        ent_frame = ent_frames.get("all")
        if ent_frame is None:
            st.error("No enterprise series in scope.")
        else:
            st.markdown("**The funnel this window.** Four questions in order, each judged by its XmR chart over the review window. "
                        "The badge is the chart state; the sentence is what the chart says in plain words.")
            render_funnel_cards(ent_results, ent_table, "all")
            st.markdown("**Why it moved.** The gap is actual over the review window minus expected (the baseline scaled to the same "
                        "number of weeks). Each bar is one stage's share of that gap; the bars sum to the gap exactly.")
            render_stage_bars(ent_frame, win)
            st.markdown("**Who moved it.** Conversions versus expected, split exactly across entities. Positive means the entity delivered "
                        "more than its baseline predicted. The badge is that entity's own conversions chart state.")
            m = METRIC_BY_KEY["conversions"]
            for col, (label, fr, tb, nm) in zip(st.columns(2), (("location", loc_frames, loc_table, loc_names), ("tactic", tac_frames, tac_table, tac_names))):
                with col:
                    t, total = entity_contributions(fr, nm, m, win)
                    if t.empty:
                        st.caption(f"No {label}s in scope.")
                        continue
                    t = _with_states(t, tb, "conversions")
                    st.markdown(f"By {label} · {breadth(tb, 'conversions')}")
                    top = pd.concat([t[t["contribution"] > 0].head(5), t[t["contribution"] < 0].head(5)])
                    show = pd.DataFrame({label: top["entity"], "vs expected": [signed(m, v) for v in top["contribution"]],
                                         "expected": [m.format(v) for v in top["base"]], "actual": [m.format(v) for v in top["review"]],
                                         "chart state": top["state_text"]})
                    _df(show, hide_index=True)
            st.markdown("**What changed this week.** Budget changes larger than the location's usual week-to-week movement, plus every pause, "
                        "re-enable, bid-strategy switch, launch and no-spend week in the latest complete week. Open the location in the "
                        "Drill-down to read them against its charts.")
            changed = []
            for loc_id, ee in loc_events.items():
                if latest_week in ee.weekly.index and ee.weekly.loc[latest_week, "text"]:
                    changed.append(dict(location=loc_names.get(loc_id, loc_id), changes=ee.weekly.loc[latest_week, "text"],
                                        _size=abs(float(ee.weekly.loc[latest_week, "delta"])) if np.isfinite(ee.weekly.loc[latest_week, "delta"]) else 0.0))
            n_edits_all = int(sum(ee.weekly.loc[latest_week, "n_edits"] for ee in loc_events.values() if latest_week in ee.weekly.index))
            if changed:
                st.caption(f"{len(changed)} locations with changes · {n_edits_all} budget edits reported across all locations, "
                           f"{sum(1 for ee in loc_events.values() if latest_week in ee.weekly.index and ee.weekly.loc[latest_week, 'meaningful'])} "
                           f"of them meaningful at the location level.")
                _df(pd.DataFrame(changed).sort_values("_size", ascending=False).drop(columns="_size"), hide_index=True)
            else:
                st.caption(f"No meaningful changes in the latest complete week ({n_edits_all} budget edits reported, none above a location's usual movement).")

    with tab_explain:
        st.markdown("Pick a metric and a split. The table divides the enterprise gap in that metric across entities, exactly: for a volume "
                    "the contributions add up to the gap; for a rate each entity's share splits into **within** (its own rate moved) and "
                    "**mix** (the denominator shifted toward entities with a different rate). Ranked by size; a large share with a "
                    "chart signal is the thing to open.")
        c1, c2 = st.columns([2, 1])
        with c1:
            ex_key = st.selectbox("Metric", FUNNEL_KEYS, index=FUNNEL_KEYS.index("conversions"), format_func=lambda k: METRIC_BY_KEY[k].label)
        with c2:
            ex_split = st.radio("Split by", ["Locations", "Tactics"], horizontal=True)
        m = METRIC_BY_KEY[ex_key]
        fr, tb, nm = (loc_frames, loc_table, loc_names) if ex_split == "Locations" else (tac_frames, tac_table, tac_names)
        ent_frame = ent_frames.get("all")
        if ent_frame is None:
            st.error("No enterprise series in scope.")
        else:
            base_mask, rev_mask, scale = window_masks(win)
            s0, s1 = window_sums(ent_frame, base_mask), window_sums(ent_frame, rev_mask)
            r = _ent_row(ent_table, ex_key)
            left, right = st.columns([1, 1])
            with left:
                st.markdown(f"**{m.label} · enterprise**")
                if ("all", ex_key) in ent_results:
                    _plot(xmr_figure(ent_results[("all", ex_key)], m, "", show_mr=False, height=200, compact=True))
                if r is not None:
                    st.caption(_md(f"{badge(r.state, r.direction)} · {r.narration}"))
            with right:
                dec = stage_decomposition(s0, s1, ex_key, scale)
                if dec is not None:
                    _plot(contribution_chart(dec, m, f"Why {m.label} moved: {signed(m, dec.gap)} vs expected", height=230))
                else:
                    t0, t1 = metric_from_sums(s0, m, scale), metric_from_sums(s1, m)
                    st.markdown(_md(f"**Gap:** {signed(m, t1 - t0)} (expected {m.format(t0)}, actual {m.format(t1)}). "
                                    + ("This metric is a base factor with no stage split." if ex_key not in TREES and ex_key not in ADDITIVE_TREES
                                       else "A stage is zero or missing in one window, so no stage split.")))
            t, total = entity_contributions(fr, nm, m, win)
            if t.empty:
                st.caption("Nothing in scope.")
            else:
                t = _with_states(t, tb, ex_key)
                st.markdown(_md(f"**By {ex_split.lower()}** · enterprise {m.label}: expected {m.format(total['base'])}, actual "
                                f"{m.format(total['review'])}, gap {signed(m, total['gap'])} · {breadth(tb, ex_key)}"))
                stage_cols: Dict[str, List[str]] = {}
                if ex_key in TREES or ex_key in ADDITIVE_TREES:
                    for ent_id in t["entity_id"]:
                        g = fr.get(ent_id)
                        d = stage_decomposition(window_sums(g, base_mask), window_sums(g, rev_mask), ex_key, scale) if g is not None else None
                        parts = {p.label: signed(m, p.contribution) for p in d.parts} if d else {}
                        for lbl in [METRIC_BY_KEY[k].label for k, _ in (TREES.get(ex_key) or ADDITIVE_TREES.get(ex_key))]:
                            stage_cols.setdefault(f"↳ {lbl}", []).append(parts.get(lbl, "–"))
                show = pd.DataFrame({ex_split[:-1]: t["entity"], "vs expected": [signed(m, v) for v in t["contribution"]]})
                if total["kind"] == "rate":
                    show["within"] = [signed(m, v) for v in t["within"]]
                    show["mix"] = [signed(m, v) for v in t["mix"]]
                    show["weight (expected → actual)"] = [f"{a:.0%} → {b:.0%}" for a, b in zip(t["weight_base"], t["weight_review"])]
                show["expected"] = [m.format(v) for v in t["base"]]
                show["actual"] = [m.format(v) for v in t["review"]]
                for k, v in stage_cols.items():
                    show[k] = v
                show["chart state"] = t["state_text"]
                show["since"] = t["since"].map(lambda d: "" if d is None or d != d else str(d))
                _df(show, hide_index=True, height=min(700, 40 + 36 * len(show)))
                st.caption("Stage columns (↳) split each entity's own gap by stage, in the same units; they explain the row, not the enterprise. "
                           "Ramping entities are younger than the maturity threshold: their contribution is arithmetic, their chart is not judged.")
                c1, c2 = st.columns([3, 1])
                with c1:
                    pick = st.selectbox("Open in Drill-down", list(t["entity_id"]), format_func=lambda i: nm.get(i, i), key="explain_pick")
                with c2:
                    st.markdown("&nbsp;")
                    if st.button("Open", key="explain_open"):
                        st.session_state["drill_path"] = ex_split
                        st.session_state["drill_entity"] = pick
                        st.session_state["drill_campaign"] = ALL_CAMPAIGNS
                        st.success(f"{nm.get(pick, pick)} is selected in the Drill-down tab.")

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

    with tab_grid:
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
            _df(paused, hide_index=True)

    with tab_in:
        st.markdown("Inputs are the levers you set: spend, budget capacity, pacing (spend ÷ budget) and the allocation of spend across "
                    "Alpha / Beta-Broad / Beta-Exact. Ranked by state, then size of change.")
        only_sig = st.toggle("Only entities and metrics with a signal", value=not filters_active, key="in_only")
        max_c = st.number_input("Max charts", 1, 60, 12, key="in_max")
        _df(_metric_table(table, "input"), hide_index=True)
        render_charts("input", with_context=False, max_charts=int(max_c), only_signals=only_sig)

    with tab_out:
        st.markdown("Outputs are everything the levers produce: demand captured, impression share and where it was lost, clicks, CTR, CPC, "
                    "Google conversions, conversion rate and cost per conversion. **Hover over a point** to see which levers (and demand) "
                    "moved for the same entity that week or the week before, and whether any of its campaigns had no spend.")
        only_sig_o = st.toggle("Only entities and metrics with a signal", value=not filters_active, key="out_only")
        max_o = st.number_input("Max charts", 1, 60, 12, key="out_max")
        _df(_metric_table(table, "output"), hide_index=True)
        render_charts("output", with_context=True, max_charts=int(max_o), only_signals=only_sig_o)

    with tab_drill:
        st.markdown("One path at a time. **Locations**: enterprise → location → campaign, a shared campaign counting half for each side. "
                    "**Tactics**: enterprise → Alpha / Beta-Broad / Beta-Exact → campaign, a shared campaign counting whole. "
                    "▲ under a chart marks a week with changes; hover a point to read them. Budget edits count when the entity's budget "
                    "capacity moved more than its usual week-to-week movement; pauses, re-enables, strategy switches and launches always count.")
        c1, c2, c3 = st.columns([1, 2, 2])
        with c1:
            path = st.radio("Path", ["Locations", "Tactics"], horizontal=True, key="drill_path")
        if path == "Locations":
            d_entities, d_frames, d_results, d_table, d_names, id_col = loc_entities, loc_frames, loc_results, loc_table, loc_names, "location_id"
        else:
            d_entities, d_frames, d_results, d_table, d_names, id_col = tac_entities, tac_frames, tac_results, tac_table, tac_names, "variant_class"
        options = list(d_entities["entity_id"]) + sorted(set(d_names) - set(d_entities["entity_id"]), key=lambda i: d_names[i])
        if not options:
            st.warning("Nothing in scope.")
        else:
            if st.session_state.get("drill_entity") not in options:
                st.session_state["drill_entity"] = options[0]
            with c2:
                ent_id = st.selectbox("Entity", options, format_func=lambda i: d_names.get(i, i), key="drill_entity")
            sub_scope = scope[scope[id_col] == ent_id]
            camp_opts = sub_scope.groupby(["campaign_id", "campaign_name"])["cost"].sum().sort_values(ascending=False).reset_index()
            camp_ids = [ALL_CAMPAIGNS] + camp_opts["campaign_id"].tolist()
            camp_name = dict(zip(camp_opts["campaign_id"], camp_opts["campaign_name"]))
            camp_name[ALL_CAMPAIGNS] = f"All {len(camp_opts)} campaigns"
            if st.session_state.get("drill_campaign") not in camp_ids:
                st.session_state["drill_campaign"] = ALL_CAMPAIGNS
            with c3:
                cid = st.selectbox("Campaign", camp_ids, format_func=lambda i: camp_name.get(i, i), key="drill_campaign")
            sub_hash = int(pd.util.hash_pandas_object(sub_scope[["campaign_id", "week_start", "cost"]]).sum())
            c_entities, c_frames, c_results, c_table, c_names = compute("campaign", settings.cache_key(), sub_hash, 0, sub_scope, settings, win)
            if cid == ALL_CAMPAIGNS:
                node_id, node_name, node_results, node_table, node_frame = ent_id, d_names.get(ent_id, ent_id), d_results, d_table, d_frames.get(ent_id)
                node_cids = sub_scope["campaign_id"].unique()
            else:
                node_id, node_name, node_results, node_table, node_frame = cid, camp_name[cid], c_results, c_table, c_frames.get(cid)
                node_cids = [cid]
            ee = entity_events(events, node_cids, node_frame, win)
            marks, hover = event_marks(ee), event_context(ee, win.weeks)
            st.markdown(f"### {node_name}")
            if node_frame is None:
                st.warning("No data for this entity in scope.")
            else:
                render_funnel_cards(node_results, node_table, node_id, marks=marks, hover=hover)
                st.markdown("**Why it moved**")
                render_stage_bars(node_frame, win)
                if cid == ALL_CAMPAIGNS and len(camp_opts) > 1:
                    ch_frames, ch_names = children_frames(sub_scope, win.weeks)
                    cm1, cm2 = st.columns([1, 3])
                    with cm1:
                        mkey = st.selectbox("Who moved it within this entity, by campaign", FUNNEL_KEYS, index=FUNNEL_KEYS.index("conversions"),
                                            format_func=lambda k: METRIC_BY_KEY[k].label, key="drill_metric")
                    cm_ = METRIC_BY_KEY[mkey]
                    t, total = entity_contributions(ch_frames, ch_names, cm_, win)
                    t = _with_states(t, c_table, mkey)
                    with cm2:
                        st.markdown(_md(f"{node_name} {cm_.label}: expected {cm_.format(total['base'])}, actual {cm_.format(total['review'])}, "
                                        f"gap {signed(cm_, total['gap'])}. Contributions sum to the gap exactly; the chart state is the campaign's own."))
                    show = pd.DataFrame({"campaign": t["entity"], "vs expected": [signed(cm_, v) for v in t["contribution"]]})
                    if total["kind"] == "rate":
                        show["within"] = [signed(cm_, v) for v in t["within"]]
                        show["mix"] = [signed(cm_, v) for v in t["mix"]]
                    show["expected"] = [cm_.format(v) for v in t["base"]]
                    show["actual"] = [cm_.format(v) for v in t["review"]]
                    show["chart state"] = t["state_text"]
                    _df(show, hide_index=True)
                st.markdown(f"**What changed** · budget threshold for this entity: a week-to-week change above "
                            f"${ee.url:,.0f}/wk (its usual movement over the baseline) counts; smaller edits are listed but not marked.")
                log = _changes_table(ee, win.baseline_start)
                if log.empty:
                    st.caption("No reported changes since the start of the baseline.")
                else:
                    _df(log, hide_index=True, height=min(360, 40 + 36 * len(log)))
                st.markdown("**Charts** · hover a point for that week's changes and the week before; ▲ marks a week with changes.")
                cols = st.columns(2)
                shown = 0
                for key in FUNNEL_KEYS:
                    if (node_id, key) not in node_results:
                        continue
                    r = _ent_row(node_table, key, node_id)
                    m = METRIC_BY_KEY[key]
                    with cols[shown % 2]:
                        st.markdown(_md(f"**{m.label}** · {badge(r.state, r.direction) if r is not None else ''}"))
                        _plot(xmr_figure(node_results[(node_id, key)], m, "", hover_context=hover, context_label="changes", marks=marks,
                                         show_mr=False, height=240))
                        if r is not None:
                            st.caption(_md(f"{r.narration} · {subtitle(node_results[(node_id, key)], m)}"))
                            near = nearby_events(ee, r.since if r.state in ("shift", "one_off", "ended") else None)
                            if near:
                                st.caption(_md("Changes nearby: " + " | ".join(near)))
                    shown += 1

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
- **Paused campaigns** (no spend after spending in the previous four weeks) are context: listed on the State grid tab and in the
  hover text of the entity they belong to; a zero week still counts as a Rule 1 signal because it is a real change.

#### How the Overview and Explain tabs attribute a move
- **Expected** is the baseline window (known-cause weeks removed) scaled to the length of the review window; **actual** is the
  review window; the **gap** is actual minus expected. For a volume the gap is in units; for a rate it is in points.
- **By stage.** On window totals the funnel is an exact identity: conversions = eligible impressions × impression share × CTR ×
  conversion rate, and cost per conversion = cost per 1,000 impressions ÷ CTR ÷ conversion rate (the 1,000 cancels). Each stage's
  contribution is sign × L(actual, expected) × ln(stage actual ÷ stage expected), with L the logarithmic mean, so the contributions
  sum exactly to the gap. Impression share splits additively into share lost to budget and share lost to rank. The chart's central
  line is the mean of weekly values while the decomposition uses window totals, so the two agree in direction and nearly in size.
- **By entity.** Volumes add, so the enterprise gap is exactly the sum of the entity gaps. For a rate, the enterprise rate is the
  denominator-weighted mean of entity rates; its change splits into *within* (an entity's own rate moved, weighted by its average
  share of the denominator) and *mix* (the denominator shifted toward entities whose rate differs from the enterprise rate).
  Within and mix sum exactly to the enterprise change. An entity with no denominator in one window has a within term of zero.

#### The change log (Drill-down and "What changed this week")
- **Source.** Days on which a campaign's daily budget, status or bidding strategy differs from the previous reported day, from the
  same two tables (the SQL is below). Two events are derived from spend: a launch (first week with spend) and a no-spend week
  (zero spend after spend in the previous four weeks, unless a pause was reported that week). Target CPA / ROAS values, keyword,
  negative and ad edits, and Google's own automated bid moves are not in the feed; they need Google Ads change history.
- **Meaningful budget change.** The entity's weekly budget capacity gets a moving-range chart over the baseline. A week-to-week
  change larger than the upper range limit (3.268 × the mean moving range), with a floor of \\$1 or 0.5%, counts; smaller edits are
  listed but not marked. A flat history has a mean moving range of zero, so every real edit counts; a wobbly history filters the
  small ones. Pauses, re-enables, strategy switches, launches and no-spend weeks always count.
- **Reading rule.** For each output signal the drill-down lists the changes in the signal's start week and the two weeks before.
  That is alignment, not attribution: the stage and entity decompositions say how much, the change log says what was done.

#### Metric registry
""")
        st.dataframe(pd.DataFrame([dict(key=m.key, label=m.label, role=m.role, kind=m.kind, numerator=m.numerator,
                                        denominator=m.denominator or "", min_denominator=m.min_den, matures=m.matures,
                                        description=m.description) for m in METRICS]), use_container_width=True, hide_index=True)
        st.markdown("#### Campaign → location mapping (current)")
        st.caption("Derived from campaign names until a governed mapping table is set in LOCATION_MAP_TABLE at the top of this file "
                   "(columns: CAMPAIGN_ID, LOCATION_ID, LOCATION_NAME, ALLOCATION_WEIGHT, EFFECTIVE_FROM, EFFECTIVE_TO). "
                   "Shared campaigns (A/B) are split 50/50 as a placeholder.")
        _df(cmap.sort_values(["location_id", "campaign_id"]), hide_index=True, height=300)
        st.markdown("#### SQL")
        st.code(weekly_sql(), language="sql")
        st.code(changes_sql(), language="sql")


def _running_under_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__" or _running_under_streamlit():
    main()
