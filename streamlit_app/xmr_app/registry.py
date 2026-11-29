"""Metric registry: the per-metric decisions that drive the charts.

Each metric is a numerator (and optional denominator) over the weekly campaign table. Rates are
ratio-of-sums at whatever scope is being charted, never averages of ratios.

role        : "input" (levers and upstream conditions) or "output" (what the business cares about)
kind        : "volume" (additive; may get a trend-adjusted baseline at aggregate scopes) or "rate"
good        : "up" / "down" / None, used only to colour the direction of a change
min_den     : minimum denominator for a week to be charted (rates only); smaller weeks are blanked
trend       : "auto" (trend-adjust at enterprise / campaign-type / program scope), "never"
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    role: str                 # input | output
    kind: str                 # volume | rate
    numerator: str
    denominator: Optional[str] = None
    fmt: str = "{:,.0f}"      # python format for display
    good: Optional[str] = None
    min_den: float = 0.0
    trend: str = "auto"
    description: str = ""
    matures: bool = False     # conversions are restated for days after the week closes; spend and clicks are not

    def format(self, v) -> str:
        try:
            if v is None or (isinstance(v, float) and v != v):
                return "–"
            return self.fmt.format(v)
        except (ValueError, TypeError):
            return str(v)


METRICS: List[Metric] = [
    # ---------------- inputs: what we and the auction control, upstream of a conversion
    Metric("spend", "Spend ($)", "input", "volume", "cost", None, "${:,.0f}", None, 0, "auto",
           "Weekly cost. The primary lever."),
    Metric("budget", "Budget capacity ($, sum of daily budgets)", "input", "volume", "budget", None, "${:,.0f}", None, 0, "auto",
           "Sum of each day's campaign daily budget across the week: the spend ceiling you set."),
    Metric("eligible_impressions", "Eligible impressions (demand)", "input", "volume", "eligible_impressions", None, "{:,.0f}", None, 0, "auto",
           "Google's estimate of auctions you were eligible for: a proxy for local search demand. Search campaigns only."),
    Metric("impressions", "Impressions", "input", "volume", "impressions", None, "{:,.0f}", None, 0, "auto",
           "Impressions served."),
    Metric("impression_share", "Impression share", "input", "rate", "impressions", "eligible_impressions", "{:.1%}", "up", 2000, "never",
           "Impressions / eligible impressions."),
    Metric("budget_lost_is", "Lost IS (budget)", "input", "rate", "budget_lost_impressions", "eligible_impressions", "{:.1%}", "down", 2000, "never",
           "Share of eligible impressions lost because the budget ran out. Up means the budget binds."),
    Metric("rank_lost_is", "Lost IS (rank)", "input", "rate", "rank_lost_impressions", "eligible_impressions", "{:.1%}", "down", 2000, "never",
           "Share of eligible impressions lost to ad rank (bids, quality). Up means the auction got harder."),
    Metric("top_is_rate", "Top-of-page rate", "input", "rate", "top_impressions", "impressions", "{:.1%}", "up", 500, "never",
           "Share of impressions shown above the organic results."),
    Metric("clicks", "Clicks", "input", "volume", "clicks", None, "{:,.0f}", None, 0, "auto", "Clicks."),
    Metric("ctr", "CTR", "input", "rate", "clicks", "impressions", "{:.2%}", "up", 500, "never", "Clicks / impressions."),
    Metric("cpc", "CPC ($)", "input", "rate", "cost", "clicks", "${:,.2f}", "down", 50, "never", "Cost / clicks."),
    # ---------------- outputs: what the business is buying
    Metric("conversions", "Conversions (all primary)", "output", "volume", "conversions", None, "{:,.0f}", "up", 0, "auto",
           "Google's primary conversion count (calls, store visits and other primary actions).", matures=True),
    Metric("relevant_calls", "Relevant calls (CTM)", "output", "volume", "relevant_calls", None, "{:,.0f}", "up", 0, "auto",
           "CallTrackingMetrics relevant calls.", matures=True),
    Metric("calls_60s", "Calls 60s+", "output", "volume", "calls_60s", None, "{:,.0f}", "up", 0, "auto",
           "Calls of at least 60 seconds.", matures=True),
    Metric("store_visits", "Store visits (est.)", "output", "volume", "store_visits", None, "{:,.0f}", "up", 0, "auto",
           "Google-estimated store visits. Modelled, lagged and restated; treat with care.", matures=True),
    Metric("conv_rate", "Conversion rate", "output", "rate", "conversions", "clicks", "{:.1%}", "up", 50, "never",
           "Conversions / clicks.", matures=True),
    Metric("call_rate", "Relevant-call rate", "output", "rate", "relevant_calls", "clicks", "{:.1%}", "up", 50, "never",
           "Relevant calls / clicks.", matures=True),
    Metric("cost_per_conv", "Cost per conversion ($)", "output", "rate", "cost", "conversions", "${:,.2f}", "down", 10, "never",
           "Cost / conversions.", matures=True),
    Metric("cost_per_call", "Cost per relevant call ($)", "output", "rate", "cost", "relevant_calls", "${:,.2f}", "down", 10, "never",
           "Cost / relevant calls.", matures=True),
]

METRIC_BY_KEY: Dict[str, Metric] = {m.key: m for m in METRICS}
INPUT_METRICS: List[Metric] = [m for m in METRICS if m.role == "input"]
OUTPUT_METRICS: List[Metric] = [m for m in METRICS if m.role == "output"]

# Raw weekly columns that every scope aggregation needs (sum over campaigns, times allocation weight).
ADDITIVE_COLUMNS: List[str] = sorted({m.numerator for m in METRICS} | {m.denominator for m in METRICS if m.denominator})
