"""Defaults and the settings object. Everything a reviewer may want to change lives here."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date
from typing import List, Optional, Tuple

HISTORY_TABLE = "RAW_FUNNEL.GOOGLE_PAID_SEARCH.TABLE_GOOGLE_PAID_SEARCH_CAMPAIGN_HISTORY"
FEED_TABLE = "RAW_FUNNEL.GOOGLE_PAID_SEARCH.TABLE_GOOGLE_PAID_SEARCH_CAMPAIGN_FEED"
# Optional governed mapping table (see mapping.py for the expected columns). Leave None to derive from names.
LOCATION_MAP_TABLE: Optional[str] = None

CAMPAIGN_TYPES_ALL = ["SEARCH", "PERFORMANCE_MAX", "VIDEO"]
CAMPAIGN_TYPES_DEFAULT = ["SEARCH"]


@dataclass
class Exclusion:
    """A known-cause window: plotted, kept out of every limit calculation, never flagged."""
    start: date
    end: date
    label: str


# Pre-populated from the data profile (2026-11-29). These are HYPOTHESES for the owner to confirm.
DEFAULT_EXCLUSIONS: List[Exclusion] = [
    Exclusion(date(2026, 6, 8), date(2026, 8, 9),
              "Reporting break: CTM relevant calls near zero, eligible impressions and lost-IS halved, store visits collapse. "
              "Coincides with the feed/history switch-over on 2026-06-01: confirm whether tracking outage or export artefact."),
    Exclusion(date(2026, 8, 31), date(2026, 9, 20), "CTM call-tracking gap (relevant calls 5-50% of normal for three weeks)"),
]
# Phase starts: a baseline never reaches back across one of these dates.
DEFAULT_PHASE_STARTS: List[Tuple[date, str]] = [
    (date(2025, 3, 10), "Conversion tracking step change: CTM relevant calls ~4x (new conversion actions)"),
]


@dataclass
class Settings:
    campaign_types: List[str] = field(default_factory=lambda: list(CAMPAIGN_TYPES_DEFAULT))
    programs: List[str] = field(default_factory=list)           # empty = all
    rules: Tuple[str, ...] = ("r1", "r2")
    judge_weeks: int = 8                                        # the review window
    baseline_weeks: int = 26                                    # weeks before the review window used for limits
    baseline_end: Optional[date] = None                         # pin the baseline end; None = week before the review window
    trend_mode: str = "off"                                     # off | auto | on  (volume metrics only; see DECISIONS.md)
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
