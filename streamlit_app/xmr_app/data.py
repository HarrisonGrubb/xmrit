"""Data access: Snowflake SQL at the weekly x campaign grain, a demo fallback, and scope aggregation.

Why weekly x campaign: the weekly grain removes the day-of-week pattern (notebook section 1), and
campaign is the lowest unit of allocation, so every scope (enterprise, campaign type, program,
location, campaign) is a weighted sum over this one frame.

Source precedence: the FEED table is a full daily refresh of a rolling window (restated
conversions included), the HISTORY table is a one-time backfill whose tail is a stale snapshot.
So: HISTORY strictly before the first FEED date, FEED from there on.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config
from .registry import ADDITIVE_COLUMNS

RAW_COLUMNS = {
    "cost": "COST__GOOGLE_ADS",
    "budget": "CAMPAIGN_DAILY_BUDGET__GOOGLE_ADS",
    "impressions": "IMPRESSIONS__GOOGLE_ADS",
    "clicks": "CLICKS__GOOGLE_ADS",
    "conversions": "CONVERSIONS__GOOGLE_ADS",
    "all_conversions": "ALL_CONV___GOOGLE_ADS",
    "relevant_calls": "CTM_RELEVANT_CALLS_VETERINARY_EMERGENCY_GROUP__GOOGLE_ADS",
    "calls_60s": "N_60_SECOND__CONVERSION_VETERINARY_EMERGENCY_GROUP__GOOGLE_ADS",
    "calls_30_60s": "N_30_60_SECOND_CALL_CONVERSION_VETERINARY_EMERGENCY_GROUP__GOOGLE_ADS",
    "store_visits": "STORE_VISITS_VETERINARY_EMERGENCY_GROUP__GOOGLE_ADS",
    "lp_views": "LP_LANDING_PAGE_VIEW_VETERINARY_EMERGENCY_GROUP__GOOGLE_ADS",
    "eligible_impressions": "TOTAL_ELIGIBLE_IMPRESSIONS__ESTIMATED__GOOGLE_ADS",
    "budget_lost_impressions": "TOTAL_BUDGET_LOST_IMPRESSIONS__ESTIMATED__GOOGLE_ADS",
    "rank_lost_impressions": "TOTAL_RANK_LOST_IMPRESSIONS__ESTIMATED__GOOGLE_ADS",
    "top_impressions": "TOTAL_TOP_IMPRESSIONS__GOOGLE_ADS",
    "abs_top_impressions": "TOTAL_ABSOLUTE_TOP_IMPRESSIONS__GOOGLE_ADS",
}
DIM_COLUMNS = ["DATE", "CAMPAIGN_ID__GOOGLE_ADS", "CAMPAIGN__GOOGLE_ADS", "CAMPAIGN_TYPE__GOOGLE_ADS",
               "ADVERTISING_SUB_CHANNEL__GOOGLE_ADS", "CAMPAIGN_STATUS__GOOGLE_ADS",
               "BIDDING_STRATEGY_TYPE__GOOGLE_ADS", "START_DATE_CAMPAIGN__GOOGLE_ADS"]


def weekly_sql(history_table: str = config.HISTORY_TABLE, feed_table: str = config.FEED_TABLE) -> str:
    cols = ", ".join(DIM_COLUMNS + list(RAW_COLUMNS.values()))
    sums = ",\n       ".join(f"SUM({raw}) AS {alias}" for alias, raw in RAW_COLUMNS.items())
    return f"""
WITH src AS (
    SELECT {cols} FROM {history_table}
    WHERE DATE < (SELECT MIN(DATE) FROM {feed_table})
    UNION ALL
    SELECT {cols} FROM {feed_table}
)
SELECT DATEADD('day', -(DAYOFWEEKISO(DATE) - 1), DATE)::DATE AS week_start,
       CAMPAIGN_ID__GOOGLE_ADS AS campaign_id,
       MAX(CAMPAIGN__GOOGLE_ADS) AS campaign_name,
       MAX(CAMPAIGN_TYPE__GOOGLE_ADS) AS campaign_type,
       MAX(ADVERTISING_SUB_CHANNEL__GOOGLE_ADS) AS sub_channel,
       MAX(CAMPAIGN_STATUS__GOOGLE_ADS) AS campaign_status,
       MAX(BIDDING_STRATEGY_TYPE__GOOGLE_ADS) AS bidding_strategy,
       MIN(START_DATE_CAMPAIGN__GOOGLE_ADS) AS campaign_start_date,
       COUNT(DISTINCT DATE) AS days_in_week,
       MAX(DATE) AS last_date_in_week,
       {sums}
FROM src
GROUP BY 1, 2
"""


def status_sql(feed_table: str = config.FEED_TABLE) -> str:
    return f"SELECT MAX(DATE) AS max_date, MIN(DATE) AS feed_start, COUNT(DISTINCT DATE) AS feed_days FROM {feed_table}"


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]
    df["week_start"] = pd.to_datetime(df["week_start"])
    df["campaign_start_date"] = pd.to_datetime(df["campaign_start_date"], errors="coerce")
    df["last_date_in_week"] = pd.to_datetime(df["last_date_in_week"], errors="coerce")
    df["campaign_id"] = df["campaign_id"].astype(str)
    for c in RAW_COLUMNS:
        # a NULL on an exported row is a zero (paused campaigns report NULL cost); absent weeks stay NaN later
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float).fillna(0.0)
    return df


def load_weekly_snowflake(session) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Run the weekly aggregation in Snowflake. ``session`` is a Snowpark session."""
    df = session.sql(weekly_sql()).to_pandas()
    st = session.sql(status_sql()).to_pandas()
    st.columns = [c.lower() for c in st.columns]
    status = dict(max_date=pd.to_datetime(st["max_date"].iloc[0]).date(),
                  feed_start=pd.to_datetime(st["feed_start"].iloc[0]).date(),
                  source="snowflake")
    return _normalise(df), status


# ------------------------------------------------------------------ demo data (no Snowflake)
def demo_weekly(seed: int = 7, n_locations: int = 36, weeks: int = 106) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Synthetic weekly x campaign frame in the same shape as the SQL output, with known injected events.

    Injected: enterprise growth from location openings; location 'demoville' budget-capped from week 92
    (lost IS budget up, spend flat, relevant calls down); one-off spend spike at 'springfield' week 100.
    """
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(date.today() - timedelta(days=date.today().weekday() + 1))  # last Sunday
    week_starts = pd.date_range(end=end - pd.Timedelta(days=6), periods=weeks, freq="7D")
    states = ["TX", "CA", "FL", "NY", "IL", "MA", "AZ", "CO", "WA", "GA"]
    rows = []
    for i in range(n_locations):
        loc = f"{['Demoville','Springfield','Riverton','Fairview','Oakridge','Lakeside','Hillcrest','Maplewood','Brookside','Kingston'][i % 10]}{i:02d}{states[i % 10]}"
        opened = week_starts[0] - pd.Timedelta(weeks=int(rng.integers(0, 60))) if i < n_locations - 6 else week_starts[int(rng.integers(20, 90))]
        plateau = rng.lognormal(np.log(4000), 0.35)
        for variant, share in (("Alpha", 0.6), ("Beta-Broad", 0.4)):
            cid = f"demo{i:03d}{variant[0]}"
            name = f"VEG_NBS_Tier3_{loc}_{variant}"
            for w in week_starts:
                age = (w - opened).days / 7
                if age < 0:
                    continue
                ramp = 1 - np.exp(-max(age, 0.5) / 8)
                spend = plateau * share * ramp * rng.lognormal(0, 0.06)
                if loc.startswith("Demoville") and w >= week_starts[92]:
                    spend = plateau * share * 0.92 * rng.lognormal(0, 0.04)
                if loc.startswith("Springfield") and variant == "Alpha" and w == week_starts[100]:
                    spend *= 1.8
                cpc = rng.lognormal(np.log(9), 0.05)
                clicks = spend / cpc
                ctr = 0.08 * rng.lognormal(0, 0.05)
                impressions = clicks / ctr
                eligible = impressions / (0.55 * rng.lognormal(0, 0.04))
                budget_lost = (eligible - impressions) * (0.35 if not (loc.startswith("Demoville") and w >= week_starts[92]) else 0.6)
                rank_lost = eligible - impressions - budget_lost
                call_rate = 0.11 * rng.lognormal(0, 0.08)
                if loc.startswith("Demoville") and w >= week_starts[92]:
                    call_rate *= 0.85
                calls = clicks * call_rate
                rows.append(dict(
                    week_start=w, campaign_id=cid, campaign_name=name, campaign_type="SEARCH", sub_channel="UNSPECIFIED",
                    campaign_status="ENABLED", bidding_strategy="MAXIMIZE_CONVERSIONS", campaign_start_date=opened,
                    days_in_week=7, last_date_in_week=w + pd.Timedelta(days=6),
                    cost=spend, budget=spend * 1.15, impressions=impressions, clicks=clicks,
                    conversions=calls * 2.3, all_conversions=calls * 2.6, relevant_calls=calls, calls_60s=calls * 1.05,
                    calls_30_60s=calls * 0.1, store_visits=calls * 1.1, lp_views=clicks * 0.9,
                    eligible_impressions=eligible, budget_lost_impressions=budget_lost, rank_lost_impressions=rank_lost,
                    top_impressions=impressions * 0.7, abs_top_impressions=impressions * 0.35))
    df = pd.DataFrame(rows)
    status = dict(max_date=(week_starts[-1] + pd.Timedelta(days=6)).date(), feed_start=week_starts[-26].date(), source="demo")
    return _normalise(df), status


# ------------------------------------------------------------------ calendar helpers
def complete_weeks(df: pd.DataFrame, max_date: date) -> pd.DatetimeIndex:
    """Weeks whose Sunday is strictly before the latest loaded day (the loaded day itself may be partial)."""
    weeks = pd.DatetimeIndex(sorted(df["week_start"].unique()))
    return weeks[(weeks + pd.Timedelta(days=6)) < pd.Timestamp(max_date)]


def provisional_weeks(weeks: pd.DatetimeIndex, max_date: date, lag_days: int) -> np.ndarray:
    """Weeks whose last day is within ``lag_days`` of the latest loaded day: conversions still maturing."""
    cutoff = pd.Timestamp(max_date) - pd.Timedelta(days=lag_days)
    return np.asarray((weeks + pd.Timedelta(days=6)) > cutoff)


# ------------------------------------------------------------------ scope aggregation
def attach_mapping(weekly: pd.DataFrame, cmap: pd.DataFrame) -> pd.DataFrame:
    """Join the mapping (possibly many rows per campaign) and apply allocation weights to additive columns."""
    m = cmap[["campaign_id", "location_id", "location_name", "allocation_weight", "program", "variant", "shared", "is_new_launch"]]
    out = weekly.merge(m, on="campaign_id", how="left")
    out["location_id"] = out["location_id"].fillna("(unmapped)")
    out["location_name"] = out["location_name"].fillna("(unmapped)")
    out["allocation_weight"] = out["allocation_weight"].fillna(1.0)
    out["program"] = out["program"].fillna("OTHER")
    for c in ADDITIVE_COLUMNS:
        out[c] = out[c] * out["allocation_weight"]
    return out


def location_start_dates(mapped: pd.DataFrame) -> pd.Series:
    """First campaign start date per location (the opening proxy until a locations table exists)."""
    return mapped.groupby("location_id")["campaign_start_date"].min()


def aggregate(mapped: pd.DataFrame, level: str, weeks: pd.DatetimeIndex, judge_start: pd.Timestamp,
              maturity_weeks: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sum additive columns by (entity, week) for one scope level.

    level: enterprise | campaign_type | program | location | campaign
    Returns (long frame with entity_id, entity_name, week_start, <additive columns>) and an entity table.
    """
    df = mapped[mapped["week_start"].isin(weeks)].copy()
    if level == "enterprise":
        starts = location_start_dates(df)
        mature_cut = judge_start - pd.Timedelta(weeks=maturity_weeks)
        mature = starts[starts <= mature_cut].index
        df["entity_id"] = np.where(df["location_id"].isin(mature), "same_store", "new")
        all_ = df.copy()
        all_["entity_id"] = "all"
        df = pd.concat([all_, df])
        names = {"all": "All locations", "same_store": f"Same-store (locations open ≥{maturity_weeks} wks)",
                 "new": f"New locations (<{maturity_weeks} wks)"}
        df["entity_name"] = df["entity_id"].map(names)
    elif level == "campaign_type":
        df["entity_id"] = df["campaign_type"]
        df["entity_name"] = df["campaign_type"]
    elif level == "program":
        df["entity_id"] = df["program"]
        df["entity_name"] = df["program"]
    elif level == "location":
        df["entity_id"] = df["location_id"]
        df["entity_name"] = df["location_name"]
    elif level == "campaign":
        # a campaign's own series must not be weight-split, so undo the allocation weighting
        for c in ADDITIVE_COLUMNS:
            df[c] = df[c] / df["allocation_weight"]
        df = df.drop_duplicates(["campaign_id", "week_start"])
        df["entity_id"] = df["campaign_id"]
        df["entity_name"] = df["campaign_name"]
    else:
        raise ValueError(level)
    agg = df.groupby(["entity_id", "entity_name", "week_start"], as_index=False)[ADDITIVE_COLUMNS].sum(min_count=1)
    entities = (df.groupby(["entity_id", "entity_name"])
                  .agg(first_week=("week_start", "min"), last_week=("week_start", "max"),
                       start_date=("campaign_start_date", "min"),
                       spend_total=("cost", "sum"), n_campaigns=("campaign_id", "nunique"))
                  .reset_index())
    # opening proxy: the earliest Google campaign start date (older than the data when the history is truncated)
    entities["start_date"] = entities["start_date"].fillna(entities["first_week"])
    entities["age_weeks"] = ((judge_start - entities["start_date"]).dt.days // 7).astype(int)
    entities["ramping"] = entities["age_weeks"] < maturity_weeks
    if level == "enterprise":
        entities.loc[entities["entity_id"] == "new", "ramping"] = True
        entities.loc[entities["entity_id"] != "new", "ramping"] = False
    return agg, entities


def entity_frames(agg: pd.DataFrame, weeks: pd.DatetimeIndex) -> Dict[str, pd.DataFrame]:
    """Pre-slice the aggregate once: entity_id -> frame of additive columns on the full week index."""
    out = {}
    for ent, g in agg.groupby("entity_id"):
        out[ent] = g.set_index("week_start")[ADDITIVE_COLUMNS].reindex(weeks).astype(float)
    return out


def series_from_frame(g: pd.DataFrame, numerator: str, denominator: Optional[str], min_den: float = 0.0) -> Tuple[pd.Series, pd.Series]:
    """Metric series for one entity frame (NaN where absent or below the denominator floor)."""
    num = g[numerator]
    if denominator is None:
        return num, pd.Series(np.nan, index=g.index)
    den = g[denominator]
    val = (num / den.where(den > 0)).where(den >= min_den)
    return val, den


def series_for(agg: pd.DataFrame, entity_id: str, numerator: str, denominator: Optional[str],
               weeks: pd.DatetimeIndex, min_den: float = 0.0) -> Tuple[pd.Series, pd.Series]:
    """Convenience wrapper around entity_frames/series_from_frame for one-off use."""
    g = agg[agg["entity_id"] == entity_id].set_index("week_start")[ADDITIVE_COLUMNS].reindex(weeks).astype(float)
    return series_from_frame(g, numerator, denominator, min_den)
