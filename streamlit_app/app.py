"""XmR charts for Google paid search: inputs, outputs, and what moved this week.

Entry point for Streamlit in Snowflake (and for local runs). All statistics live in ``xmr_app``.
"""
from __future__ import annotations

import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from xmr_app import config
from xmr_app.analysis import (STATE_LABEL, Windows, build_windows, context_text, input_context, run_level, state_grid)
from xmr_app.charts import state_heatmap, xmr_figure
from xmr_app.config import Exclusion, Settings
from xmr_app.data import (aggregate, attach_mapping, complete_weeks, demo_weekly, entity_frames, load_weekly_snowflake,
                          provisional_weeks, series_from_frame, weekly_sql)
from xmr_app.mapping import derive_location_map, program_label
from xmr_app.registry import INPUT_METRICS, METRICS, METRIC_BY_KEY, OUTPUT_METRICS

st.set_page_config(page_title="Paid search XmR", page_icon="📈", layout="wide")

LEVELS = {"enterprise": "Enterprise (all / same-store / new)", "campaign_type": "Campaign type",
          "program": "Program", "location": "Location", "campaign": "Campaign"}


# ------------------------------------------------------------------ data loading
def get_session():
    """Snowpark session: native in Streamlit in Snowflake, st.connection locally, else None (demo)."""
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
def load_mapping(weekly: pd.DataFrame, table: str | None):
    """Governed mapping table if configured and readable, else derive from campaign names."""
    if table:
        session = get_session()
        if session is not None:
            try:
                m = session.sql(f"SELECT * FROM {table}").to_pandas()
                m.columns = [c.lower() for c in m.columns]
                m["campaign_id"] = m["campaign_id"].astype(str)
                derived = derive_location_map(weekly[["campaign_id", "campaign_name"]].drop_duplicates())
                keep = derived.drop(columns=["location_id", "location_name", "allocation_weight", "map_source"]).drop_duplicates("campaign_id")
                out = m.merge(keep, on="campaign_id", how="left")
                out["map_source"] = table
                return out
            except Exception as e:  # fall back, but say so
                st.warning(f"Mapping table {table} not readable ({e}); deriving locations from campaign names.")
    return derive_location_map(weekly[["campaign_id", "campaign_name"]].drop_duplicates())


source = "demo" if os.environ.get("XMR_DEMO") == "1" else "snowflake"
try:
    weekly, status = load_data(source)
except Exception as e:
    st.warning(f"Snowflake not reachable ({e}). Showing synthetic demo data.")
    weekly, status = load_data("demo")
cmap = load_mapping(weekly, config.LOCATION_MAP_TABLE)
mapped = attach_mapping(weekly, cmap)

# ------------------------------------------------------------------ sidebar: scope and settings
with st.sidebar:
    st.title("Paid search XmR")
    st.caption(f"Data to **{status['max_date']}** · source: {status['source']} · feed from {status['feed_start']}")
    st.subheader("Scope")
    campaign_types = st.multiselect("Campaign types", config.CAMPAIGN_TYPES_ALL, default=config.CAMPAIGN_TYPES_DEFAULT,
                                    help="Paid search is SEARCH. Performance Max and YouTube have different economics; add them deliberately.")
    programs_all = sorted(mapped["program"].dropna().unique().tolist())
    programs = st.multiselect("Programs", programs_all, default=[], format_func=program_label,
                              help="Empty = all programs within the chosen campaign types.")
    level = st.radio("Level", list(LEVELS), format_func=LEVELS.get, index=0)

    st.subheader("Review window and limits")
    judge_weeks = st.slider("Review window (complete weeks)", 4, 16, 8)
    baseline_weeks = st.slider("Baseline length (weeks before the window)", 12, 52, 26)
    pin = st.toggle("Pin the baseline end date", value=False,
                    help="Off: the baseline is the weeks just before the review window and moves forward each week. "
                         "On: limits stay anchored until someone decides to move them (recommended once a review is running).")
    baseline_end = None
    if pin:
        baseline_end = st.date_input("Baseline ends on", value=status["max_date"] - timedelta(weeks=judge_weeks + 1))
    sensitive = st.toggle("Sensitive rules (add Rules 3 and 4)", value=False,
                          help="Default is Wheeler's Rule 1 plus the 8-point run rule. Zone rules find smaller shifts at the cost of more false alarms.")
    trend_mode = st.selectbox("Trend-adjust volume metrics", ["off", "auto", "on"], index=0,
                              help="off (default): flat limits; growth from openings shows as a shift up, which is true, and the same-store "
                                   "entity separates it from like-for-like change. auto/on: log-linear baseline (Wheeler's half-average "
                                   "method) for volumes; fragile when growth is uneven or the baseline is short.")
    lag_days = st.number_input("Conversion maturity lag (days)", 0, 21, 7,
                               help="Weeks ending within this many days of the latest load are drawn hollow and called provisional: Google restates conversions for days afterwards.")
    maturity_weeks = st.number_input("Same-store maturity (weeks since first campaign)", 26, 104, 52)

    with st.expander("Known-cause windows (excluded from limits)", expanded=False):
        st.caption("Pre-filled from the data profile. Confirm, edit or delete; nothing here is auto-detected at run time.")
        ex_df = pd.DataFrame([dict(start=e.start, end=e.end, label=e.label) for e in config.DEFAULT_EXCLUSIONS])
        ex_df = st.data_editor(ex_df, num_rows="dynamic", use_container_width=True, hide_index=True,
                               column_config={"start": st.column_config.DateColumn("start"), "end": st.column_config.DateColumn("end")})
        ph_df = pd.DataFrame([dict(start=p[0], label=p[1]) for p in config.DEFAULT_PHASE_STARTS])
        st.caption("Phase starts (a baseline never reaches back across one):")
        ph_df = st.data_editor(ph_df, num_rows="dynamic", use_container_width=True, hide_index=True,
                               column_config={"start": st.column_config.DateColumn("start")})

exclusions = [Exclusion(pd.Timestamp(r.start).date(), pd.Timestamp(r.end).date(), str(r.label))
              for r in ex_df.dropna(subset=["start", "end"]).itertuples()]
phases = [(pd.Timestamp(r.start).date(), str(r.label)) for r in ph_df.dropna(subset=["start"]).itertuples()]
settings = Settings(campaign_types=campaign_types, programs=programs,
                    rules=("r1", "r2", "r3", "r4") if sensitive else ("r1", "r2"),
                    judge_weeks=judge_weeks, baseline_weeks=baseline_weeks, baseline_end=baseline_end,
                    trend_mode=trend_mode, conversion_lag_days=int(lag_days), maturity_weeks=int(maturity_weeks),
                    exclusions=exclusions, phase_starts=phases)

# ------------------------------------------------------------------ compute
scope = mapped[mapped["campaign_type"].isin(settings.campaign_types)]
if settings.programs:
    scope = scope[scope["program"].isin(settings.programs)]
if scope.empty:
    st.error("No campaigns match the scope filters.")
    st.stop()

weeks = complete_weeks(scope, status["max_date"])
if len(weeks) < settings.judge_weeks + settings.min_baseline_points:
    st.error("Not enough complete weeks for a review window plus a baseline.")
    st.stop()
prov = provisional_weeks(weeks, status["max_date"], settings.conversion_lag_days)
win = build_windows(weeks, settings, prov)


@st.cache_data(show_spinner="Computing charts…")
def compute(level: str, settings_key: str, scope_hash: int, max_date: date, max_entities: int,
            _scope: pd.DataFrame, _settings: Settings, _win: Windows):
    agg, entities = aggregate(_scope, level, _win.weeks, _win.judge_start, _settings.maturity_weeks)
    # only entities alive in the review window are worth charting
    alive = agg[agg["week_start"] >= _win.judge_start].groupby("entity_id")["cost"].sum()
    entities = entities[entities["entity_id"].isin(alive[alive > 0].index)].sort_values("spend_total", ascending=False)
    if level == "campaign" and max_entities:
        entities = entities.head(max_entities)
    frames = entity_frames(agg[agg["entity_id"].isin(entities["entity_id"])], _win.weeks)

    def series_fn(ent, m):
        return series_from_frame(frames[ent], m.numerator, m.denominator, m.min_den)

    results, table = run_level(agg, entities, level, _win, _settings, METRICS, series_fn)
    return agg, entities, results, table


scope_hash = int(pd.util.hash_pandas_object(scope[["campaign_id", "week_start", "cost"]]).sum())
max_entities = 0
if level == "campaign":
    max_entities = int(st.sidebar.number_input("Campaigns to analyse (largest by spend)", 20, 1000, 150, step=10))
agg, entities, results, table = compute(level, settings.cache_key(), scope_hash, status["max_date"], max_entities, scope, settings, win)

# ------------------------------------------------------------------ header
latest_week = weeks[-1]
st.title("What moved in paid search?")
st.caption(
    f"Latest complete week: **{latest_week.date()} to {(latest_week + pd.Timedelta(days=6)).date()}** · "
    f"review window: last {settings.judge_weeks} weeks · limits from **{win.baseline_start.date()} to {win.baseline_end.date()}**"
    + (f" · {win.phase_note}" if win.phase_note else "")
    + f" · rules: {'1+2+3+4' if sensitive else '1+2'} · {len(entities)} {LEVELS[level].split(' ')[0].lower()} entities · "
    f"mapping: {cmap['map_source'].iloc[0]}")
if (win.excluded & win.baseline).any():
    st.info(f"{int((win.excluded & win.baseline).sum())} baseline weeks fall inside known-cause windows and are excluded from the limits.")

tab_over, tab_in, tab_out, tab_drill, tab_about = st.tabs(["Overview", "Inputs", "Outputs", "Drill-down", "Method & data"])


def _subtitle(res, m):
    return "; ".join(res.notes) + (f" · min denominator {m.min_den:g}" if m.min_den else "")


def _metric_table(t: pd.DataFrame, role: str):
    cols = ["entity", "metric", "state_label", "direction", "since", "periods", "latest_fmt", "cl_fmt", "latest_vs_cl_pct", "rules", "provisional", "low_volume"]
    tt = t[t["role"] == role][cols].rename(columns={
        "state_label": "state", "latest_fmt": "latest", "cl_fmt": "central line", "latest_vs_cl_pct": "latest vs CL (%)",
        "periods": "weeks", "low_volume": "low volume"}).copy()
    tt["latest vs CL (%)"] = (tt["latest vs CL (%)"] * 100).round(1)
    return tt


def _plot(fig):
    """st.plotly_chart with the width argument this Streamlit version understands."""
    try:
        major, minor = (int(v) for v in st.__version__.split(".")[:2])
    except Exception:
        major, minor = 1, 0
    if (major, minor) >= (1, 49):
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


def _render_charts(t: pd.DataFrame, role: str, with_context: bool, max_charts: int, only_signals: bool):
    sub = t[t["role"] == role]
    if only_signals:
        sub = sub[sub["state"].isin(["shift", "one_off", "watch"])]
    if sub.empty:
        st.success("Nothing to show: no signals in the review window." if only_signals else "No charts.")
        return
    shown = 0
    for r in sub.itertuples():
        if shown >= max_charts:
            st.caption(f"{len(sub) - shown} more not shown; raise the chart limit or narrow the scope.")
            break
        res = results[(r.entity_id, r.metric_key)]
        m = METRIC_BY_KEY[r.metric_key]
        ctx = None
        if with_context:
            ctx_map = input_context(t, results, r.entity_id, win.weeks, METRICS)
            ctx = context_text(ctx_map, win.weeks)
        st.markdown(f"**{r.entity} · {m.label}** — {STATE_LABEL[r.state]}: {r.narration}")
        _plot(xmr_figure(res, m, f"{m.label} · {r.entity}", hover_context=ctx, subtitle=_subtitle(res, m)))
        shown += 1


with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    n_shift = int((table["state"] == "shift").sum()) if len(table) else 0
    n_one = int((table["state"] == "one_off").sum()) if len(table) else 0
    n_in = int(((table["role"] == "input") & table["state"].isin(["shift", "one_off"])).sum()) if len(table) else 0
    n_out = int(((table["role"] == "output") & table["state"].isin(["shift", "one_off"])).sum()) if len(table) else 0
    c1.metric("Charts", len(table))
    c2.metric("Sustained shifts", n_shift)
    c3.metric("One-offs", n_one)
    c4.metric("Signals: inputs / outputs", f"{n_in} / {n_out}")
    st.markdown("**State grid** — one cell per entity and metric, judged over the review window. Hover for the sentence. "
                "Inputs are the left block, outputs the right.")
    if len(table):
        grid = state_grid(table, INPUT_METRICS + OUTPUT_METRICS)
        narr = {(r.entity, r.metric): r.narration for r in table.itertuples()}
        if len(grid.index) > 60:
            st.caption(f"Showing the 60 largest of {len(grid.index)} entities by spend; use Drill-down for the rest.")
            top = entities.sort_values("spend_total", ascending=False)["entity_name"].head(60)
            grid = grid.loc[[e for e in top if e in grid.index]]
        _plot(state_heatmap(grid, narr, "Shift (red) · one-off / watch (orange) · ramping (blue) · noise (green) · n/a (grey)"))
        st.markdown("**Executive summary** — every sustained shift and one-off, in plain words:")
        for r in table[table["state"].isin(["shift", "one_off"])].head(40).itertuples():
            st.markdown(f"- {'🟥' if r.state == 'shift' else '🟧'} **{r.entity} · {r.metric}** — {r.narration}")

with tab_in:
    st.markdown("Inputs are the levers and upstream conditions: spend, budget, demand, impression share, auction position, CPC. "
                "Ranked by state, then size of change.")
    only_sig = st.toggle("Only entities and metrics with a signal", value=True, key="in_only")
    max_c = st.number_input("Max charts", 1, 60, 12, key="in_max")
    st.dataframe(_metric_table(table, "input"), use_container_width=True, hide_index=True)
    _render_charts(table, "input", with_context=False, max_charts=int(max_c), only_signals=only_sig)

with tab_out:
    st.markdown("Outputs are what the spend buys: conversions, relevant calls, store visits, and their unit economics. "
                "**Hover over a point** to see which inputs for the same entity fired a rule that week or the week before.")
    only_sig_o = st.toggle("Only entities and metrics with a signal", value=True, key="out_only")
    max_o = st.number_input("Max charts", 1, 60, 12, key="out_max")
    st.dataframe(_metric_table(table, "output"), use_container_width=True, hide_index=True)
    _render_charts(table, "output", with_context=True, max_charts=int(max_o), only_signals=only_sig_o)

with tab_drill:
    ent_names = entities["entity_name"].tolist()
    chosen = st.selectbox("Entity", ent_names, index=0 if ent_names else None)
    if chosen:
        ent_id = entities.loc[entities["entity_name"] == chosen, "entity_id"].iloc[0]
        sub = table[table["entity_id"] == ent_id]
        ctx_map = input_context(table, results, ent_id, win.weeks, METRICS)
        ctx = context_text(ctx_map, win.weeks)
        left, right = st.columns(2)
        with left:
            st.markdown("#### Inputs")
            for r in sub[sub["role"] == "input"].itertuples():
                res, m = results[(r.entity_id, r.metric_key)], METRIC_BY_KEY[r.metric_key]
                _plot(xmr_figure(res, m, f"{m.label} — {STATE_LABEL[r.state]}", show_mr=False, height=300, subtitle=_subtitle(res, m)))
        with right:
            st.markdown("#### Outputs (hover for input context)")
            for r in sub[sub["role"] == "output"].itertuples():
                res, m = results[(r.entity_id, r.metric_key)], METRIC_BY_KEY[r.metric_key]
                _plot(xmr_figure(res, m, f"{m.label} — {STATE_LABEL[r.state]}", hover_context=ctx, show_mr=False, height=300,
                                 subtitle=_subtitle(res, m)))
        st.markdown("#### Narration")
        for r in sub.itertuples():
            st.markdown(f"- **{r.metric}** — {r.narration}")

with tab_about:
    st.markdown("""
#### How to read a chart
- **Central line** = the average of the baseline weeks; **dashed lines** = natural process limits at ± 2.66 × the average
  moving range. Together they are the *expected range* if nothing changes. The shaded band is the baseline; grey hatched
  windows are known causes excluded from the limits; hollow points are provisional (conversions still maturing).
- **Rule 1** (red ×): a week outside the limits. **Rule 2** (violet square): eight or more weeks on one side of the central line.
  Rules 3 and 4 (zone rules) are off by default.
- **States**: *Shift* = a sustained change, dated by a least-squares change point; *One-off* = week(s) outside the
  limits that were not sustained; *Ended run* = an 8-week run that finished inside the review window; *Watch* = zone rules
  only; *Ramping* = the entity is younger than the maturity threshold, so standard limits do not apply; *Noise* = routine
  variation, no explanation owed.
- **Rates** (CTR, CPC, impression share, conversion rate, cost per call) are ratios of weekly sums; weeks whose denominator
  is below the metric's floor are blanked rather than charted.
- **Trend-adjusted** volume charts (enterprise / type / program) fit a log-linear central line on the baseline so that growth
  from new locations is not reported as a signal every week.

#### Metric registry
""")
    st.dataframe(pd.DataFrame([dict(key=m.key, label=m.label, role=m.role, kind=m.kind, numerator=m.numerator,
                                    denominator=m.denominator or "", min_denominator=m.min_den, trend=m.trend,
                                    description=m.description) for m in METRICS]), use_container_width=True, hide_index=True)
    st.markdown("#### Campaign → location mapping (current)")
    st.caption("Derived from campaign names until a governed mapping table is configured in `xmr_app/config.py` "
               "(columns: CAMPAIGN_ID, LOCATION_ID, LOCATION_NAME, ALLOCATION_WEIGHT, EFFECTIVE_FROM, EFFECTIVE_TO). "
               "Shared campaigns (A/B) are split 50/50 as a placeholder.")
    st.dataframe(cmap.sort_values(["location_id", "campaign_id"]), use_container_width=True, hide_index=True, height=300)
    st.markdown("#### SQL")
    st.code(weekly_sql(), language="sql")
