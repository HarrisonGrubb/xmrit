"""Unit tests for the single-file app. Importing the module does not start the UI (guarded by the Streamlit runtime check)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paid_search_xmr as app  # noqa: E402


def _weeks(n):
    return pd.date_range("2025-01-06", periods=n, freq="7D")


def test_limits_match_wheeler_constants():
    x = pd.Series([10, 12, 11, 13, 12, 11, 10, 12, 13, 11, 12, 11, 10, 12, 13, 12], index=_weeks(16), dtype=float)
    res = app.xmr(x, baseline=np.ones(16, dtype=bool))
    assert abs(res.cl - x.mean()) < 1e-9
    assert abs(res.mr_bar - x.diff().abs().mean()) < 1e-9
    assert abs(res.df["unpl"].iloc[-1] - (res.cl + 2.66 * res.mr_bar)) < 1e-9
    assert abs(res.df["mr_url"].iloc[-1] - 3.268 * res.mr_bar) < 1e-9


def test_rule1_rule2_and_exclusions():
    rng = np.random.default_rng(0)
    x = pd.Series(100 + rng.normal(0, 3, 40), index=_weeks(40))
    x.iloc[20] = 150
    x.iloc[30:] += 12
    base = np.zeros(40, dtype=bool); base[:18] = True
    excl = np.zeros(40, dtype=bool); excl[20] = True
    res = app.xmr(x, base, excluded=excl, rules=("r1", "r2"))
    assert not res.df["r1"].iloc[20]
    assert res.df["r2"].iloc[-1]
    nar = app.narrate(res, "test", judge_mask=np.arange(40) >= 32)
    assert nar.state == "shift" and nar.direction == "up"


def test_recovered_pause_is_a_one_off_not_an_ongoing_drop():
    rng = np.random.default_rng(3)
    x = pd.Series(1000 + rng.normal(0, 40, 40), index=_weeks(40))
    x.iloc[33:36] = 0                                   # three-week pause, then back to normal
    base = np.zeros(40, dtype=bool); base[:26] = True
    res = app.xmr(x, base, rules=("r1", "r2"))
    nar = app.narrate(res, "spend", judge_mask=np.arange(40) >= 32, fmt=lambda v: f"${v:,.0f}")
    assert nar.state == "one_off" and "3 such weeks" in nar.sentence and "come back inside" in nar.sentence


def test_rules_handle_nan_and_constant_series():
    dev = np.array([1, np.nan, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    flags = app.detect_signals(dev, sigma=1.0, rules=("r1", "r2"))
    assert not flags["r2"][0] and flags["r2"][-1]
    const = pd.Series(5.0, index=_weeks(20))
    res = app.xmr(const, np.ones(20, dtype=bool))
    assert not res.df["signal"].any()


def test_trend_chart_removes_most_steady_growth():
    n = 60
    rng = np.random.default_rng(1)
    x = pd.Series(1000 * np.exp(0.01 * np.arange(n) + rng.normal(0, 0.02, n)), index=_weeks(n))
    base = np.zeros(n, dtype=bool); base[:30] = True
    res, flat = app.xmr_trend(x, base), app.xmr(x, base)
    assert res.mode == "trend" and abs(res.slope_per_period - 0.01) < 0.003
    assert flat.df["r2"].sum() > 0.5 * n and res.df["r2"].sum() < 0.25 * n


def test_campaign_name_parser():
    p = app.parse_campaign_name("VEG_NBS_Tier2_ChandlerAZ_Beta-Broad")
    assert (p.program, p.location_key, p.variant, p.shared) == ("NBS", "chandleraz", "Beta-Broad", False)
    p = app.parse_campaign_name("VEG_NBS_Tier3_PhiladelphiaPA/NorthernLibertiesPA_Shared_Alpha")
    assert p.shared and p.location_key == "philadelphiapa/northernlibertiespa"
    p = app.parse_campaign_name("VEG_NBS_Tier2_WashingtonDC_Georgetown/HStreet_Shared_Alpha")
    assert p.location_key == "washingtondcgeorgetown/washingtondchstreet"
    p = app.parse_campaign_name("VEG_YT_Brand_Expansion_Miami_WestPalmBeachFL_VRC")
    assert (p.program, p.location_key, p.variant) == ("YT", "miamiwestpalmbeachfl", "VRC")
    p = app.parse_campaign_name("VEG_NBS_2026_ArrowheadAZ_New_Beta")
    assert p.is_new_launch and p.location_key == "arrowheadaz" and p.variant == "Beta"
    assert app.parse_campaign_name("Search - Veterinary Jobs").location_key == ""
    m = app.derive_location_map(pd.DataFrame({"campaign_id": ["1", "2"], "campaign_name": [
        "VEG_NBS_Tier3_DenverCO/DTC_Shared_Alpha", "VEG_NBS_Tier2_DenverCO_Alpha"]}))
    assert sorted(m[m.campaign_id == "1"]["allocation_weight"]) == [0.5, 0.5]


def test_pipeline_on_demo_data_finds_the_injected_events():
    weekly, status = app.demo_weekly()
    cmap = app.derive_location_map(weekly[["campaign_id", "campaign_name"]].drop_duplicates())
    mapped = app.attach_mapping(weekly, cmap)
    settings = app.Settings(exclusions=[], phase_starts=[])
    weeks = app.complete_weeks(mapped, status["max_date"])
    win = app.build_windows(weeks, settings, app.provisional_weeks(weeks, status["max_date"], 7))
    agg, entities = app.aggregate(mapped, "location", weeks, win.judge_start, 52)
    frames = app.entity_frames(agg, weeks)
    results, table = app.run_level(entities, frames, "location", win, settings, app.METRICS)
    demo = table[table["entity"].str.startswith("Demoville00")].set_index("metric_key")
    assert demo.loc["budget_lost_is", "state"] == "shift" and demo.loc["budget_lost_is", "direction"] == "up"
    assert demo.loc["conversions", "state"] in ("shift", "one_off")
    assert app.METRIC_BY_KEY["budget_lost_is"].role == "output" and app.METRIC_BY_KEY["pacing"].role == "input"
    prio = app.priorities(table, frames, weeks[-1])
    top = prio[prio["entity"].str.startswith("Demoville00")].iloc[0]
    assert top["pattern"] in ("budget_capped", "budget_cut_binding") and top["conversions_vs_expected"] < 0 and top["scope"] == "local"
    spring = frames[entities.loc[entities["entity_name"].str.startswith("Springfield01"), "entity_id"].iloc[0]]
    assert spring["no_spend_campaigns"].max() >= 1          # the injected pause is visible as context
    this_wk, prev_wk = app.context_text(app.input_context(results, demo["entity_id"].iloc[0], frames[demo["entity_id"].iloc[0]], weeks, app.METRICS), weeks)
    assert "Spend ($) ▼" in this_wk[-1]          # levers appear in the context; outputs do not
    m = app.METRIC_BY_KEY["conversions"]
    chart = app.xmr_figure(results[(demo["entity_id"].iloc[0], "conversions")], m, "t", hover_context=(this_wk, prev_wk), subtitle="s")
    spec = chart.to_dict()                                   # renders without plotly; tooltip carries the context column
    assert "input context" in str(spec)
    grid = app.state_grid(table, app.INPUT_METRICS + app.OUTPUT_METRICS)
    assert app.state_heatmap(grid, {}, "t").to_dict()
