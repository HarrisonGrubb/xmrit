"""Unit tests for the single-file app. Importing the module does not start the UI (guarded by the Streamlit runtime check)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paid_search_xmr as app  # noqa: E402

APP_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paid_search_xmr.py")


def _weeks(n):
    return pd.date_range("2025-01-06", periods=n, freq="7D")


def _demo_pipeline():
    weekly, status = app.demo_weekly()
    cmap = app.derive_location_map(weekly[["campaign_id", "campaign_name"]].drop_duplicates())
    mapped = app.attach_mapping(weekly, cmap)
    settings = app.Settings(exclusions=[], phase_starts=[])
    weeks = app.complete_weeks(mapped, status["max_date"])
    win = app.build_windows(weeks, settings, app.provisional_weeks(weeks, status["max_date"], 7))
    return weekly, mapped, settings, weeks, win


# ---------------------------------------------------------------- XmR core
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


# ---------------------------------------------------------------- registry and pipeline
def test_registry_is_the_funnel_only_and_budget_is_still_summed():
    assert app.FUNNEL_KEYS == [m.key for m in app.METRICS] and len(app.METRICS) == 13
    assert set(m.stage for m in app.METRICS) == {"impressions", "clicks", "conversions", "cost"}
    assert app.FUNNEL_KEYS[:5] == ["eligible_impressions", "impression_share", "impressions", "budget_lost_is", "rank_lost_is"]
    assert app.FUNNEL_KEYS[-4:] == ["spend", "cpm", "cpc", "cost_per_conv"]
    for gone in ("budget", "pacing", "alpha_share", "broad_share", "exact_share", "top_is_rate"):
        assert gone not in app.METRIC_BY_KEY
    assert not hasattr(app.METRICS[0], "role")
    assert "budget" in app.ADDITIVE_COLUMNS and "top_impressions" not in app.RAW_COLUMNS   # budget feeds the change log only
    assert not hasattr(app, "PLAYBOOK") and not hasattr(app, "priorities") and not hasattr(app, "state_heatmap")
    assert not hasattr(app, "xmr_trend") and not hasattr(app.Settings(), "trend_mode")
    assert set(app.Settings().__dict__) == {"rules", "judge_weeks", "baseline_weeks", "baseline_end", "conversion_lag_days",
                                            "maturity_weeks", "exclusions", "phase_starts", "min_baseline_points"}


def test_pipeline_on_demo_data_finds_the_injected_events():
    weekly, mapped, settings, weeks, win = _demo_pipeline()
    agg, entities = app.aggregate(mapped, "location", weeks, win.judge_start, 52)
    frames = app.entity_frames(agg, weeks)
    results, table = app.run_level(entities, frames, win, settings, app.METRICS)
    assert set(table["metric_key"]) == set(app.FUNNEL_KEYS) and "stage" in table.columns and "role" not in table.columns
    demo = table[table["entity"].str.startswith("Demoville00")].set_index("metric_key")
    assert demo.loc["budget_lost_is", "state"] == "shift" and demo.loc["budget_lost_is", "direction"] == "up"
    assert demo.loc["conversions", "state"] in ("shift", "one_off")
    assert demo.loc["spend", "state"] in ("shift", "one_off") and demo.loc["spend", "direction"] == "down"
    spring = frames[entities.loc[entities["entity_name"].str.startswith("Springfield01"), "entity_id"].iloc[0]]
    assert spring["no_spend_campaigns"].max() >= 1          # the injected pause is counted
    try:
        app.aggregate(mapped, "program", weeks, win.judge_start, 52)
        assert False, "program level should be gone"
    except ValueError:
        pass
    m = app.METRIC_BY_KEY["conversions"]
    chart = app.xmr_figure(results[(demo["entity_id"].iloc[0], "conversions")], m, "t", hover_context=(["a"] * len(weeks), [""] * len(weeks)), subtitle="s")
    spec = str(chart.to_dict())
    assert "'changes'" in spec and "input context" not in spec and "trend" not in spec


# ---------------------------------------------------------------- decomposition (step 1)
def _sums(**kw):
    s = pd.Series({c: 0.0 for c in app.ADDITIVE_COLUMNS})
    s.update(pd.Series(kw, dtype=float))
    return s


def test_stage_decomposition_sums_to_the_gap_exactly():
    base = _sums(eligible_impressions=100000, impressions=50000, clicks=4000, conversions=1000, cost=36000,
                 budget_lost_impressions=30000, rank_lost_impressions=20000)
    rev = _sums(eligible_impressions=120000, impressions=54000, clicks=4860, conversions=972, cost=48600,
                budget_lost_impressions=46000, rank_lost_impressions=20000)
    d = app.stage_decomposition(base, rev, "conversions", 1.0)
    assert d.kind == "log" and abs(d.gap - (972 - 1000)) < 1e-9
    assert abs(sum(p.contribution for p in d.parts) - d.gap) < 1e-9
    parts = {p.key: p.contribution for p in d.parts}
    # demand up, share 50% -> 45%, CTR 8% -> 9%, conversion rate 25% -> 20%
    assert parts["eligible_impressions"] > 0 and parts["impression_share"] < 0 and parts["ctr"] > 0 and parts["conv_rate"] < 0
    d2 = app.stage_decomposition(base, rev, "cost_per_conv", 1.0)
    assert abs(d2.gap - (50 - 36)) < 1e-9 and abs(sum(p.contribution for p in d2.parts) - d2.gap) < 1e-9
    assert {p.key: p.contribution > 0 for p in d2.parts} == {"cpm": True, "ctr": False, "conv_rate": True}
    d3 = app.stage_decomposition(base, rev, "impression_share", 1.0)
    assert d3.kind == "additive" and abs(sum(p.contribution for p in d3.parts) + d3.residual - d3.gap) < 1e-12
    assert abs(d3.residual) < 1e-12 and abs(d3.gap - (-0.05)) < 1e-12
    # a baseline twice as long with the same weekly level gives the same answer once scaled to the review window
    d4 = app.stage_decomposition(base * 2, rev, "conversions", 0.5)
    assert abs(d4.gap - d.gap) < 1e-9 and all(abs(a.contribution - b.contribution) < 1e-9 for a, b in zip(d.parts, d4.parts))
    rev0 = rev.copy(); rev0["conversions"] = 0.0
    assert app.stage_decomposition(base, rev0, "conversions", 1.0) is None       # no finite log: gap without a split
    assert app.stage_decomposition(base, rev, "ctr", 1.0) is None                # a base factor has no tree
    assert abs(app.metric_from_sums(rev, app.METRIC_BY_KEY["cpm"]) - 900.0) < 1e-9


def test_entity_contributions_add_up_for_volumes_and_rates():
    weeks = _weeks(40)
    win = app.build_windows(weeks, app.Settings(exclusions=[], phase_starts=[], judge_weeks=8, baseline_weeks=26), np.zeros(40, dtype=bool))
    rng = np.random.default_rng(5)
    frames = {}
    for i, ent in enumerate(["a", "b", "c"]):
        g = pd.DataFrame(0.0, index=weeks, columns=app.ADDITIVE_COLUMNS)
        g["impressions"] = 1000 * (i + 1) + rng.normal(0, 20, 40)
        g["clicks"] = g["impressions"] * (0.05 + 0.02 * i)
        g["conversions"] = g["clicks"] * 0.2
        g["cost"] = g["clicks"] * 5
        g["eligible_impressions"] = g["impressions"] * 2
        if ent == "c":
            g.loc[weeks[:32], :] = np.nan                   # c opens at the start of the review window
        frames[ent] = g
    names = {"a": "A", "b": "B", "c": "C"}
    ent = sum(frames[k].fillna(0.0) for k in frames)
    base_mask, rev_mask, scale = app.window_masks(win)
    m = app.METRIC_BY_KEY["conversions"]
    t, total = app.entity_contributions(frames, names, m, win)
    ent_gap = ent.loc[rev_mask, "conversions"].sum() - ent.loc[base_mask, "conversions"].sum() * scale
    assert abs(t["contribution"].sum() - ent_gap) < 1e-6 and abs(total["gap"] - ent_gap) < 1e-6
    assert t.loc[t["entity_id"] == "c", "contribution"].iloc[0] > 0          # a new entity contributes what it delivered
    m = app.METRIC_BY_KEY["ctr"]
    t, total = app.entity_contributions(frames, names, m, win)
    R0 = ent.loc[base_mask, "clicks"].sum() / ent.loc[base_mask, "impressions"].sum()
    R1 = ent.loc[rev_mask, "clicks"].sum() / ent.loc[rev_mask, "impressions"].sum()
    assert abs((t["within"] + t["mix"]).sum() - (R1 - R0)) < 1e-12 and abs(total["gap"] - (R1 - R0)) < 1e-12
    c = t[t["entity_id"] == "c"].iloc[0]
    assert abs(c["within"]) < 1e-12 and c["mix"] > 0      # no baseline denominator: within is zero; c's 9% CTR gained weight
    m = app.METRIC_BY_KEY["cpm"]
    t, total = app.entity_contributions(frames, names, m, win)
    assert abs(total["review"] - ent.loc[rev_mask, "cost"].sum() / ent.loc[rev_mask, "impressions"].sum() * 1000) < 1e-9
    assert app.signed(app.METRIC_BY_KEY["cost_per_conv"], 14.0) == "+$14.00"
    assert app.signed(app.METRIC_BY_KEY["ctr"], -0.003) == "-0.30 pts"
    assert app.signed(app.METRIC_BY_KEY["conversions"], -28.4) == "-28"


def test_tactic_level_sums_to_the_enterprise_and_keeps_shared_campaigns_whole():
    weekly, mapped, settings, weeks, win = _demo_pipeline()
    agg_t, ent_t = app.aggregate(mapped, "tactic", weeks, win.judge_start, 52)
    agg_e, _ = app.aggregate(mapped, "enterprise", weeks, win.judge_start, 52)
    assert set(agg_t["entity_id"]) == {"alpha", "broad"} and set(ent_t["entity_name"]) == {"Alpha", "Beta-Broad"}
    for c in ("cost", "conversions", "eligible_impressions", "budget"):
        assert abs(agg_t[c].sum() - agg_e[agg_e["entity_id"] == "all"][c].sum()) < 1e-6
    one = weekly.iloc[[0]].copy()
    one["campaign_id"], one["campaign_name"], one["cost"] = "s1", "VEG_NBS_Tier3_DenverCO/DTC_Shared_Alpha", 100.0
    mp = app.attach_mapping(one, app.derive_location_map(one[["campaign_id", "campaign_name"]]))
    assert len(mp) == 2 and abs(mp["cost"].sum() - 100.0) < 1e-9                       # two halves on the location path
    agg_s, _ = app.aggregate(mp, "tactic", pd.DatetimeIndex(one["week_start"]), one["week_start"].iloc[0], 52)
    assert len(agg_s) == 1 and abs(agg_s["cost"].iloc[0] - 100.0) < 1e-9                # whole on the tactic path
    assert app.series_from_frame(pd.DataFrame({"cost": [10.0], "impressions": [2000.0]}), "cost", "impressions", 500, 1000.0).iloc[0] == 5.0


def test_demo_decomposition_points_at_the_capped_location_and_its_lost_share():
    weekly, mapped, settings, weeks, win = _demo_pipeline()
    agg, entities = app.aggregate(mapped, "location", weeks, win.judge_start, 52)
    frames = app.entity_frames(agg, weeks)
    names = dict(zip(entities["entity_id"], entities["entity_name"]))
    results, table = app.run_level(entities, frames, win, settings, app.METRICS)
    m = app.METRIC_BY_KEY["conversions"]
    t, total = app.entity_contributions(frames, names, m, win)
    demo_id = entities.loc[entities["entity_name"].str.startswith("Demoville00"), "entity_id"].iloc[0]
    neg = t[t["contribution"] < 0]
    assert neg.iloc[0]["entity_id"] == demo_id                                           # the capped location leads the losses
    base_mask, rev_mask, scale = app.window_masks(win)
    g = frames[demo_id]
    d = app.stage_decomposition(app.window_sums(g, base_mask), app.window_sums(g, rev_mask), "conversions", scale)
    parts = {p.key: p.contribution for p in d.parts}
    assert min(parts, key=parts.get) == "impression_share" and abs(parts["eligible_impressions"]) < abs(parts["impression_share"]) / 3
    d_is = app.stage_decomposition(app.window_sums(g, base_mask), app.window_sums(g, rev_mask), "impression_share", scale)
    is_parts = {p.key: p.contribution for p in d_is.parts}
    assert is_parts["budget_lost_is"] < 0 and abs(is_parts["rank_lost_is"]) < abs(is_parts["budget_lost_is"]) / 3
    assert "entities signal" in app.breadth(table, "conversions")
    chart = app.contribution_chart(d, m, "t")
    assert "contribution" in str(chart.to_dict())
    # the Explain table's state merge keeps every entity and labels ramping ones
    t2 = app._with_states(t, table, "conversions")
    assert len(t2) == len(t) and set(t2["state_text"]).issubset(set(app.STATE_LABEL.values()) | {"Ramping"} | {s + a for s in app.STATE_LABEL.values() for a in (" ▲", " ▼")})


# ---------------------------------------------------------------- change events and the moving-range rule (step 2)
def test_events_from_daily_changes_and_the_weekly_fallback():
    ch = pd.DataFrame(dict(change_date=["2026-03-03", "2026-03-10", "2026-03-10"], campaign_id=["1", "1", "2"],
                           budget=[200.0, 200.0, 50.0], prev_budget=[150.0, 200.0, 50.0],
                           status=["ENABLED", "PAUSED", "ENABLED"], prev_status=["ENABLED", "ENABLED", "ENABLED"],
                           strategy=["MAXIMIZE_CONVERSIONS", "MAXIMIZE_CONVERSIONS", "TARGET_CPA"],
                           prev_strategy=["MAXIMIZE_CONVERSIONS", "MAXIMIZE_CONVERSIONS", "MAXIMIZE_CONVERSIONS"]))
    ev = app.events_from_changes(ch)
    assert list(ev["kind"]) == ["budget", "status", "strategy"]
    assert ev.iloc[0]["week_start"] == pd.Timestamp("2026-03-02") and ev.iloc[0]["text"] == "daily budget $150 → $200"
    assert ev.iloc[1]["text"] == "paused" and ev.iloc[2]["text"] == "bid strategy MAXIMIZE_CONVERSIONS → TARGET_CPA"
    assert "LAG(budget)" in app.changes_sql() and app.events_from_changes(pd.DataFrame()).empty
    weekly, mapped, settings, weeks, win = _demo_pipeline()
    ev = app.events_from_weekly(weekly)
    cap = ev[ev["campaign_id"].str.startswith("demo000") & (ev["kind"] == "budget")]
    assert len(cap) == 2 and set(cap["week_start"]) == {weeks[92]} and (cap["new"] < cap["old"]).all()      # Demoville00 cut
    up = ev[ev["campaign_id"].str.startswith("demo002") & (ev["kind"] == "budget")]
    assert len(up) == 2 and set(up["week_start"]) == {weeks[98]} and (up["new"] > up["old"]).all()           # Riverton02 raise
    pause = ev[(ev["campaign_id"] == "demo001A") & (ev["kind"] == "status")]
    assert list(pause["text"]) == ["paused", "enabled again"] and list(pause["week_start"]) == [weeks[96], weeks[100]]
    now = ev[ev["campaign_id"].str.startswith("demo004") & (ev["kind"] == "budget")]
    assert len(now) == 2 and set(now["week_start"]) == {weeks[104]}                                             # Oakridge04 raise, latest week
    assert len(ev[ev["kind"] == "budget"]) == 6                                                                # budgets are otherwise flat
    allev = app.derive_events(mapped, ev)
    opened_later = weekly.groupby("campaign_id")["week_start"].min()
    opened_later = set(opened_later[opened_later > weekly["week_start"].min()].index)
    assert set(allev.loc[allev["kind"] == "launch", "campaign_id"]) == opened_later                           # only launches we saw
    assert allev[(allev["campaign_id"] == "demo001A") & (allev["week_start"] == weeks[96]) & (allev["kind"] == "no_spend")].empty
    assert allev["always"].eq(allev["kind"] != "budget").all() and allev["campaign_name"].notna().all()


def test_budget_change_rule_flat_history_flags_any_edit_wobbly_history_filters_small_ones():
    weeks = _weeks(40)
    win = app.build_windows(weeks, app.Settings(exclusions=[], phase_starts=[], judge_weeks=8, baseline_weeks=26), np.zeros(40, dtype=bool))
    flat = pd.Series(1000.0, index=weeks)
    flat.iloc[35:] = 1010.0                                              # a 1% edit on a flat history
    delta, meaningful, url = app.budget_change_rule(flat, win)
    assert url == 0.0 and bool(meaningful.iloc[35]) and int(meaningful.sum()) == 1
    rng = np.random.default_rng(2)
    wob = pd.Series(1000 + rng.normal(0, 30, 40), index=weeks)
    wob.iloc[35:] += 10                                                  # the same edit on a wobbly history
    delta, meaningful, url = app.budget_change_rule(wob, win)
    assert url > 50 and not bool(meaningful.iloc[35])
    wob.iloc[37:] += 400
    delta, meaningful, url = app.budget_change_rule(wob, win)
    assert bool(meaningful.iloc[37])


def test_entity_events_rollup_markers_and_children_on_demo():
    weekly, mapped, settings, weeks, win = _demo_pipeline()
    events = app.derive_events(mapped, app.events_from_weekly(weekly))
    agg, entities = app.aggregate(mapped, "location", weeks, win.judge_start, 52)
    frames = app.entity_frames(agg, weeks)
    ids = {k: entities.loc[entities["entity_name"].str.startswith(k), "entity_id"].iloc[0] for k in ("Demoville00", "Springfield01", "Riverton02")}
    cids = lambda loc: mapped.loc[mapped["location_id"] == loc, "campaign_id"].unique()
    ee = app.entity_events(events, cids(ids["Demoville00"]), frames[ids["Demoville00"]], win)
    assert bool(ee.weekly.loc[weeks[92], "meaningful"]) and ee.weekly.loc[weeks[92], "delta"] < 0
    assert ee.weekly.loc[weeks[92], "text"].startswith("Budget capacity -$") and "Demoville00TX Alpha" in ee.weekly.loc[weeks[92], "text"]
    assert int(ee.weekly["meaningful"].sum()) == 1
    assert 0 < ee.url < abs(ee.weekly.loc[weeks[92], "delta"])      # the cut sits inside the baseline, so the threshold is not zero
    ee_s = app.entity_events(events, cids(ids["Springfield01"]), frames[ids["Springfield01"]], win)
    assert "Paused: Springfield01CA Alpha" in ee_s.weekly.loc[weeks[96], "text"]
    assert "Enabled again: Springfield01CA Alpha" in ee_s.weekly.loc[weeks[100], "text"]
    ee_r = app.entity_events(events, cids(ids["Riverton02"]), frames[ids["Riverton02"]], win)
    assert bool(ee_r.weekly.loc[weeks[98], "meaningful"]) and ee_r.weekly.loc[weeks[98], "delta"] > 0 and "+30%" in ee_r.weekly.loc[weeks[98], "text"]
    marks = app.event_marks(ee)
    assert weeks[92] in set(marks["week"])
    this, prev = app.event_context(ee, weeks)
    assert this[92].startswith("Budget capacity") and prev[93] == this[92] and this[50] == "no changes"
    assert app.nearby_events(ee, weeks[93]) == [f"{weeks[92].date()}: {ee.weekly.loc[weeks[92], 'text']}"]
    assert app.nearby_events(ee, weeks[50]) == [] and app.nearby_events(ee, None) == []
    results, table = app.run_level(entities, frames, win, settings, app.METRICS)
    chart = app.xmr_figure(results[(ids["Demoville00"], "conversions")], app.METRIC_BY_KEY["conversions"], "t",
                           hover_context=(this, prev), marks=marks)
    spec = str(chart.to_dict())
    assert "triangle-up" in spec and "'changes'" in spec
    ch, names = app.children_frames(mapped[mapped["location_id"] == ids["Demoville00"]], weeks)
    assert len(ch) == 2
    total = sum(f.fillna(0.0) for f in ch.values())
    assert np.allclose(total["cost"].values, frames[ids["Demoville00"]]["cost"].fillna(0.0).values)
    log = app._changes_table(ee, win.baseline_start)
    assert list(log.columns) == ["week", "campaign", "change", "counts"] and (log["counts"] == "✓").any()


# ---------------------------------------------------------------- the app, headless
def test_app_runs_headless_with_four_tabs_and_a_trimmed_sidebar():
    from streamlit.testing.v1 import AppTest
    os.environ["XMR_DEMO"] = "1"
    at = AppTest.from_file(APP_FILE, default_timeout=600)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.label for t in at.tabs] == ["Overview", "Explain", "Drill-down", "Method & data"]
    assert len(at.multiselect) == 0                                             # no programs, location or campaign filters
    assert [r.label for r in at.radio] == ["Split by", "Path"]                  # no Level radio
    assert [s.label for s in at.sidebar.slider] == ["Review window (complete weeks)", "Baseline length (weeks before the window)"]
    assert sorted(t.label for t in at.sidebar.toggle) == ["Pin the baseline end date", "Sensitive rules (add Rules 3 and 4)"]
    assert [n.label for n in at.sidebar.number_input] == ["Conversion maturity lag (days)", "Same-store maturity (weeks since first campaign)"]
    text = " ".join(str(m.value) for m in at.markdown)
    assert "The funnel this window" in text and "Why it moved" in text and "Who moved it" in text and "What changed this week" in text
    assert "Priorities" not in text and "State grid" not in text and "playbook" not in text.lower()
    assert "locations and" in " ".join(str(c.value) for c in at.caption)


def test_drilldown_runs_headless_on_both_paths():
    from streamlit.testing.v1 import AppTest
    os.environ["XMR_DEMO"] = "1"
    at = AppTest.from_file(APP_FILE, default_timeout=600)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(str(m.value) for m in at.markdown)
    assert "What changed this week" in text and "What changed" in text and "Charts" in text
    [r for r in at.radio if r.label == "Path"][0].set_value("Tactics")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    camp = [s for s in at.selectbox if s.label == "Campaign"][0]
    camp.select_index(1)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Changes nearby" in str(c.value) or "What changed" in str(c.value) for c in list(at.markdown) + list(at.caption))
    [s for s in at.sidebar.toggle if s.label == "Sensitive rules (add Rules 3 and 4)"][0].set_value(True)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "rules: 1+2+3+4" in " ".join(str(c.value) for c in at.caption)
