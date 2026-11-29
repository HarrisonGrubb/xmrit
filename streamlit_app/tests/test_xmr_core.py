import numpy as np
import pandas as pd

from xmr_app.xmr_core import detect_signals, narrate, xmr, xmr_trend
from xmr_app.mapping import parse_campaign_name, derive_location_map


def _weeks(n):
    return pd.date_range("2025-01-06", periods=n, freq="7D")


def test_limits_match_wheeler_constants():
    x = pd.Series([10, 12, 11, 13, 12, 11, 10, 12, 13, 11, 12, 11, 10, 12, 13, 12], index=_weeks(16), dtype=float)
    res = xmr(x, baseline=np.ones(16, dtype=bool))
    assert abs(res.cl - x.mean()) < 1e-9
    assert abs(res.mr_bar - x.diff().abs().mean()) < 1e-9
    assert abs(res.unpl - (res.cl + 2.66 * res.mr_bar)) < 1e-9
    assert abs(res.df["mr_url"].iloc[-1] - 3.268 * res.mr_bar) < 1e-9


def test_rule1_and_rule2_fire_and_excluded_points_do_not():
    rng = np.random.default_rng(0)
    x = pd.Series(100 + rng.normal(0, 3, 40), index=_weeks(40))
    x.iloc[20] = 150                      # one-off
    x.iloc[30:] += 12                     # sustained shift
    base = np.zeros(40, dtype=bool); base[:18] = True
    excl = np.zeros(40, dtype=bool); excl[20] = True
    res = xmr(x, base, excluded=excl, rules=("r1", "r2"))
    assert not res.df["r1"].iloc[20]      # excluded point is never flagged
    assert res.df["r2"].iloc[-1]          # run rule catches the shift
    nar = narrate(res, "test", judge_mask=np.arange(40) >= 32)
    assert nar.state == "shift" and nar.direction == "up"


def test_rules_handle_nan():
    dev = np.array([1, np.nan, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    flags = detect_signals(dev, sigma=1.0, rules=("r1", "r2"))
    assert not flags["r2"][0]             # NaN breaks the run
    assert flags["r2"][-1]


def test_trend_chart_removes_steady_growth():
    n = 60
    rng = np.random.default_rng(1)
    x = pd.Series(1000 * np.exp(0.01 * np.arange(n) + rng.normal(0, 0.02, n)), index=_weeks(n))
    base = np.zeros(n, dtype=bool); base[:30] = True
    res = xmr_trend(x, base)
    assert res.mode == "trend"
    assert abs(res.slope_per_period - 0.01) < 0.003
    flat = xmr(x, base)
    # the flat chart reports the growth as a permanent run; the trending chart mostly does not
    assert flat.df["r2"].sum() > 0.5 * n
    assert res.df["r2"].sum() < 0.25 * n


def test_campaign_name_parser():
    p = parse_campaign_name("VEG_NBS_Tier2_ChandlerAZ_Beta-Broad")
    assert (p.program, p.location_key, p.variant, p.shared) == ("NBS", "chandleraz", "Beta-Broad", False)
    p = parse_campaign_name("VEG_NBS_Tier3_PhiladelphiaPA/NorthernLibertiesPA_Shared_Alpha")
    assert p.shared and p.location_key == "philadelphiapa/northernlibertiespa"
    p = parse_campaign_name("VEG_PM_Tier3_HoustonTX")
    assert (p.program, p.location_key) == ("PM", "houstontx")
    p = parse_campaign_name("VEG_YT_Brand_Expansion_Miami_WestPalmBeachFL_VRC")
    assert (p.program, p.location_key, p.variant) == ("YT", "miamiwestpalmbeachfl", "VRC")
    p = parse_campaign_name("VEG_NBS_Tier2_WashingtonDC_Georgetown/HStreet_Shared_Alpha")
    assert p.location_key == "washingtondcgeorgetown/washingtondchstreet"
    p = parse_campaign_name("VEG_NBS_2026_ArrowheadAZ_New_Beta")
    assert p.is_new_launch and p.location_key == "arrowheadaz" and p.variant == "Beta"
    assert parse_campaign_name("Search - Veterinary Jobs").location_key == ""
    m = derive_location_map(pd.DataFrame({"campaign_id": ["1", "2"], "campaign_name": [
        "VEG_NBS_Tier3_DenverCO/DTC_Shared_Alpha", "VEG_NBS_Tier2_DenverCO_Alpha"]}))
    assert sorted(m[m.campaign_id == "1"]["allocation_weight"]) == [0.5, 0.5]
