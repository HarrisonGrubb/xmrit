"""Run XmR charts for every (entity, metric) at a scope level and summarise them for the review."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import Settings
from .registry import METRICS, Metric
from .xmr_core import Narration, XmRResult, narrate, xmr, xmr_trend

STATE_ORDER = {"shift": 0, "one_off": 1, "ended": 2, "watch": 3, "ramping": 4, "noise": 5, "insufficient": 6}
STATE_LABEL = {"shift": "Shift", "one_off": "One-off", "ended": "Ended run", "watch": "Watch", "ramping": "Ramping",
               "noise": "Noise", "insufficient": "n/a"}
TREND_SCOPES = {"enterprise", "campaign_type", "program"}


@dataclass
class Windows:
    weeks: pd.DatetimeIndex
    judge: np.ndarray          # review window mask
    baseline: np.ndarray       # limit-setting mask (before exclusions)
    excluded: np.ndarray       # known-cause mask
    provisional: np.ndarray    # still-maturing mask
    judge_start: pd.Timestamp
    baseline_start: pd.Timestamp
    baseline_end: pd.Timestamp
    phase_note: str = ""


def build_windows(weeks: pd.DatetimeIndex, settings: Settings, provisional: np.ndarray) -> Windows:
    """Review window = last K complete weeks; baseline = the B weeks before it (or ending at the pinned
    date), never reaching back across a phase start, never including excluded weeks."""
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
    return Windows(weeks, judge, baseline, excluded, provisional, judge_start,
                   weeks[b_start_idx], weeks[b_end_idx], note)


def _fmt(metric: Metric):
    return metric.format


def run_chart(values: pd.Series, metric: Metric, level: str, win: Windows, settings: Settings,
              entity_name: str) -> Tuple[XmRResult, Narration]:
    use_trend = (metric.kind == "volume" and metric.trend == "auto" and
                 (settings.trend_mode == "on" or (settings.trend_mode == "auto" and level in TREND_SCOPES)))
    fn = xmr_trend if use_trend else xmr
    prov = win.provisional if metric.matures else np.zeros(len(win.provisional), dtype=bool)
    res = fn(values, win.baseline, win.excluded, prov, settings.rules, 8, metric.label)
    res.notes.append(f"limits from {win.baseline_start.date()} to {win.baseline_end.date()} "
                     f"({res.n_baseline} points{', trend-adjusted' if res.mode == 'trend' else ''})")
    nar = narrate(res, f"{metric.label} · {entity_name}", "week", win.judge, fmt=_fmt(metric))
    return res, nar


def _low_volume(res: XmRResult, metric: Metric) -> bool:
    if metric.kind == "rate":
        return False
    return bool(np.isfinite(res.cl) and res.cl < 5)


def run_level(agg: pd.DataFrame, entities: pd.DataFrame, level: str, win: Windows, settings: Settings,
              metrics: List[Metric], series_fn) -> Tuple[Dict[Tuple[str, str], XmRResult], pd.DataFrame]:
    """Compute every (entity, metric) chart. ``series_fn(entity_id, metric)`` returns (values, denominator)."""
    results: Dict[Tuple[str, str], XmRResult] = {}
    rows: List[dict] = []
    ramp_col = entities["ramping"] if "ramping" in entities else pd.Series(False, index=entities.index)
    age_col = entities["age_weeks"] if "age_weeks" in entities else pd.Series(0, index=entities.index)
    for (ent_id, ent_name), ramping, age in zip(entities[["entity_id", "entity_name"]].itertuples(index=False), ramp_col, age_col):
        for m in metrics:
            vals, den = series_fn(ent_id, m)
            if vals.notna().sum() < settings.min_baseline_points:
                continue
            res, nar = run_chart(vals, m, level, win, settings, ent_name)
            if ramping and nar.state in ("shift", "one_off", "ended", "watch"):
                nar = Narration("ramping", f"{ent_name} is {int(age)} weeks old: still ramping, so standard limits do not apply "
                                           f"(a cohort chart is the right tool). Not counted as a signal.",
                                nar.start, nar.periods, nar.magnitude, nar.magnitude_pct, nar.direction, nar.provisional, nar.rules)
            results[(ent_id, m.key)] = res
            d = res.df
            judged = d[win.judge]
            latest = judged["x"].dropna()
            latest_val = float(latest.iloc[-1]) if len(latest) else np.nan
            latest_cl = float(judged["cl"].iloc[-1]) if len(judged) else np.nan
            dev_pct = (latest_val - latest_cl) / latest_cl if latest_cl else np.nan
            rows.append(dict(
                entity_id=ent_id, entity=ent_name, metric_key=m.key, metric=m.label, role=m.role,
                state=nar.state, state_label=STATE_LABEL[nar.state], direction=nar.direction,
                magnitude_pct=nar.magnitude_pct, since=nar.start.date() if nar.start is not None else None,
                periods=nar.periods, rules=nar.rules, latest=latest_val, central_line=latest_cl,
                latest_vs_cl_pct=dev_pct, lnpl=float(judged["lnpl"].iloc[-1]), unpl=float(judged["unpl"].iloc[-1]),
                signal_weeks=int(judged["signal"].sum()), provisional=nar.provisional,
                low_volume=_low_volume(res, m), good=m.good, narration=nar.sentence, mode=res.mode,
                ramping=bool(ramping), age_weeks=int(age),
                latest_fmt=m.format(latest_val), cl_fmt=m.format(latest_cl),
            ))
    table = pd.DataFrame(rows)
    if len(table):
        table["_order"] = table["state"].map(STATE_ORDER)
        table["_mag"] = table["magnitude_pct"].abs().fillna(0)
        table = table.sort_values(["_order", "_mag"], ascending=[True, False]).drop(columns=["_order", "_mag"])
    return results, table


ARROW = {"up": "▲", "down": "▼", "": "•"}


def input_context(table: pd.DataFrame, results: Dict[Tuple[str, str], XmRResult], entity_id: str,
                  weeks: pd.DatetimeIndex, metrics: List[Metric]) -> Dict[pd.Timestamp, List[str]]:
    """Per week, the input metrics that fired a rule for this entity, as short strings for hover text."""
    ctx: Dict[pd.Timestamp, List[str]] = {w: [] for w in weeks}
    for m in metrics:
        if m.role != "input":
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
    return ctx


def context_text(ctx: Dict[pd.Timestamp, List[str]], weeks: pd.DatetimeIndex, with_prev: bool = True) -> List[str]:
    """Hover text per week: this week's input signals, plus last week's (lagged effects)."""
    out = []
    for i, w in enumerate(weeks):
        this = ctx.get(w, [])
        lines = [f"• {s}" for s in this]
        if with_prev and i > 0:
            seen = {s.split(" ▲")[0].split(" ▼")[0] for s in this}
            lines += [f"• {s} (prev wk)" for s in ctx.get(weeks[i - 1], []) if s.split(" ▲")[0].split(" ▼")[0] not in seen]
        out.append("<br>".join(lines) if lines else "no input signals")
    return out


def state_grid(table: pd.DataFrame, metrics: List[Metric]) -> pd.DataFrame:
    """Entity x metric table of state labels (for the overview grid)."""
    if table.empty:
        return pd.DataFrame()
    g = table.pivot_table(index="entity", columns="metric", values="state", aggfunc="first")
    cols = [m.label for m in metrics if m.label in g.columns]
    return g[cols]
