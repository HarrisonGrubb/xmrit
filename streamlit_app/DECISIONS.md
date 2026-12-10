# Decisions and trade-offs

Status as of 2026-11-30, after the first review. ✅ = decided by the owner; ⚠️ = still needs confirming.

**2026-12-09: the third-pass redesign in `REDESIGN.md` supersedes the Priorities playbook and the input charts.** Steps 1 and
2 of three are in (decomposition engine, tactic level, Overview and Explain tabs; the change log with the moving-range rule,
chart markers, and the Drill-down with Locations and Tactics paths down to campaign). The decisions below stay in force for the
older tabs until step 3 removes them, and this file is rewritten then. One rule added in step 2: a launch event counts only
when the campaign's first week with spend is after the first week of data, so campaigns already running at the start of the
history are not reported as launched then.

## Decided
- ✅ **Single file, no extra packages.** Everything lives in `paid_search_xmr.py` so it can be pasted into a Snowsight
  Streamlit app for the pilot. Charts moved from Plotly to Altair (a Streamlit dependency, so always present in Snowflake)
  after the first paste failed on a missing `plotly` module. The file is organised in eight numbered sections; the math is
  unit-tested through `tests/`.
- ✅ **Flat limits by default.** On the real enterprise series the log-linear trend extrapolated past a growth plateau and
  called 10 of 14 metrics "shifts"; flat limits report growth as a shift up, which is true, and the same-store entity does
  the attribution. Trend adjustment is a sidebar toggle for enterprise and program scopes.
- ✅ **Outputs are Google's core platform conversions only:** `CONVERSIONS__GOOGLE_ADS`, conversion rate (÷ clicks) and
  cost per conversion. CTM relevant calls, 60-second calls and store visits are out of the registry for now.
- ✅ **Baseline = the 26 complete weeks before an 8-week review window, moving forward weekly unless pinned.** A v2
  should read baseline decisions from a governed phase table instead of re-choosing them per session.
- ✅ **Search campaigns only**, filtered in SQL. Performance Max and YouTube are not loaded.
- ✅ **Paused campaigns are context.** A campaign with zero spend after spending in the previous four weeks is listed on the
  Overview tab for the latest week and appears in the hover text of its location/program/enterprise entity ("No spend
  (paused?) in k of n campaigns"). A NULL metric on an exported row is treated as zero, so the pause still registers as a
  Rule 1 change on the entity's spend; the narration describes a recovered pause as "outside the expected range for k
  weeks … since <date> back inside".

- ✅ **Inputs are the levers only** (2026-11-30 review): spend, budget capacity, pacing (spend ÷ budget) and the allocation
  of spend across Alpha / Beta-Broad / Beta-Exact. Everything else, including demand, is an output. The hover context on
  output charts lists levers that moved plus demand as external context.
- ✅ **Filters instead of switching.** Level still chooses the grain, but Locations and Campaigns filters apply to every
  tab, so a hospital's campaigns can be examined without losing the rest of the app. Review window up to 26 weeks, baseline
  up to 78.
- ✅ **A Priorities tab** ranks entities with signals by conversions versus expected over the review window and matches the
  pattern of chart states to a playbook, in causal order: paused, spend cut (binding or not), budget-capped, demand fell,
  demand up but share down, auction harder, conversion rate down, efficiency down, scale-up working / not working,
  efficiency up, allocation changed. Actions are outcome-aware (a spend cut with conversions held reads as an efficiency
  gain; with conversions down it reads as "restore"). The headline is a hypothesis for the drill-down, not a verdict.
- ✅ **Network-wide versus local.** A metric that moved the same way at half or more of the entities is called out once at
  the top of Priorities ("Top-of-page rate ▲, 19 of 20") and each entity is diagnosed on its *local* moves first. On the
  real data for mid-October 2026, nineteen of twenty locations moved together (top-of-page rate, CPC, lost IS to budget,
  allocation toward Alpha); without this split every location repeated the same network story.

## Still to confirm
- ⚠️ **Source precedence.** FEED (full daily refresh from 2026-06-01) wins; HISTORY (backfill from 2024-11-16) is used
  strictly before the feed's first date because its last week is a stale snapshot. Fine as long as the feed window stays
  longer than baseline + review window (34 weeks).
- ⚠️ **Known-cause windows** pre-filled from the profile: 2026-06-08 to 2026-08-09 (conversions, clicks, eligible
  impressions and lost-IS all fall for ~8 weeks while spend continues; this starts a week after the feed/history
  switch-over, so it may be an export artefact rather than an outage) and 2026-08-31 to 2026-09-20 (call-tracking gap).
  Plus one phase start on 2025-03-10 (conversion tracking step). All editable in the sidebar.
- ⚠️ **Location mapping** is parsed from campaign names (all 612 campaigns parse; shared campaigns split 50/50). Known
  gaps for the mapping table: `DenverCO/DTC_Shared` vs the standalone `DTCCO`; `WashingtonDC_Georgetown/HStreet`
  prefixed heuristically.

## Statistical choices (unchanged)
- Weekly grain, Monday weeks, complete weeks only; the latest complete week of conversion metrics is drawn hollow as
  provisional (Google restates conversions for days afterwards; the lag is a sidebar setting).
- Rules 1 and 2 by default; Rules 3 and 4 are a toggle (with 14 metrics × 100 locations the zone rules would produce a
  few dozen false alarms a week).
- Rates are ratios of weekly sums with a per-metric denominator floor; Laney p′ is the next step for low-click locations.
- Ramping entities (younger than the maturity threshold) are labelled rather than charted as signals; cohort ramp charts
  are not built yet.
- Hover context is context, not attribution.

## Not yet built
Governed phase/annotation table; cohort ramp charts for new locations; Laney p′; holiday calendar; a locations
dimension (opening dates currently come from the earliest campaign start date).
