# Decisions and trade-offs

Status as of 2026-12-11, after the third-pass redesign (`REDESIGN.md`) landed in three steps. ✅ = decided by the owner;
⚠️ = still needs confirming. The first two passes' playbook, input charts, state grid and filters are gone; the decisions
that replaced them are below.

## Decided
- ✅ **Single file, no extra packages.** Everything lives in `paid_search_xmr.py` so it can be pasted into a Snowsight
  Streamlit app for the pilot. Charts are Altair (a Streamlit dependency, so always present in Snowflake) after the first
  paste failed on a missing `plotly` module. The file is organised in numbered sections; the math is unit-tested through
  `tests/`.
- ✅ **Three questions, three tools** (2026-12-09 interview). "Is each output stable and what moved" is an XmR question.
  "Why did it move" is arithmetic: a funnel identity and a sum over entities. "What did we do" is an event log. The
  earlier app answered the second with a 13-rule playbook and the third by running XmR on spend and budgets, which is why
  it read as generic. Each tool now does only its own job.
- ✅ **Outputs only are charted: the funnel.** Thirteen metrics in four stages: demand (eligible impressions), impression
  share, impressions, lost share to budget and to rank; CTR and clicks; conversion rate and conversions; spend, cost per
  1,000 impressions, CPC and cost per conversion. Removed from the registry: budget capacity, pacing, the three allocation
  shares and top-of-page rate. Allocation became the Tactics split; pacing is read as lost share to budget next to the
  budget events; top-of-page rate was auction context the owner did not ask for. Budget capacity is still summed per
  entity, but only for the change log's threshold.
- ✅ **"Versus expected" means one thing.** Expected is the baseline window with known-cause weeks removed, scaled to the
  review window's length; the same reference the central line uses. The chart judges stability on weekly values; the
  decomposition attributes the gap on window totals so the identity holds exactly. They agree in direction and nearly in
  size, and the Method tab says so.
- ✅ **Stage attribution is log-mean (Divisia) decomposition**, exact with no residual: contribution of stage k equals
  L(actual, expected) × ln(stage actual ÷ stage expected). Impression share splits additively into lost-to-budget and
  lost-to-rank. A stage at zero in either window falls back to reporting the gap with no split.
- ✅ **Entity attribution is sums for volumes and within + mix for rates.** New locations show as positive contributors
  with a "Ramping" label and are never XmR-judged. A breadth line ("k of n entities signal, up/down") replaces the old
  network-wide versus local logic.
- ✅ **Inputs are a change log, not charts.** Events come from day-over-day differences in the daily feed (budget, status,
  bidding strategy) plus two derived from spend: a launch, counted only when the campaign's first week with spend is after
  the first week of data, and a no-spend week (zero after spend in the previous four weeks, unless a pause was reported).
  Demo mode and a failed daily query fall back to the weekly grain and say so.
- ✅ **A budget edit is meaningful by the moving-range rule.** The entity's weekly budget capacity gets a moving-range
  chart over the baseline; a week-to-week change above the upper range limit (3.268 × the mean moving range), with a floor
  of \$1 or 0.5%, counts. A flat history flags any real edit; a wobbly one filters small edits. Pauses, re-enables,
  strategy switches, launches and no-spend weeks always count. Changes are markers under every chart with hover text, a
  log per entity, and a "what changed this week" list on Overview.
- ✅ **Causality is alignment, not a model.** For each output signal the drill-down lists the changes in the signal's
  start week and the two weeks before. No holdouts, no experiments, no attribution weights.
- ✅ **Two drill paths, campaign as the floor.** Enterprise → Location → Campaign (a shared campaign counts half for each
  side, 50/50 until the mapping table says otherwise) and Enterprise → Tactic → Campaign (a shared campaign counts whole).
  The program level is gone: with search campaigns only there was one program.
- ✅ **No filters, no level switch.** The sidebar keeps the review window, baseline length, pin, conversion lag, known-cause
  windows and phase starts, with Rules 3 and 4 and the maturity threshold under an advanced expander. Programs, level,
  location and campaign filters, minimum spend, maximum entities and the trend toggle are gone; the Drill-down narrows.
- ✅ **Flat limits only.** The log-linear trend option was removed with its toggle: on the real enterprise series it
  extrapolated past a growth plateau and called most metrics shifts. Growth reads as a shift up, and the location and
  tactic tables say where it came from.
- ✅ **Outputs are Google's core platform conversions only:** `CONVERSIONS__GOOGLE_ADS`, conversion rate (÷ clicks) and
  cost per conversion. CTM relevant calls, 60-second calls and store visits are out of the registry for now.
- ✅ **Baseline = the 26 complete weeks before an 8-week review window, moving forward weekly unless pinned.** A v2
  should read baseline decisions from a governed phase table instead of re-choosing them per session.
- ✅ **Search campaigns only**, filtered in SQL. Performance Max and YouTube are not loaded.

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
- ⚠️ **Eligible impressions is Google's estimate.** The share identity holds by construction, but a "demand" move can be
  Google re-estimating. The Method tab says so.
- ⚠️ **The nearby-changes window.** Two weeks before a signal's detected start. A known-cause window between a change and
  the signal can push the detected start past that window, so the change is in the log and on the chart but not in the
  short list under the chart. Widening the lookback across excluded weeks is a small follow-up.

## Statistical choices
- Weekly grain, Monday weeks, complete weeks only; the latest complete week of conversion metrics is drawn hollow as
  provisional (Google restates conversions for days afterwards; the lag is a sidebar setting).
- Rules 1 and 2 by default; Rules 3 and 4 are a toggle (with 13 metrics × 100 locations the zone rules would produce a
  few dozen false alarms a week).
- Rates are ratios of weekly sums with a per-metric denominator floor; Laney p′ is the next step for low-click locations.
- Ramping entities (younger than the maturity threshold) are labelled rather than charted as signals; cohort ramp charts
  are not built yet.
- A budget edited mid-week shows as a partial change that week and the rest the next. Acceptable at the weekly grain.

## Not yet built
Google Ads change history in Snowflake (target CPA / ROAS values, keyword and negative edits, ad changes, Google's own
automated bid moves); a governed phase/annotation table; cohort ramp charts for new locations; Laney p′; a holiday
calendar; a locations dimension (opening dates currently come from the earliest campaign start date); click-to-drill on
charts (Streamlit cannot, so rankings pre-fill selectboxes instead).
