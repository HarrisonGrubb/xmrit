# First-pass decisions and trade-offs

Written for review alongside the first draft. Each item says what was decided, why, and what would change it.

## Data

1. **Source precedence: FEED wins.** `TABLE_GOOGLE_PAID_SEARCH_CAMPAIGN_FEED` is a full daily refresh of a rolling window
   (2026-06-01 onward, restated conversions included). `…_CAMPAIGN_HISTORY` is a one-time backfill (2024-11-16 to
   2026-11-23) whose last week is a stale snapshot (fewer rows, conversions 25% low). The app reads HISTORY strictly
   before the feed's first date and FEED from there. *Changes if:* the feed window is ever shortened below the baseline
   length (then the history needs a refresh job).
2. **Weekly grain, Monday weeks, complete weeks only.** Weekly removes the day-of-week pattern; the week containing the
   latest loaded day is never shown; the latest complete week is drawn hollow for maturing metrics.
3. **NULL on an exported row means zero.** Paused campaigns report NULL cost with a row present (Chandler AZ, Oct 2026).
   Treating that as "missing" would hide a pause; treating it as zero makes it a Rule 1 signal, which is right.
4. **Only ~2 years of history.** That rules out week-of-year seasonal factors (needs 2 to 3 full cycles). No seasonal
   adjustment in this pass; the limits are wide enough that mild seasonality reads as noise, and anything larger will show
   as a shift that the review can attribute. *Changes if:* a third year accrues, or a demand index (eligible impressions)
   is adopted as the seasonal denominator.
5. **Known-cause windows are pre-filled, not detected.** Two windows found in the profile are excluded from every limit
   calculation by default and shown hatched: 2026-06-08 to 2026-08-09 (CTM relevant calls near zero, eligible impressions
   and lost-IS halved, store visits collapse) and 2026-08-31 to 2026-09-20 (CTM calls 5–50% of normal). **The first one
   coincides with the feed/history switch-over on 2026-06-01; confirm whether it is a tracking outage or an export
   artefact.** One phase start is pre-filled: 2025-03-10, when CTM relevant calls stepped from ~900 to ~3,500 a week (new
   conversion actions); no baseline reaches back across it. Edit all of these in the sidebar.

## Scope and mapping

6. **Default scope is SEARCH campaigns.** Performance Max and YouTube have different economics and YouTube's impression
   bursts (10–25M a week) would swamp every impression-based input. They are one click away in the sidebar.
7. **Locations are parsed from campaign names** (`VEG_NBS_Tier2_ChandlerAZ_Beta-Broad` → `chandleraz`), covering all
   612 campaigns; programs (NBS, PM, PYT, YT), variants (Alpha / Beta-Broad / Beta-Exact / Brand / VRC / VVC) and
   New/DeNovo flags are kept as dimensions. Shared campaigns (`PhiladelphiaPA/NorthernLibertiesPA_Shared`) are split
   50/50 as a placeholder. Known gaps the table should settle: `DenverCO/DTC_Shared` does not match the standalone
   `DTCCO`; `WashingtonDC_Georgetown/HStreet` is prefixed heuristically; YouTube "market" names (`TriState`,
   `Miami_WestPalmBeachFL`) are not hospitals. **The mapping table interface is designed in:** set `LOCATION_MAP_TABLE` to a
   table with `CAMPAIGN_ID, LOCATION_ID, LOCATION_NAME, ALLOCATION_WEIGHT, EFFECTIVE_FROM, EFFECTIVE_TO` and the parser is
   bypassed; weights let a shared campaign be allocated across hospitals.
8. **Enterprise view is three entities, not one:** all locations, same-store (locations whose first campaign started at
   least 52 weeks before the review window) and new. Enterprise totals tripled in two years from openings; the same-store
   entity is the chart that answers "did the existing business change?".

## Statistics

9. **Flat limits by default; trend adjustment is opt-in.** On the real enterprise series the log-linear (half-average)
   trend extrapolated past a growth plateau and reported 10 of 14 metrics as shifts; flat limits report growth as a shift
   up, which is at least true, and the same-store split handles attribution. The trending chart stays available in the
   sidebar for steady-growth series.
10. **Baseline = the 26 complete weeks before an 8-week review window, moving forward each week unless pinned.** This is
    a compromise. Wheeler's rule is to recompute limits only on a decision; a rolling anchor is the trailing-window trap
    in slow motion. The sidebar's "pin the baseline end date" stops the anchor; a v2 should read baseline decisions from a
    phase table so they are governed, not re-chosen per session.
11. **Rules 1 and 2 only by default** (Wheeler's recommendation); Rules 3 and 4 are a sidebar toggle. With 19 metrics
    times 100 locations, zone rules would produce a few dozen false alarms a week.
12. **Rates are ratios of weekly sums with a denominator floor** (blank weeks below it) rather than Laney p′ charts. The
    floor is per metric in the registry. p′ is the right next step for per-location conversion rates whose click counts
    vary more than about 3× week to week.
13. **Ramping entities are labelled, not charted as signals.** A location younger than the maturity threshold reports
    "ramping" instead of "shift"; the cohort ramp chart from the notebook is the proper tool and is not built yet.
14. **Narration states** are shift (dated by a least-squares change point; an excursion outside the limits that has
    recovered is described as such), one-off (any Rule 1 week in the review window, with a count), ended run, watch,
    ramping and noise. A regime never reaches back across a known-cause window.
15. **Hover context on outputs** lists, for the same entity, every input that fired a rule in that week and (deduplicated)
    the week before. It is context, not attribution: a budget cap and a call drop in the same week are a lead, not a cause.

## Deployment

16. Built for Streamlit in Snowflake: Snowpark session via `get_active_session()`, dependencies limited to the Anaconda
    channel (`pandas`, `numpy`, `plotly`), no custom components, `st.plotly_chart` width argument chosen by Streamlit
    version. All stats computed in pandas from one weekly × campaign query (~40k rows); results are cached per settings.
17. Campaign level analyses the largest N campaigns by spend (default 150) to keep first render under ~10 s.
18. Not yet built: a governed phase/annotation table (decisions persist only for the session), cohort ramp charts for new
    locations, Laney p′ for low-click locations, a holiday calendar, and a locations dimension (opening dates currently
    come from the earliest campaign start date).
