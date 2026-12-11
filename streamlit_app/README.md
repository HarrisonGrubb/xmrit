# Paid search XmR (Streamlit in Snowflake)

One file, `paid_search_xmr.py`, that applies XmR process-behaviour charts to Google paid search at the weekly grain and
answers three questions in order: **what moved**, **why**, and **what was changed**.

- **What moved** is an XmR question. Only outputs are charted: the four funnel stages (impressions, clicks, conversions,
  cost per action) and spend, thirteen metrics in all, at the enterprise, per location, per tactic (Alpha / Beta-Broad /
  Beta-Exact) and per campaign. Rules 1 and 2, flat limits, a 26-week baseline before an 8-week review window, known-cause
  windows, phase starts and a provisional latest conversion point.
- **Why** is arithmetic, not a model. On window totals the funnel is an exact identity, so the gap versus expected in
  conversions (or cost per conversion, CPC, impression share) splits exactly across stages by log-mean decomposition, and
  across locations or tactics by sums (volumes) or within-plus-mix terms (rates).
- **What was changed** is a change log read from the daily feed: budget edits, pauses and re-enables, bid-strategy
  switches, launches and no-spend weeks. A budget edit counts as meaningful when the entity's budget capacity moved more
  than its usual week-to-week movement (the XmR moving-range rule); the other events always count. Changes are drawn as
  markers under every chart and listed next to each signal.

Four tabs: **Overview** (the enterprise funnel, why conversions and cost per conversion moved, who moved it by location
and by tactic, what changed this week), **Explain** (the same attribution for any metric, with an "Open in Drill-down"
link), **Drill-down** (Locations or Tactics path, then campaign as the floor: cards, stage bars, by-campaign split, change
log, all thirteen charts with markers) and **Method & data**. The design and its reasoning are in `REDESIGN.md`; the
trade-offs in `DECISIONS.md`.

Source: `RAW_FUNNEL.GOOGLE_PAID_SEARCH.TABLE_GOOGLE_PAID_SEARCH_CAMPAIGN_HISTORY` (backfill, used strictly before the
feed's first date) unioned with `…_CAMPAIGN_FEED` (daily full refresh, restatements included). Search campaigns only.

## Deploy to Snowflake (pilot path: copy and paste)
1. Snowsight → Projects → Streamlit → **+ Streamlit App**. Pick a database/schema the app can live in and a warehouse.
2. Replace the editor contents with all of `paid_search_xmr.py`.
3. Run. No packages to add: charts use Altair, which ships with Streamlit. The app's role needs `SELECT` on both
   source tables. The change log reads the same two tables (daily budget, status and bidding-strategy columns); if that
   query fails the app derives changes from the weekly data and says so.

The optional `snowflake.yml` does the same with the Snowflake CLI (`snow streamlit deploy --replace`).

## Run locally
```
pip install streamlit pandas numpy snowflake-snowpark-python
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # and fill in
streamlit run paid_search_xmr.py
XMR_DEMO=1 streamlit run paid_search_xmr.py   # synthetic data with injected events, no Snowflake needed
python -m pytest tests -q
```

## Where things are in the file
| Section | What to edit there |
|---|---|
| 1. configuration | table names, `LOCATION_MAP_TABLE`, known-cause windows, phase starts, settings defaults |
| 2. XmR core | limits, Wheeler's rules, narration (pure functions, unit-tested) |
| 3. metric registry | the thirteen funnel metrics: stage, numerator, denominator, denominator floor, format |
| 4. campaign → location | the name parser; replaced by the mapping table when `LOCATION_MAP_TABLE` is set |
| 5. data | the SQL (weekly totals and daily changes), demo data, complete-week logic, scope aggregation, change events |
| 6. analysis | review windows, running every chart, the per-chart summary table |
| 6b. decomposition | funnel trees, stage contributions (log-mean), entity contributions (within / mix); pure, unit-tested |
| 6c. change events | per-entity roll-up of the change log, the moving-range rule, markers, nearby changes |
| 7. charts | Altair renderings (no extra packages) |
| 8. UI | sidebar, the four tabs |

## The mapping table (next step)
Set `LOCATION_MAP_TABLE` (section 1) to a table with `CAMPAIGN_ID, LOCATION_ID, LOCATION_NAME, ALLOCATION_WEIGHT,
EFFECTIVE_FROM, EFFECTIVE_TO`. Until then locations are parsed from campaign names and shared campaigns are split 50/50
on the Locations path (they count whole on the Tactics path).
