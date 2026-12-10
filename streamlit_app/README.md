# Paid search XmR (Streamlit in Snowflake)

One file, `paid_search_xmr.py`, that applies XmR process-behaviour charts to Google paid search at the weekly grain.

The third-pass redesign (`REDESIGN.md`) is landing in steps. Steps 1 and 2 are in: an **Overview** tab that judges the four
funnel questions (impressions, clicks, conversions, cost per action) with XmR charts at the enterprise, attributes the gap in
conversions and in cost per conversion to funnel stages and to locations or tactics by exact arithmetic, and lists what
changed in the latest week; an **Explain** tab that does the same attribution for any funnel metric; and a **Drill-down** tab
with two paths (Locations, Tactics) down to campaign, every funnel chart carrying markers and hover text for the change log.
The change log comes from the daily feed (budget edits, pauses, re-enables, bid-strategy switches, launches, no-spend weeks);
a budget edit counts when the entity's budget capacity moved more than its usual week-to-week movement, by the moving-range
rule. The older Priorities, State grid, Inputs and Outputs tabs remain until step 3. Those tabs still split metrics into **inputs** (the levers you set: spend, budget capacity, pacing, allocation across Alpha / Beta-Broad /
Beta-Exact) and **outputs** (demand, impressions, impression share and where it was lost, clicks, CTR, CPC, Google
conversions, conversion rate, cost per conversion), tells you in plain words what moved in the review window, shows on
every output chart which levers moved in the same week, and opens with a **Priorities** tab that matches each entity's
pattern of signals to a short playbook and ranks it by conversions at stake.

Source: `RAW_FUNNEL.GOOGLE_PAID_SEARCH.TABLE_GOOGLE_PAID_SEARCH_CAMPAIGN_HISTORY` (backfill, used strictly before the
feed's first date) unioned with `…_CAMPAIGN_FEED` (daily full refresh, restatements included). Search campaigns only.

## Deploy to Snowflake (pilot path: copy and paste)
1. Snowsight → Projects → Streamlit → **+ Streamlit App**. Pick a database/schema the app can live in and a warehouse.
2. Replace the editor contents with all of `paid_search_xmr.py`.
3. Run. No packages to add: charts use Altair, which ships with Streamlit. The app's role needs `SELECT` on both
   source tables. The change log needs the same two tables (daily budget, status and bidding strategy columns); if that query
   fails the app derives changes from the weekly data and says so.

The optional `snowflake.yml` does the same with the Snowflake CLI (`snow streamlit deploy --replace`).

## Run locally
```
pip install streamlit pandas numpy snowflake-snowpark-python
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # and fill in
streamlit run paid_search_xmr.py
XMR_DEMO=1 streamlit run paid_search_xmr.py   # synthetic data, no Snowflake needed
python -m pytest tests -q
```

## Where things are in the file
| Section | What to edit there |
|---|---|
| 1. configuration | table names, `LOCATION_MAP_TABLE`, known-cause windows, phase starts, defaults |
| 2. XmR core | limits, Wheeler's rules, narration (pure functions, unit-tested) |
| 3. metric registry | add or reclassify a metric: role, numerator, denominator, floor |
| 4. campaign → location | the name parser; replaced by the mapping table when `LOCATION_MAP_TABLE` is set |
| 5. data | the SQL (weekly and daily changes), demo data, complete-week logic, scope aggregation, change events |
| 6. analysis | review windows, running every chart, hover context, paused-campaign context |
| 6b. decomposition | funnel trees, stage contributions (log-mean), entity contributions (within / mix), pure and unit-tested |
| 6c. change events | per-entity roll-up of the change log, the moving-range rule for meaningful budget changes, markers, nearby changes |
| 7. charts | Altair renderings (no extra packages) |
| 8. UI | sidebar, tabs |

## The mapping table (next step)
Set `LOCATION_MAP_TABLE` (section 1) to a table with `CAMPAIGN_ID, LOCATION_ID, LOCATION_NAME, ALLOCATION_WEIGHT,
EFFECTIVE_FROM, EFFECTIVE_TO`. Until then locations are parsed from campaign names and shared campaigns are split 50/50.
