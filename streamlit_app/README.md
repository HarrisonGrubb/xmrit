# Paid search XmR (Streamlit in Snowflake)

One file, `paid_search_xmr.py`, that applies XmR process-behaviour charts to Google paid search at the weekly grain. It
splits metrics into **inputs** (spend, budget, demand, impression share, lost impression share, top-of-page rate, clicks,
CTR, CPC) and **outputs** (Google conversions, conversion rate, cost per conversion), tells you in plain words what moved
in the review window, and shows on every output chart which inputs moved in the same week.

Source: `RAW_FUNNEL.GOOGLE_PAID_SEARCH.TABLE_GOOGLE_PAID_SEARCH_CAMPAIGN_HISTORY` (backfill, used strictly before the
feed's first date) unioned with `…_CAMPAIGN_FEED` (daily full refresh, restatements included). Search campaigns only.

## Deploy to Snowflake (pilot path: copy and paste)
1. Snowsight → Projects → Streamlit → **+ Streamlit App**. Pick a database/schema the app can live in and a warehouse.
2. Replace the editor contents with all of `paid_search_xmr.py`.
3. Packages (top of the editor) → add **plotly**. `pandas` and `numpy` are already there.
4. Run. The app's role needs `SELECT` on both source tables.

The optional `snowflake.yml` does the same with the Snowflake CLI (`snow streamlit deploy --replace`).

## Run locally
```
pip install streamlit plotly pandas numpy snowflake-snowpark-python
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
| 5. data | the SQL, demo data, complete-week logic, scope aggregation |
| 6. analysis | review windows, running every chart, hover context, paused-campaign context |
| 7. charts | Plotly renderings |
| 8. UI | sidebar, tabs |

## The mapping table (next step)
Set `LOCATION_MAP_TABLE` (section 1) to a table with `CAMPAIGN_ID, LOCATION_ID, LOCATION_NAME, ALLOCATION_WEIGHT,
EFFECTIVE_FROM, EFFECTIVE_TO`. Until then locations are parsed from campaign names and shared campaigns are split 50/50.
