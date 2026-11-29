# Paid search XmR (Streamlit in Snowflake)

Applies XmR process-behaviour charts to Google paid search at the weekly grain, splits metrics into
**inputs** (spend, budget, demand, impression share, auction position, CPC) and **outputs** (conversions, relevant
calls, store visits, unit economics), and tells you in plain words what moved in the review window.

Source: `RAW_FUNNEL.GOOGLE_PAID_SEARCH.TABLE_GOOGLE_PAID_SEARCH_CAMPAIGN_HISTORY` (backfill, used strictly before the
feed's first date) unioned with `…_CAMPAIGN_FEED` (daily full refresh of a rolling window, restatements included).

## Layout
```
app.py                  Streamlit entry point (SiS main file)
xmr_app/xmr_core.py     XmR math: limits, Wheeler's rules, trending chart, narration (no Streamlit)
xmr_app/registry.py     metric registry: role, kind, numerator/denominator, floors, trend policy
xmr_app/mapping.py      campaign -> location mapping (name parser now; governed table later)
xmr_app/data.py         SQL, demo data, complete-week logic, scope aggregation
xmr_app/analysis.py     review windows, run all charts, states, hover context
xmr_app/charts.py       Plotly renderings
xmr_app/config.py       defaults: tables, exclusions, phase starts, settings
tests/                  pytest for the math and the parser
```

## Run locally
```
pip install streamlit plotly pandas numpy snowflake-snowpark-python
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # and fill in
streamlit run app.py
XMR_DEMO=1 streamlit run app.py        # synthetic data, no Snowflake needed
python -m pytest tests -q
```

## Deploy to Snowflake
With the Snowflake CLI, from this directory: edit `snowflake.yml` (warehouse, target database/schema via
`snow connection`), then `snow streamlit deploy --replace`. Or create the Streamlit app in Snowsight, upload `app.py`,
`environment.yml` and the `xmr_app/` folder to its stage, and set `app.py` as the main file. The app's role needs
SELECT on both source tables (and on the mapping table once it exists).

## The mapping table (next step)
Set `LOCATION_MAP_TABLE` in `xmr_app/config.py` to a table with columns `CAMPAIGN_ID, LOCATION_ID, LOCATION_NAME,
ALLOCATION_WEIGHT, EFFECTIVE_FROM, EFFECTIVE_TO`. Until then locations are parsed from campaign names and shared
campaigns are split 50/50.
