# Redesign: paid search XmR, third pass

Status: proposal from the December 2026 interview with the owner, accepted and built in the three steps listed at the end
(2026-12-09 to 2026-12-11). `DECISIONS.md` records what landed; this file keeps the reasoning.

## Recommendation

Rebuild the app around the search funnel. Run XmR charts on **outputs only**: each funnel stage and the cost of each
stage. Replace the playbook with **exact arithmetic decomposition** that says which stage, and then which locations or
tactics, account for an enterprise move. Replace the input charts with a **change log** derived from the daily feed,
filtered to meaningful changes by the XmR moving-range rule and drawn onto the output charts. Offer two drill paths,
**Locations** and **Tactics**, each down to campaign.

Three reasons.

1. **The current app blends three questions that need three different tools.** "Is each output stable and what moved" is
   an XmR question. "Why did it move" is arithmetic: a funnel identity and a sum over entities. "What did we do" is an
   event log. Pass two answered the second with a 13-rule playbook and the third by running XmR on spend, which is why
   the Priorities tab reads as generic and invented.
2. **The funnel is an exact identity, so the attribution needs no model.** Conversions equal eligible impressions times
   impression share times CTR times conversion rate, on window totals, with no residual. Volumes add across locations, so
   the enterprise gap versus expected is exactly the sum of the location gaps. Nothing has to be guessed.
3. **The data for the change log is already loaded.** The daily feed carries each campaign's daily budget, status and
   bidding strategy type. Budget edits, pauses, enables, strategy switches and launches fall out of day-over-day diffs
   with no new source.

## What the owner asked for (interview, 2026-12-04 to 2026-12-09)

- Monday use: overall performance at a high level, what contributed to things going well, which subsections warrant
  investigation. The app should connect input changes to output changes.
- Four questions, in order: are we getting more or fewer impressions (demand versus share); are impressions converting to
  clicks; are clicks converting to conversions; is the cost of any of those three a problem, drillable to who is driving it.
- Causality for this tool means a change log aligned to the output charts, with a little coincidence and lag, and no
  holdouts or experiments.
- Inputs need a "what changed" summary with a meaningfulness filter, not XmR charts. A one percent budget wobble is not a
  change. The feed-derived log is enough for the first version. Use the XmR moving-range rule as the filter.
- "Poorly performing" was the wrong word: an XmR signal is reason enough to investigate a subsection.
- Two separate drill paths, locations and tactics; campaign is the floor. Stay focused on the live app.

## The funnel and its charts

| Stage | Question | XmR charts | Explained by |
|---|---|---|---|
| 1 Impressions | More or fewer? | Impressions | Demand (eligible impressions) × impression share. Share = 1 − lost to budget − lost to rank. |
| 2 Clicks | Are impressions converting into clicks? | CTR, clicks | |
| 3 Conversions | Are clicks converting? | Conversion rate, conversions | |
| 4 Cost | Is the cost of an action a problem? | Spend, cost per impression, cost per click, cost per conversion | Cost per conversion = cost per impression ÷ CTR ÷ conversion rate |

Eleven charted metrics plus the two lost-share explainers, which appear only when impression share is being explained.
Removed from the registry: budget capacity, pacing, the three allocation shares, top-of-page rate. Allocation becomes the
Tactics split; pacing is replaced by lost share to budget plus budget events; top-of-page rate is auction context the
owner did not ask for.

Entity levels: enterprise, location, tactic (Alpha, Beta-Broad, Beta-Exact, other), campaign. Rules 1 and 2, flat
limits, provisional latest conversion point, known-cause windows and phase starts all stay as they are.

## Decomposition, which replaces the playbook

The reference is the baseline window with known-cause weeks removed, the same reference the central line uses, so
"versus expected" means the same thing on a chart and in a table.

### By stage: why did conversions, or cost per conversion, move?

On window totals, with every rate a ratio of window sums, the identity is exact for the review window and for the
baseline separately:

    conversions = eligible × (impressions / eligible) × (clicks / impressions) × (conversions / clicks)

So `ln(conv_review / conv_base)` is exactly the sum of the four stage terms `ln(stage_review / stage_base)`. Each term is
converted to conversions with the logarithmic mean `L(a, b) = (a − b) / (ln a − ln b)`: contribution of stage k equals
`L(conv_review, conv_base) × ln(stage_k_review / stage_k_base)`. The four contributions sum exactly to the conversions
gap. The same decomposition, with signs flipped on the rate terms, explains cost per conversion through cost per
impression, CTR and conversion rate, and cost per click through cost per impression and CTR.

Impression share is explained additively: the change in share is the negative of the sum of the changes in share lost
to budget and share lost to rank, exact when eligible impressions equal served plus lost impressions.

Note the estimator difference. The chart's central line is the mean of weekly rates; the decomposition uses window sums
so that the identity holds. The chart judges stability; the table attributes the gap. They agree in direction and
nearly in size, and the method page says so.

### By entity: who is driving it?

Volumes add. Define an entity's gap as its review-window sum minus its baseline sum scaled to the review window
length. The enterprise gap is exactly the sum of the entity gaps. New locations appear as positive contributors with a
ramping label; they are never XmR-judged.

Rates do not add. The enterprise rate is `Σ wᵢ rᵢ` with `wᵢ` the entity's share of the denominator. The change splits
exactly into a **within** term `Σ w̄ᵢ (rᵢ₁ − rᵢ₀)` and a **mix** term `Σ r̄ᵢ (wᵢ₁ − wᵢ₀)`, bars meaning the average of the
two windows. "Within" names the entities whose own rate moved. "Mix" says the denominator shifted toward entities with
a different rate.

Every row in the entity table carries: contribution to the enterprise gap, the XmR state of that metric at that entity,
the entity's own stage contributions, and its meaningful changes in the review window. Rows are ranked by absolute
contribution. A large contribution with an XmR signal is the thing to open. A line above the table gives breadth: how
many entities moved up and how many down, which is what the old network-wide check was for.

## Change log, which replaces the input charts

Derived per campaign from the daily feed (history before the feed starts, same columns):

| Event | Rule | Always meaningful? |
|---|---|---|
| Budget edit | Daily budget differs from the previous day; rolled up to the entity as the week-over-week change in budget capacity | No, filtered |
| Pause / enable | Status changes, or the existing no-spend rule (zero spend after spend in the previous four weeks) | Yes |
| Bid strategy change | Bidding strategy type differs from the previous day | Yes |
| Launch | First week with spend | Yes |
| Known cause, phase start | From the sidebar | Yes |

**Meaningful budget change.** The entity's weekly budget series gets a moving-range chart over the baseline. A
week-over-week change larger than the upper range limit, 3.27 × the average moving range, is meaningful. A floor of one
dollar or half a percent stops floating-point noise. If the team never touches budgets the average moving range is near
zero and every real edit flags; if budgets wobble weekly, small edits are filtered. That is the XmR instinct applied to
the delta rather than the level.

**Presentation.** Markers under the x-axis of every output chart for the entity, with hover text listing the week's
events. A "What changed this week" list on Overview and in each drill-down. The events column in the entity table.
Reading rule for causality: for each output signal, list the events in the same week and the two weeks before. No model.

**Not in the feed**, and the next source to add: target CPA and ROAS values, keyword and negative edits, ad changes, and
Google's own automated bid moves. These need Google Ads change history landed in Snowflake.

## Screens

Sidebar keeps review window, baseline length, pin, conversion lag, known-cause windows and phase starts, with Rules 3
and 4 and the maturity threshold under an advanced expander. Removed: programs, level, location and campaign filters,
minimum spend, maximum entities, the trend toggle.

1. **Overview** (enterprise). Header strip with latest week, review window and baseline. Four stage cards, each with a
   state badge, the one-line narration and a small XmR chart: impressions, CTR, conversion rate, cost per conversion,
   with clicks, conversions and spend as secondary lines. Then "Why conversions moved" and "Why cost per conversion
   moved" as four-bar contribution charts summing to the gap. Then "Who moved it": top positive and negative
   contributors by location and by tactic, with signal flags. Then "What changed this week".
2. **Explain.** Pick any of the eleven metrics and a split, Locations or Tactics. The full contribution table, with
   within and mix for rates, XmR state and events. Choosing a row sets the drill-down entity.
3. **Drill-down.** Path selector, Locations or Tactics; entity; then campaign as the floor. The entity's four stage
   cards, all eleven XmR charts with event markers, its own stage decomposition, the split of its gap by its children,
   and its change log.
4. **Method and data.** As now, plus the decomposition math and the change-log rules.

Hierarchy: Enterprise → Location → Campaign, and Enterprise → Tactic → Campaign. Shared campaigns keep the 50/50 split
on the Locations path and are whole on the Tactics path. The same-store versus new distinction becomes the ramping label
in the location table rather than separate enterprise entities.

## Kept and dropped

Kept: the XmR core and its tests, narration, the campaign-to-location parser, the weekly SQL plus a small daily query
for budget and status, aggregation plus a tactic level, Altair charts plus markers, flat limits, Rules 1 and 2,
provisional points, known-cause windows, phase starts.

Dropped: the Priorities tab with `PLAYBOOK` and `diagnose`, the Inputs tab, the state heatmap, the program level, the
budget, pacing, allocation and top-of-page charts, the trend toggle, the location and campaign filters, and the
network-wide versus local logic, which the breadth line and the entity table replace.

## Risks and open items

- Eligible impressions is Google's estimate. The share identity holds by construction, but a "demand" move can be Google
  re-estimating. The method page says so.
- The log decomposition needs positive totals at both ends. A stage at zero, such as a small campaign with no conversions
  in a window, falls back to reporting the gap without a stage split. The denominator floors stay.
- Within versus mix needs one sentence of explanation in the table caption or readers will misread mix as a location's fault.
- Streamlit cannot drill by clicking a chart. Rankings pre-fill selectboxes instead.
- A budget edited mid-week shows as a partial change that week and the rest the next. Acceptable at the weekly grain.
- Chart volume is about the same as today, eleven metrics across roughly seven hundred entities, and stays cached.

## Build sequence

1. Decomposition engine as pure, unit-tested functions, the tactic level, Overview and Explain. The existing XmR core and
   data layer stay.
2. Change log: daily query, event derivation, the meaningfulness rule, markers, and Drill-down with the two paths.
3. Remove the old tabs and sidebar controls; update tests, README and DECISIONS.

One pull request per step, each leaving the app runnable.
