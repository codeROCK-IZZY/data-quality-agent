# Data Quality Agent

A **LangGraph** agent that protects a data pipeline from bad batches. It profiles a table's clean
history, **proposes data-quality rules with tolerances learned from normal day-to-day variation**,
waits for a person to approve them, then checks every new batch, quarantines the bad ones, and explains
what broke, in which column, and the likely cause.

[![CI](https://github.com/codeROCK-IZZY/data-quality-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/codeROCK-IZZY/data-quality-agent/actions/workflows/ci.yml)

**Stack:** Python 3.12+ · LangGraph 1.3 (two graphs, human approval with `interrupt`, checkpointer) ·
LangChain + `langchain-anthropic` (optional Claude explanations) · pandas · NumPy · pytest · ruff ·
mypy (strict) · GitHub Actions

## The problem

Bad data rarely crashes a pipeline. It flows through and quietly breaks dashboards, billing and models:
an upstream service starts sending cents instead of dollars, a column is renamed, yesterday's file is
re-delivered, the mobile app's events stop arriving. Hand-written checks ("amount between the min and
max we saw") miss most of this and also fire on perfectly normal days, so people learn to ignore them.

## How it works

```mermaid
flowchart LR
    subgraph onboarding [Onboarding a table, once]
      B[clean history] --> P[profile and propose rules] --> H{{person approves,<br/>drops or loosens rules}} --> S[(rules.json)]
    end
    subgraph daily [Every new batch]
      N[new batch] --> V[validate] --> X[explain: column, observed, expected, likely cause] --> D{pass or quarantine}
    end
    S --> V
```

The profiler proposes eleven kinds of rule, each with a plain-language reason the reviewer sees:

| rule | what it catches |
|---|---|
| schema (names and types) | renamed, dropped or retyped columns |
| row count | partial loads, failed upstream jobs |
| maximum null share | fields no longer filled in |
| unique keys | retried loads, row-multiplying joins |
| value range, with an allowed outlier share | unit changes, bad defaults |
| numeric drift (PSI against the baseline) | pricing or currency bugs too small for any single value to look wrong |
| allowed categories | new spellings and codes |
| category mix drift | a segment (channel, country) disappearing |
| patterns (for example email) | formatting bugs |
| freshness | re-delivered old exports, jobs run for the wrong day |
| cross-column dependency (discovered: `country` determines `currency`) | broken mappings |

**Tolerances are learned, not guessed.** Each drift threshold is three times the largest
day-to-day change seen *between clean baseline days* (leave-one-out), with a floor, so normal
weekday and seasonal variation does not page anyone.

## Results

From `dq eval` ([full report](eval/reports/evaluation.md)). Rules were learned from 14 clean days of a
synthetic orders table (about 2,000 rows a day, eight countries and currencies, weekday and seasonal
patterns). 60 later clean days measure false alarms; 14 corruption types, each injected into 10 later
days, measure detection.

| rule set | clean days with a false alarm | corrupted batches caught | alert names the damaged column |
|---|---|---|---|
| **learned tolerances + drift + structure (this project)** | **0%** | **100%** | **100%** |
| without the drift checks | 0% | 86% | 86% |
| without row-count, freshness and cross-column checks | 0% | 79% | 79% |
| hand-written style: observed min/max and categories | 10% | 53% | 50% |

The drift checks are the only ones that catch "every price 35% too high" (no single value looks wrong)
and "app orders missing". The structural checks are the only ones that catch stale data, currency
mismatches and partial loads.

**Where it stops working.** The same corruptions at lower strength, about 300 days after the baseline:

| corruption | caught |
|---|---|
| prices too high by 2% / 5% / 10% / 20% | 0% / 0% / 0% / 0% |
| amounts in cents for 0.1% / 0.2% / 0.5% / 1% of rows | 0% / 10% / 0% / 50% |
| extra missing emails 0.5% / 1% / 2% / 5% | 0% / 20% / 100% / 100% |
| app orders lost 5% / 10% / 20% / 40% | 0% / 0% / 0% / 100% |

A 20% price error goes unnoticed this far from a two-week baseline, because the tolerance has to absorb
normal seasonal change. Catching it needs a seasonal baseline (same period last year) or a model of
expected values; see the limitations.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
dq demo           # onboard a table (proposal, approval), then quarantine a batch with amounts in cents
dq eval --gate    # the evaluation
pytest
```

`dq demo` prints:

```
Proposed 31 rules; approving them as a reviewer would.
QUARANTINE
orders: 2 check(s) failed. The batch is quarantined until someone reviews it.
- column 'amount': 2.79% outside 0.00..113434.76 (expected at most 0.20%). Likely cause: a unit change (for example cents instead of dollars) or a bad default.
- column 'amount': PSI 0.326 (expected at most 0.05). Likely cause: a pricing, currency or unit change affecting many rows at once.
```

## Known limitations

- **Synthetic data.** The table and corruptions are generated; real pipelines have messier baselines
  (holidays, launches) and the thresholds would need re-learning as the business changes.
- **No seasonality model.** Drift is measured against a fixed baseline, so slow or seasonal changes
  either need re-baselining or hide real problems of similar size (see the sensitivity table).
- **Ranges are per column.** `amount` mixes currencies, so its range is wide; conditional rules (range
  per currency) would catch small unit errors in one currency.
- **Claude explanations are optional** and not part of the evaluation; they see rule results only, never
  rows.

## License

MIT
