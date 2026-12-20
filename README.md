# Smart Support Triage

How do people phrase banking requests, and can a small, explainable model help a support team sort them?

This repository answers both questions from one dataset, [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets):

- **Data Analysis project:** audits and prepares the data, then explores how people write and where similar wording hides a different problem. Results are shown in Tableau.
- **Smart Support Triage:** reads a short support message, suggests a team, and sends urgent or uncertain messages to a person.

> **Status:** sessions S1–S10 are finished: data audit and preparation, the analysis questions, the Tableau tables, the data report, the model experiments, the decision policy, and an app with a Triage Inbox (CSV in and out), Try a Message and Model Insights. The Tableau workbook and screenshots are in `analysis/tableau/`, reviewed by the owner. S11a froze the test evaluation code ([docs/evaluation.md](docs/evaluation.md)); next: the one test run and the release (S11b). Progress is in [docs/STATUS.md](docs/STATUS.md).

## How the parts connect

```mermaid
flowchart LR
    raw["Raw Banking77"] --> audit["Audit"] --> prep["Prepared training data<br/>and change log"]
    prep --> eda["Exploration"] --> tab["Tableau and report"]
    prep --> model["Model and decision policy"] --> app["Streamlit app"]
```

The two tracks share the preparation step and are independent after it.

## Where to look

| Looking for | Go to |
| --- | --- |
| What the product does, and its limits | [Product contract](docs/contract/01-product-contract.md) |
| How the one test run is measured, fixed before it runs | [docs/evaluation.md](docs/evaluation.md) |
| The data analysis project: report, notebooks and dashboards | [analysis/README.md](analysis/README.md) |
| The data: source, removals and risks | [Dataset Card](docs/dataset-card.md) |
| Analysis questions and methods | [Data Analysis Track](docs/contract/02-data-analysis-track.md) |
| How the work is split | [Build plan](docs/contract/05-build-plan.md) |
| Progress and decisions | [Status](docs/STATUS.md) |
| Rules for Claude Code | [CLAUDE.md](CLAUDE.md) |

## Run it

Python 3.12 on Linux or Windows. The exact commands are in [CLAUDE.md](CLAUDE.md#commands):

1. **Set up:** create a virtual environment, then install `requirements.txt` and this package.
2. **Test:** `python -m pytest`.
3. **Train:** `python -m triage.train` writes the model to `models/` (not in Git).
4. **App:** `python -m streamlit run app/streamlit_app.py`. It opens a Triage Inbox with sample messages that takes your own CSV, and has two more screens, Try a Message and Model Insights.
5. **Experiments:** `python -m triage.experiments` rebuilds [results/experiments.csv](results/experiments.csv). Why the model was chosen: [docs/experiments.md](docs/experiments.md).
6. **Thresholds:** `python -m triage.thresholds` rebuilds the committed thresholds in `results/`; needed only after a change to the rules, team map, model settings or data. How they work: [docs/decision-policy.md](docs/decision-policy.md).
7. **Frozen test:** `python -m triage.evaluate` scores the test set once, only at the commit tagged `s11-frozen`, and refuses to run again. See [docs/evaluation.md](docs/evaluation.md).

## CSV format

UTF-8, a `message` column, an optional `message_id`, up to 5,000 rows and 10 MB. A broken file is rejected with a reason; a bad row is kept and marked Invalid. Details, including [what happens with a broken CSV](docs/app.md#what-happens-with-a-broken-csv), are in [docs/app.md](docs/app.md).

## Limits to know first

- This is a prototype on a public benchmark. It is not proven on a real bank's messages.
- The dataset has no dates or customer information, and its source does not say whether the messages came from real customers.
- Message counts per intent are not customer demand.

## Credits

Banking77 was published by PolyAI under CC-BY-4.0: Casanueva et al., 2020, [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807).

The out-of-scope check uses 1,000 messages of CLINC150 under CC BY 3.0: Larson et al., 2019, [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/). Details: [data/external/clinc150/SOURCE.md](data/external/clinc150/SOURCE.md).

The project is planned and built with help from Claude. The owner reviews and approves each stage.
