# Smart Support Triage

How do people phrase banking requests, and can a small, explainable model help a support team sort them?

This repository answers both questions from one dataset, [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets):

- **Data Analysis project:** audits and prepares the data, then explores how people write and where similar wording hides a different problem. Results are shown in Tableau.
- **Smart Support Triage:** reads a short support message, suggests a team, and sends urgent or uncertain messages to a person.

> **Status:** sessions S1–S10 are finished: data audit and preparation, the analysis questions, the Tableau tables, the data report, the model experiments, the decision policy, and an app with a Triage Inbox (CSV in and out), Try a Message and Model Insights. The Tableau workbook and screenshots are in `analysis/tableau/`, reviewed by the owner. S11 ran the frozen test once: all seven expectations were met (results below, [Model Card](docs/model-card.md)). The optional replication check (S11c) is not done. Progress is in [docs/STATUS.md](docs/STATUS.md).

## The problem and the user

A bank's support team gets short messages such as "Why is my transfer still pending?" or "My card was stolen". Someone has to read each one and send it to the right team, and the urgent ones must not wait in a queue.

The user is a **support team lead**. They load a CSV of messages and get, for each one, a suggested team and a status:

- **Urgent review:** a possible security problem (a stolen card, fraud, a payment the customer did not make). A person reads it first.
- **Review:** the system is unsure, or the request is something no team handles. A person decides.
- **Auto-route eligible:** the team score is high enough to send it to the suggested team.

It is a public-benchmark prototype, not a product: see the limits below and in the [Model Card](docs/model-card.md).

## Workflow

1. **Upload** a CSV with a `message` column in the Triage Inbox (or start from the sample messages).
2. **Score:** a TF-IDF and Logistic Regression model scores all 77 Banking77 intents, and the scores are added up by team.
3. **Decide:** the decision policy checks security first, then unsupported requests, then the team score against the routing threshold. The first check that applies sets the status and a one-line reason ([decision policy](docs/decision-policy.md)).
4. **Review:** filter by status, correct any team in the table, and download the results as a CSV.
5. **Check the model:** Try a Message explains one message; Model Insights shows the training results and the frozen test results.

## Results on the frozen test

The model, team map, rules and both thresholds were chosen on training data only. The official test set (3,080 messages) was then scored **once**, at the Git tag `s11-frozen`, with definitions committed before the run ([evaluation.md](docs/evaluation.md)). The expectations come from the [product contract](docs/contract/01-product-contract.md) and were written before the run.

| Measure | Expected | Training (ours) | Test | 95% interval | Met |
| --- | --- | --: | --: | --- | --- |
| Intent macro-F1 | at least 0.87 | 0.888 | **0.903** | 0.892 to 0.913 | yes |
| Team accuracy, before any review | at least 95% | 96.2% | **97.1%** | 96.5% to 97.7% | yes |
| Auto-route eligible share | at least 75% | 82.2% | **84.3%** | 83.0% to 85.5% | yes |
| Wrong team among auto-route eligible | at most 1.5% | 0.99% | **0.58%** | 0.35% to 0.95% | yes |
| Security messages marked Urgent | at least 93% | 97.2% | **97.9%** | 95.2% to 99.1% | yes |
| Security messages marked auto-route eligible | at most 2% | 0.88% | **1.25%** | 0.43% to 3.61% | yes |
| Out-of-scope (CLINC150) marked auto-route eligible | at most 10% | none | **5.3%** | 4.1% to 6.9% | yes |

- **Read with care:** the test set has exactly 40 messages per intent, so the shares on real traffic will differ. Training values are cross-validation, from models fitted on about 80% of the training data.
- **Three security messages were still auto-route eligible,** including a lost card described as "I cannot find my credit card". This is not fraud detection. The [Model Card](docs/model-card.md) discusses each one.
- All result files are in [`results/test/`](results/test/).

## Screenshots

The Triage Inbox with the sample messages:

![Triage Inbox](docs/screenshots/triage-inbox.png)

Try a Message on a stolen card with a second request:

![Try a Message](docs/screenshots/try-a-message.png)

Model Insights, the frozen test results:

![Model Insights](docs/screenshots/model-insights.png)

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
