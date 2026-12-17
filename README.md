# Smart Support Triage

How do people phrase banking requests, and can a small, explainable model help a support team sort them?

This repository answers both questions from one dataset, [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets):

- **Data Analysis project:** audits and prepares the data, then explores how people write and where similar wording hides a different problem. Results will be shown in Tableau.
- **Smart Support Triage:** reads a short support message, suggests a team, and sends urgent or uncertain messages to a person.

> **Status: planning.** The design is written and no project code exists yet. Progress is in [docs/STATUS.md](docs/STATUS.md).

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
| Analysis questions and methods | [Data Analysis Track](docs/contract/02-data-analysis-track.md) |
| How the work is split | [Build plan](docs/contract/05-build-plan.md) |
| Progress and decisions | [Status](docs/STATUS.md) |
| Rules for Claude Code | [CLAUDE.md](CLAUDE.md) |

## Limits to know first

- This is a prototype on a public benchmark. It is not proven on a real bank's messages.
- The dataset has no dates or customer information, and its source does not say whether the messages came from real customers.
- Message counts per intent are not customer demand.

## Credits

Banking77 was published by PolyAI under CC-BY-4.0: Casanueva et al., 2020, [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807).

The project is planned and built with help from Claude. The owner reviews and approves each stage.
