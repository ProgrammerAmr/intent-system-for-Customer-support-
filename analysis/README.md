# Data analysis: how people phrase banking requests

This is a complete data analysis project on Banking77, a public set of short English banking messages. It asks: **how do people phrase banking requests, and where does similar wording hide a different problem?** It uses training messages only, and you can follow it without the app in the same repository.

## What to read, in order

1. [report.md](report.md): the question, methods, results, dashboards and limits. About 20 minutes.
2. The notebooks, which show how each result was produced:
   - [01_audit.ipynb](notebooks/01_audit.ipynb): checking and preparing the data.
   - [02_mapping_and_rules.ipynb](notebooks/02_mapping_and_rules.ipynb): categories, time rules, log-odds and similarity.
   - [03_exploration.ipynb](notebooks/03_exploration.ipynb): the six questions.
3. The workbook, [Banking77_analysis.twbx](tableau/Banking77_analysis.twbx), or its screenshots: [How People Write](tableau/screenshots/how-people-write.jpg), [Intent Explorer](tableau/screenshots/intent-explorer.png), [Where Wording Overlaps](tableau/screenshots/where-wording-overlaps.png).

The data itself is described in the [Dataset Card](../docs/dataset-card.md).

## Folders

| Folder | What is in it |
| --- | --- |
| [notebooks/](notebooks/) | The three notebooks, saved with their results |
| [outputs/](outputs/) | Result tables written by code |
| [samples/](samples/) | Message samples written by code, to be labelled |
| [labels/](labels/README.md) | The labelled samples, and how each was labelled |
| [tableau/](tableau/README.md) | The tables Tableau reads, the dashboard specification, the workbook and screenshots |

The code is in [src/banking_data/](../src/banking_data/) (loading and preparation) and [src/analysis/](../src/analysis/) (the analysis).

## Open the workbook on Windows

1. Get the repository (clone it, or download it as a ZIP and unpack it).
2. Install the free Tableau Public app.
3. Double-click `analysis\tableau\Banking77_analysis.twbx`, or open it from inside the app with **File > Open**.
4. Choose a dashboard tab at the bottom. In **Intent Explorer**, select an intent to fill the word and message views.

The data is inside the workbook, so Python is not needed to view it.

The workbook also has a Summary page and a story. They are not part of the approved results; [the report](report.md#dashboards) says why.

## Rebuild the results

The commands are in [the report, under Reproduce](report.md#reproduce).

## Credit

Data: Banking77 by PolyAI ([repository](https://github.com/PolyAI-LDN/task-specific-datasets)), licensed [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Casanueva et al. (2020), [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807).
