# The app

Run `python -m streamlit run app/streamlit_app.py` from the repository root, after `python -m triage.train`. It must be run from the root, where Streamlit finds [`.streamlit/config.toml`](../.streamlit/config.toml); started elsewhere, the app stops and says so.

| Screen | What it does |
| --- | --- |
| Triage Inbox (opens first) | Counts by status and team, a filtered table with an editable final team, CSV upload and download |
| Try a Message | One message in (typed or a clickable example), a status, a reason and a team out |
| Model Insights | What the training results say (model comparison, routing curve, thresholds, stability), the frozen test results, and the limitations |

The inbox opens with [hand-written sample messages](../app/sample_messages.csv). Corrections last only for the session and are cleared when another file is loaded. Nothing is written to disk and no message is logged.

## Try a Message

Picking an example fills the box and checks it at once. Typed text is checked with "Check message", and an old result disappears when the text changes. Intents and scores are under "Technical details". The examples are in [`src/triage/examples.py`](../src/triage/examples.py), so a test checks each one's status with the real model.

## Model Insights

Every number comes from [`results/`](../results/), read by [`src/triage/insights.py`](../src/triage/insights.py). The training results are: the classifier comparison (at the experiments' starting point, not the final pipeline), the chosen pipeline, the routing curve, both thresholds against their targets, and the five stability folds. A missing or damaged file hides its section and says which command rebuilds it. The frozen test results come from [`results/test/`](../results/test/): the expectations with intervals, the 6×6 team confusion, a calibration plot, the failure examples and the CLINC150 check. A broken test file says to restore it from Git, never to rerun the test ([Model Card](model-card.md)).

## CSV format

- UTF-8, with or without a byte order mark. In Excel: Save As, "CSV UTF-8 (Comma delimited)".
- Separated by commas. Quote a message that contains a comma or a line break.
- A `message` column. `message_id` is optional. Capital letters and spaces around a header do not matter.
- Up to 5,000 rows and 10 MB.

```csv
message_id,message
1,Why is my transfer still pending?
2,"My card was stolen, please help"
```

## What happens with a broken CSV?

A problem with the **whole file** rejects it: a red message says what is wrong, and no table or download is shown. A problem with **one row** never rejects the file: the row stays, marked Invalid with its reason, and the other rows are processed.

| Problem | What happens |
| --- | --- |
| Not UTF-8 (also an Excel `.xlsx` file renamed to `.csv`) | Rejected: save as "CSV UTF-8" |
| Empty file, or a header with no rows | Rejected |
| No `message` column | Rejected, and the columns found are listed |
| Two `message` or two `message_id` columns | Rejected |
| A row with more values than the header | Rejected, naming the line of the file where the row starts |
| Any other file that cannot be parsed | Rejected: "could not be read as a CSV" |
| More than 5,000 rows, or more than 10 MB | Rejected |
| Empty message, blank line, or a row with too few values | Kept as Invalid: "The message is empty." |
| Message over 1,000 characters | Kept as Invalid, with its length |
| No `message_id` column, or a blank id | An id is made from the row number, and a notice says so |
| Repeated id | Kept, with a warning; each row is corrected on its own |
| Extra columns | Ignored, and named in a notice |
| Words such as "NA" or "null" | Kept as text |

The checks are in [`src/triage/batch.py`](../src/triage/batch.py) and tested in [`tests/test_batch.py`](../tests/test_batch.py).

## The downloaded file

`triage_results.csv` has one row for each input row, in the same order: `message_id`, `message`, `predicted_intent`, `top_3_intents`, `suggested_team`, `team_score`, `status`, `reason`, `final_team`, `model_version`. Invalid rows have empty model fields. A score is not a probability of being correct.

It is UTF-8 with a byte order mark. A text cell that starts with `=`, `+`, `-`, `@`, a tab or a carriage return gets a leading apostrophe, so a spreadsheet does not run it as a formula. Another program reading the file sees that apostrophe. The table's own download button is switched off because it would skip this step. Copying cells out of the table is still possible and is not escaped.
