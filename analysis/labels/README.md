# Labels reviewed by the owner

The time and mapping labels were drafted by a tool, then reviewed and corrected by the owner; the report must describe them this way, never as hand labels. `negation_rule.csv` and `money_rule.csv` were labelled by the owner alone.

Only the owner writes label files here. Code reads them and never changes them. Commit them, so the scores can be reproduced.

Editing `categories.csv` after labelling is expected and safe: the mapping score uses the category written in your label file, and the build lists what you changed.

## How much to label

| File | Rows |
| --- | --: |
| `time_rules.csv` | 100: 50 matched and 50 unmatched |
| `mapping_review.csv` | 160: 10 for each of the 16 intents marked Check |
| `negation_rule.csv` | 20 matched |
| `money_rule.csv` | 20 matched |

If you mark another intent Check after labelling, the build lists it as not labelled. It needs 10 new rows.

## How to label (Excel on Windows)

1. Open a file from `analysis/samples/`.
2. Fill the `label` column with `yes` or `no`. Use `note` for anything worth remembering.
3. Choose **Save As**, pick **CSV UTF-8 (Comma delimited)**, and save it into this folder **with the same file name**.
4. Do not save over the file in `samples/`, and do not use the plain "CSV" type: it breaks £ and €.

Then run `python -m analysis.build` from the repository root to see the progress and the scores.

## What the label means

| File | Question for each row | When `note` helps |
| --- | --- | --- |
| `mapping_review.csv` | Does the message fit the rule in the `rule` column? | What the message is about instead |
| `time_rules.csv`, group `matched` | Are **all** the kinds shown really in the message? | Which kind is wrong |
| `time_rules.csv`, group `unmatched` | Did the rules **miss** a time expression? | The words that were missed |
| `negation_rule.csv` | Does the message really contain a negation word used as negation? | What the word means instead |
| `money_rule.csv` | Is the matched text (all of it, if several) an amount of money? | What the number is instead |

The three kinds:

- `stated_duration`: an amount of time, such as "3 days" or "a week ago".
- `time_point`: a moment, such as "yesterday" or "last Friday".
- `timing_question`: asks how long or when, such as "how long does it take".

Note that in the `unmatched` group, `yes` is the bad news: the rules missed something.
