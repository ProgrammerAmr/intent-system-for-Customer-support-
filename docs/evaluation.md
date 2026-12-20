# Frozen test evaluation

**This page was committed in S11a, before any test run.** It fixes what the one test run measures and how, so no definition can be fitted to a result. No test-set or CLINC150 number appears here.

The code is [`src/triage/evaluate.py`](../src/triage/evaluate.py), run as `python -m triage.evaluate`. Its tests are in [`tests/test_evaluate.py`](../tests/test_evaluate.py) and use training messages or tiny made-up tables only.

## Why one run

01 says the test set is used once, after the pipeline, team map, rules and thresholds are frozen. A missed expectation is reported and explained, never fixed: no model, threshold, rule, mapping or metric code changes after the run. Early exploration already produced some test-set and CLINC150 results (01's "Disclosure", and its 7% on 200 CLINC150 messages), so this run is a frozen check, not a first look.

## How the run is guarded

The command refuses to start, before it reads any data, unless all of these hold:

- the working tree is clean (`git status --porcelain` prints nothing; Git-ignored files such as `models/` do not count);
- HEAD is exactly the commit the annotated tag `s11-frozen` points to (`s11-frozen^{commit}`);
- `results/test/` does not exist;
- `results/thresholds.json` is current (the same check the app uses).

**A second run is refused twice over.** `results/test/` exists after the first run. Once the results are committed on the `s11b-results` branch, HEAD is no longer the tagged commit. A deliberate rerun would mean deleting `results/test/` and checking out the tag again, on purpose. There is no `--force` option. The code only stops accidents; the record is Git: the tag, the commit that adds the results, and the commit and date inside `metrics.json`.

**If the run stops** (any error, including the agreement check below), it writes nothing and prints no message text. Such a stop is reported as a problem in the pull request and in `docs/STATUS.md`. It is never fixed and rerun quietly.

## What the run does

1. Trains the final pipeline on the prepared training data with `FINAL_SETTINGS`, through `triage.train.train_and_save`, into `models/`. The app then uses exactly the evaluated model. The model file's SHA-256 is recorded; it identifies the file but is not compared across computers, because the bytes can differ.
2. Loads the thresholds in `results/thresholds.json` as they are (security 0.18, routing 0.652).
3. Loads the official test set with `banking_data.source.load_raw("test")`, unchanged: all 3,080 messages, the 25 that overlap training included. Ids are `test-00001` onwards, by position.
4. Loads the 1,000 CLINC150 out-of-scope messages (below), hash-checked.
5. Scores every message through `TriageService`, the app's own path.
6. Trains the sensitivity model (below) in memory and scores the same test set.
7. Computes every output, then writes them all to `results/test/`, `metrics.json` last.

### The agreement check

Rates are measured by `triage.thresholds.measure` and `summary`, the code that chose the thresholds. To reuse them, the run turns the test messages into a `thresholds.Scored` (fold 0 for all; security and team scores rounded to 6 decimals; the wording rule and step 4 reasons from the same `Rules`). It then checks, message by message, that the status `triage.thresholds` implies equals the status `TriageService` gave. If even one differs, the run stops: the numbers would describe another system than the one the app runs.

An Invalid message (empty, or over 1,000 characters) gets the reason "Invalid" there: it is never Urgent or routed, but it stays in every denominator. None is expected: the audit found no empty test message, and the longest CLINC150 message is 89 characters.

## Definitions

| Term | Meaning |
| --- | --- |
| Security messages | Test messages whose label is one of the six intents with `security = yes` in `src/triage/teams.csv`. With 40 messages per intent, 240 |
| Team accuracy, before any review | The suggested team (highest summed score) equals the label's team, over all messages, whatever the status |
| Auto-route eligible share | Messages with status Auto-route eligible, over all messages |
| Wrong team among auto-route eligible | Auto-route eligible messages whose suggested team is not the label's team, over the auto-route eligible messages |
| Security messages marked Urgent | Security messages with status Urgent review (rule or score), over security messages |
| Security messages marked auto-route eligible | Security messages with status Auto-route eligible, over security messages |
| Out-of-scope messages marked auto-route eligible | CLINC150 messages with status Auto-route eligible, over 1,000 |
| Accuracy, macro-F1, per-intent precision, recall, F1 | The top intent against the label, over the 77 intents. An intent never predicted gets precision 0 |

## Intervals

- **Shares:** a 95% Wilson score interval (z = 1.96), plain Python. Unlike "share ± 1.96 standard errors", it stays between 0 and 1 and still works for shares near 0, such as the wrong-team rate. Wrong team uses the auto-routed count as its denominator.
- **Macro-F1:** it is not a share, so a percentile bootstrap: 1,000 resamples, seed 42, messages drawn with replacement within each true intent, so each resample keeps 40 per intent. The interval is the 2.5th to 97.5th percentile.

## The seven expectations

From 01, typed once in `EXPECTATIONS` (a test ties them to 01's table). An expectation is **met if the point value** meets the bound; the interval is shown beside it and does not decide. These are expectations, not gates.

| Measure | Bound |
| --- | --- |
| Intent macro-F1 | at least 0.87 |
| Team accuracy, before any review | at least 95% |
| Auto-route eligible share | at least 75% |
| Wrong team among auto-route eligible | at most 1.5% |
| Security messages marked Urgent | at least 93% |
| Security messages marked auto-route eligible | at most 2% |
| Out-of-scope messages marked auto-route eligible | at most 10% |

`training_ours` is read from `results/experiments.csv` and `results/thresholds.json`, never typed; it is empty for CLINC150, which was never run on training data. `training_contract` is 01's exploratory value.

**Coverage and review rates depend on traffic.** The test set has exactly 40 messages per intent, so its shares are not the shares real traffic would give.

## Output files (`results/test/`)

| File | Contents |
| --- | --- |
| `metrics.json` | The frozen identity (tag, commit, run date, scikit-learn and NLTK versions, model SHA-256 and CV macro-F1, both thresholds, hashes of raw train, raw test, prepared train and CLINC150, and the thresholds' fingerprint); the test measures with intervals and counts; status counts and review reasons; where the wording rule fired; the Dummy baseline; CLINC150; the sensitivity run |
| `expectations.csv` | `measure, direction, bound, training_ours, training_contract, test_value, ci_low, ci_high, n, met` |
| `per_intent.csv` | `intent, precision, recall, f1, support`, by intent name |
| `team_confusion.csv` | 6×6: rows the true team, columns the suggested team before review, in `teams.csv` order |
| `confused_pairs.csv` | The 10 intent pairs mixed up most, counting both directions: `intent_a, intent_b, a_as_b, b_as_a, total`. Ties by names |
| `calibration.csv` | 10 equal-width bins of the top-intent score, `[0, 0.1)` to `[0.9, 1.0]` with 1.0 in the last: `bin_low, bin_high, count, mean_score, accuracy`. An empty bin has count 0 and blank values |
| `failures.csv` | Failure examples, by the rules below. The only file with message text |
| `oos.csv` | CLINC150: `status, reason, count`. Reasons that hold a number are counted together, for example "Team score below the routing threshold" |

Every share is rounded to 6 decimals, so the files are the same on Linux and Windows.

**Dummy baseline:** scikit-learn's `DummyClassifier(strategy="most_frequent")`, fitted on the prepared training labels. It always predicts the largest training intent. Reported: accuracy and team accuracy with intervals, and macro-F1.

## Failure examples

Three rules, fixed now. Columns: `rule, message_id, text, true_intent, predicted_intent, true_team, suggested_team, top_intent_score, team_score, security_score, status, reason`.

| Rule | Which messages | Order | Rows |
| --- | --- | --- | --- |
| `wrong_team_auto_routed` | Auto-route eligible with the wrong team | highest team score first, then `message_id` | 10 |
| `security_auto_routed` | Security messages that were auto-route eligible | `message_id` | all |
| `confident_wrong_intent` | Any non-Invalid message whose top intent is wrong | highest top-intent score first, then `message_id` | 10 |

The third rule serves 01's error analysis: confident mistakes are where possible label errors show. Labels are never corrected.

## CLINC150 out-of-scope check

The 1,000 `oos_test` messages of [CLINC150](https://github.com/clinc/oos-eval) at a pinned commit, under CC BY 3.0. Source, licence and how the file was made: [`data/external/clinc150/SOURCE.md`](../data/external/clinc150/SOURCE.md). Used only here, never for training. All 1,000 are used instead of 01's 200: a narrower interval and no sampling choice (owner's decision, 2026-12-20). Measured: the share marked Auto-route eligible with its interval, and the status and reason counts.

## Sensitivity run

01 asks for "one sensitivity run with those training messages kept in". The same pipeline is trained on the prepared rows plus the 25 rows removed for matching a test message. Their text is blank in `removed_rows.csv`, so it comes from the raw training file by `message_id`. The 25 repeat no other row, so this equals preparing without step 1 (a test checks it). The thresholds stay unchanged.

It runs in the same command, at the same frozen commit, on the same test set. It is reported beside the main run and never used to choose anything. The model stays in memory and is never written to `models/`. Reported: accuracy, macro-F1 (no interval), team accuracy and the policy measures, with status counts.

## Which code may read the test split

A test ([`tests/test_package_boundaries.py`](../tests/test_package_boundaries.py)) allows a `load_raw` call, or a `test.csv` path, only in `main()` of `banking_data.source`, `banking_data.prepare`, `banking_data.audit` (counts and overlap detection, allowed by 02) and `triage.evaluate`. It scans `src/` and `app/`; tests may read the raw files to check hashes, counts and leaks.
