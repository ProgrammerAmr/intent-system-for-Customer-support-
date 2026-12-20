# Status

Read this first in every session. It shows what is finished, what comes next, and which files to read.

**Next session:** S11c (optional, only when the owner says go). Replication check
**State:** S1 to S11b are done. The test set was scored once at tag `s11-frozen`; all seven expectations were met.

## Project summary

**Where we are**
- Data: a hash-checked loader, an audit and the prepared training set (9,948 messages, 77 intents).
- Analysis (S3-S6): mapping approved; six questions tested (3 approved, 3 reworded); six Tableau tables; three reviewed dashboards; report, `analysis/README.md` and Dataset Card.
- NLP (S7-S11b): the chosen pipeline with the decision policy (security 0.18, routing 0.652), in an app with three screens. One frozen test run (2026-12-20, tag `s11-frozen`, commit `87a01ff`): macro-F1 0.903, team accuracy 97.1%, auto-route share 84.3%, all seven expectations met. Results in `results/test/`, the Model Card and Model Insights.

**Per session**
- Setup, S1, S2: contract (`docs/contract/`, `CLAUDE.md`), loader `banking_data/source.py`, `data/raw/` (`SOURCE.md`), `text.py`, `audit.py`, `prepare.py`, `data/prepared/`, `01_audit.ipynb`, `analysis/report.md`, `tests/`.
- S3, S4, S5: `src/analysis/` (`questions.py`, `exploration.py`, `effects.py`, `tableau.py`), `analysis/samples/`, `outputs/`, notebooks `02` and `03`, `analysis/tableau/`, "Questions tested" in `analysis/report.md`, `test_tableau.py`.
- S6: `analysis/report.md` completed, `analysis/README.md`, `docs/dataset-card.md`, `analysis/tableau/screenshots/`, `test_docs.py`.
- S7, S8: `src/triage/` (`train.py`, `predictor.py`, `teams.py`, `teams.csv`, `text.py`, `experiments.py`), `Settings` in `train.py`, `app/streamlit_app.py`, `results/experiments.csv`, `docs/experiments.md`, `test_triage.py`, `test_experiments.py`.
- S9: `policy.toml`, `policy.py`, `thresholds.py`, `service.py`, frozen `teams.csv`, `results/threshold*`, `docs/decision-policy.md`, `test_policy.py`, `test_thresholds.py`.
- S10 (a, b): `batch.py`, `insights.py`, `examples.py`, `app/screens/`, `app/shared.py`, `app/sample_messages.csv`, `.streamlit/config.toml`, `docs/app.md`, `tests/conftest.py`, `test_batch.py`, `test_app.py`, `test_insights.py`.
- S11a: `evaluate.py`, `docs/evaluation.md`, `data/external/clinc150/` (`oos_test.csv`, `SOURCE.md`), `test_evaluate.py`, the test-split allowlist in `test_package_boundaries.py`.
- S11b: `results/test/`, test readers in `insights.py`, the Test results section of Model Insights, `docs/model-card.md`, four README sections, `docs/screenshots/`, result checks in `test_docs.py`.

**Things a new session must know**
- Raw columns are only `text` and `category`. Values are read as strings and nothing becomes NaN (`load_raw` in `source.py`). Expected SHA-256 hashes live in `EXPECTED_SHA256` in `source.py` and in `data/raw/SOURCE.md`. Raw files keep CRLF line endings. Leak tests skip cells that are exactly an intent label: a label can share a key with a test message.
- Python is 3.12. Only `requirements.txt` holds versions. It was frozen on Linux, so Windows-only helpers such as `colorama` are not pinned.
- `data/prepared/` is committed. Tests fail if it is stale: rerun `banking_data.audit` and `prepare`. `matching_key` is frozen (pinned by a test). Text rules for word counts change `text_analysis` only. Rerun the notebooks after `banking_data` or `analysis` changes (command in `CLAUDE.md`). `text_analysis` keeps "don't" as one word. A typed "dont" stays a different word (113 uses against 2,249).
- The owner fills copies of `analysis/samples/` into `analysis/labels/` and commits them, so scores can be reproduced. Code never writes there. A change to a time rule or `text_analysis` makes the time labels stale, and one to `negation_found` or `money_found` the skim labels. Mapping labels are scored from the label file, so editing `categories.csv` is safe.
- `questions.py` was committed before any result (check 1): change no rule or pass rule after seeing a number. Without the intents `negation_by_name` flags, Q1 keeps 9 of 23 Failure intents. Verdicts are computed in `exploration.py` and saved in `q_checks.csv`; a test keeps the report's summary table equal. Q6 is the weakest: only 3 of 12 Fees intents show an amount more often than other messages.
- An approved mapping change goes in one commit: `categories.csv`, the same rows in `03`, the counts in `test_mapping_counts`, and the samples rebuilt by `analysis.build`. Tests fail until all four agree; do not loosen them.
- Splitting apostrophes reproduces the contract's similarity counts, so ours are lower: Tableau pairs are 77 at 0.85 (02's preliminary 80), and time counts are 207 / 260 / 388, below the contract's preliminary 287 / 274 / 439 (that cause is not found: the exploratory code is not in the repo). Do not change rules to match. `analysis.build` writes `analysis/outputs/` and `analysis/tableau/`; only pairs at 0.80 or higher are exported.
- The workbook also holds a Summary page and a story that are not approved results (one story caption is false); the report says so. If the owner changes the workbook or retakes the Intent Explorer screenshot, update the "Dashboards" part of the report, `analysis/README.md` and 02 to match.
- The model is not committed: run `python -m triage.train` once per clone (about 20 seconds on 12 cores). The app loads only `models/`, after checking the scikit-learn version and file hash. `teams.csv` is frozen (S9); a test ties it to 01's table. After a change to `policy.toml`, `teams.csv`, the settings or the prepared data, run `python -m triage.thresholds`; the app and tests refuse stale thresholds.
- S8 and S9 vs 01: macro-F1 0.888 and team accuracy 96.2% (01: 0.893, 96.5%); security 0.18 (about 0.22), routing 0.652 (0.636-0.657), coverage 82.2% (82.9%), urgent 9.5% (8.9%), security caught 97.2% (96.9%). Folds miss the targets sometimes (wrong team up to 1.3%, caught down to 94.9%). The wording rule alone catches 49% (01: 55%), and Naive Bayes is 0.071 below 01; neither cause is proven. Never pass `C` (deprecated in 1.10). On 01's example "What's the weather?" the app says Review with Fees & FX at 0.257 (01: Cards, 0.37). `FINAL_SETTINGS` must equal the CSV's choice (a test). WordNet data is only for `triage.experiments`.
- The test set has been used. Never rerun `triage.evaluate`, never edit `results/test/` or `docs/evaluation.md`, and change no model, threshold, rule, mapping or metric code because of a result. A test ties `results/test/metrics.json` to the current settings, team map, rules and data, so such a change fails it. README and Model Card result rows are checked against `results/test/` by `test_docs.py`. `insights.py` repeats `evaluate.py`'s paths and columns (a circular import otherwise); a test keeps them equal.
- For S11c: the replication check runs the analysis code unchanged and replaces "Replication on test data" in `analysis/report.md`; tests read every `**Finding:**` or `**Caveat:**` line there (12, quoted in the Tableau README) and every `| Q` row below "Questions tested". The unsupported check matches words, not meaning (14 of 15 training matches are `failed_transfer`). Fill the Model Insights test placeholder (`insights.py`, `app/screens/model_insights.py`).
- Screens go in `app/screens/` (never `app/pages/`); CSV logic is in `batch.py`, results reading in `insights.py`, and screens only draw. The inbox keeps the batch in the session, because the uploader empties when the user changes screen. Keep `disableDataExport` on: the table's own CSV button skips formula escaping (a test checks it). AppTest cannot edit a table cell; S10a checked editing by driving headless Chrome.

## Sessions

States: `Not started`, `Planning`, `Approved`, `In review`, `Merged`.

| Session | State | Needs | Read before planning (in `docs/contract/`) |
| --- | --- | --- | --- |
| S1. Setup and raw data | Merged | Nothing | 04: work order steps 1-2, files, hashes, tests; 02: packages and repository; 05 |
| S2. Audit and preparation | Merged | S1 merged | 04: all; 02: versions of the text, test data policy |
| S3a. Mapping and time rules | Merged | S2 merged | 03: all; 02: methods and definitions, decisions |
| S3b. Log-odds and similarity | Merged | S3a merged | 02: methods and definitions, decisions |
| S3c. Smaller label samples | Merged | S3b merged | 02: time expressions; 03: how to approve |
| S4a. Question definitions | Merged | S3a to S3c merged, owner's labels done | 02: questions, methods, test data policy |
| S4b. Questions tested | Merged | S4a merged, skim samples labelled or declined | 02: questions, methods; 03: how to approve |
| S5. Tableau tables | Merged | S4b merged | 02: Tableau workbook |
| S6. Data report | Merged | S5 merged, dashboards reviewed by the owner | 02: all; 04: expected outputs |
| S7. Thin NLP version | Merged | S2 merged | 01: inputs and outputs, data and ML plan, architecture |
| S8. Experiments | Merged | S7 merged | 01: data and ML plan, evaluation |
| S9. Decision policy | Merged | S8 merged | 01: teams, decision policy, evaluation |
| S10. Full app | Merged | S9 merged | 01: inputs and outputs, screens, decision policy |
| S11a. Freeze the evaluation | Merged | S1 to S10 merged | 01: evaluation, limitations; 02: test data policy |
| S11b. Test run and release | Merged | S11a merged, tag `s11-frozen` pushed | `docs/evaluation.md`; 01: evaluation, limitations, milestone 6 |
| S11c. Replication check (optional) | Not started | S11b merged, owner says go | 02: test data policy |

What each session delivers and leaves out is in [05-build-plan.md](contract/05-build-plan.md).

**Parallel work:** one session at a time until S2 is merged. After that, at most two, one from S3-S6 and one from S7-S10. Never run two sessions that change `banking_data`.

## Waiting on the owner

- [ ] Optional: commit a retaken Intent Explorer screenshot (`analysis/tableau/screenshots/intent-explorer.png`) with an intent selected and the money view at the top
- [ ] Confirm the reading of `similarity_pairs.csv`, if Q5 should be validated
- [ ] Data Analysis submission deadline
- [ ] NLP submission deadline
- [ ] NLP instructor allows NLTK and scikit-learn
- [ ] Both instructors know the courses share a dataset and repository
- [ ] Each course's policy on AI coding tools

The dashboards use approved findings, or reworded ones in their narrowed wording.

## Decision log

Add one row for each approved decision that changes or settles the contract.

| Date | Session | Decision | Reason |
| --- | --- | --- | --- |
| 2026-12-17 | Setup | The contract was added to the repository as the reference | Every session starts from the same agreements |
| 2026-12-18 | S1 | Python 3.12, set by `requires-python` | Both computers run the same version |
| 2026-12-18 | S1 | `requirements.txt` holds every pinned version; `pyproject.toml` only describes the package | Indirect dependencies are pinned too |
| 2026-12-18 | S1 | `pandas==3.1.2` and `pytest==9.2.0` approved | Reading the CSV files and running tests |
| 2026-12-18 | S1 | `src/` is found through an editable install | `python -m` and pytest work the same way |
| 2026-12-18 | S1 | Expected raw hashes live in `source.py`; a test keeps `SOURCE.md` equal | One source of truth |
| 2026-12-18 | S1 | Raw files downloaded once, no download script | The files are committed and the hash check proves them |
| 2026-12-18 | S1 | A test enforces the package import boundaries | The rule is checked from the start |
| 2026-12-18 | S1 | `CLAUDE.md` language changed to English by the owner's request | The owner asked for this change |
| 2026-12-18 | S2 | The matching key turns every non-letter, non-digit character into a space; £, € and $ become words | Reproduces the contract counts and keeps currencies apart |
| 2026-12-18 | S2 | Rows removed for matching test have blank text in `removed_rows.csv` | Test messages are never written; overrides the column list in 04 |
| 2026-12-18 | S2 | `data/prepared/` is committed, with drift tests | Windows needs no Python step, and data changes show in pull requests |
| 2026-12-18 | S2 | `text_display` turns all whitespace, line breaks included, into one space | One line per message |
| 2026-12-18 | S2 | The kept copy is the lowest `message_id`; `matched_row` holds the test id, the other conflicting row, or the kept row | Each removal can be traced |
| 2026-12-18 | S2 | `matching_key` is frozen by a test; `text_analysis` may change in S3 | S3 text rules must not change which rows are removed |
| 2026-12-18 | S2 | `ipykernel==7.4.0` and `nbclient==0.11.0` approved; the notebook is committed with outputs | Run the notebook and show the evidence on GitHub |
| 2026-12-18 | Owner | Owner exception: GitHub Actions runs the tests on Windows and Ubuntu for every pull request (optional polish in the contract) | Tableau and the demos run on Windows, so problems show early |
| 2026-12-18 | S3 | Split into S3a (mapping, time rules, samples) and S3b (log-odds, similarity) | Keeps each review small and starts labelling sooner |
| 2026-12-18 | S3 | `text_analysis` keeps an apostrophe between two letters; this changes 02's "punctuation removed" | No stray "t" word, and no "it's"/"its" collisions |
| 2026-12-18 | S3 | Time rule word lists are in `time_rules.py`, written before any count; "a", "an", "one" count only before "ago" | A limit such as "in a day" is not a duration |
| 2026-12-18 | S3 | The mapping is `src/analysis/categories.csv`; a test keeps it equal to 03 | pandas and Tableau can read it, and it stays apart from the S9 team map |
| 2026-12-18 | S3 | The mapping sample asks "does it fit its category rule"; the scorer flags intents below 70% | 03's approval rule needs it |
| 2026-12-18 | S3 | The time sample is one pool of 100 matched and 100 unmatched | Follows the contract |
| 2026-12-18 | S3 | Similarity fits TF-IDF on all prepared training messages; the fit-inside-folds rule is for held-out evaluation | A descriptive measure has no held-out data |
| 2026-12-18 | S3 | `scikit-learn==1.10.0` approved for S3b | TF-IDF and cosine similarity |
| 2026-12-18 | S3 | Mapping labels are scored against the category and status saved in the label file | The score is evidence for the mapping decision and must survive the edit it leads to |
| 2026-12-18 | S3b | `cloudpickle==3.1.3` and `narwhals==2.31.0` approved | Required by scikit-learn 1.10.0 |
| 2026-12-18 | S3b | Settings intents: per category the most, median (lower) and fewest messages, ties alphabetical, plus `card_arrival` | Chosen by rule before any result |
| 2026-12-18 | S3b | An overlap pair comes from a closest message with another intent; it is stored once | Matches the contract's unit |
| 2026-12-18 | S3b | Scores are rounded to 6 decimals before ranking, ties and thresholds (`>=`) | Same files on Linux and Windows |
| 2026-12-18 | Owner | Smaller samples: 50 + 50 time messages, and 10 for each of the 16 Check intents only; targets stay 90% and 70% | Time. The evidence is weaker and the report must say so |
| 2026-12-19 | Owner | The label files were drafted by a tool and then reviewed and corrected by the owner. The report must describe them this way, never as hand labels | States how the evidence was made |
| 2026-12-19 | Owner | The category mapping is approved as drafted; no category changes | All 16 Check intents scored at least 7 of 10 |
| 2026-12-19 | S4 | Split into S4a (definitions, skim samples) and S4b (results) | Each review stays small and the rules are fixed before any number |
| 2026-12-19 | Owner | No new mapping status; "Check" stays as the list of re-read intents | Step 4 of 03 needs that list, and no intent is below 70% |
| 2026-12-19 | Owner | `negation_by_name` also treats "unable" as negation | `unable_to_verify_identity` says "cannot" by definition |
| 2026-12-19 | Owner | Pass rules for checks 3 and 4 are written in `questions.py` before any result | A verdict cannot be fitted to the numbers |
| 2026-12-19 | S4a | Q1 and Q2 compare Failure or delay with Information & requests, Q6 Fees & amounts with all others; Q3 tests "under 5% of distinct words cover half of all uses" | A one-intent group cannot test check 3, and Q3 needed a testable statement. Approved by merging S4a |
| 2026-12-19 | Owner | Verdicts: approved if every check that applies passes; reworded if check 4 passes but check 2 is not done, check 3 fails or the finding needs the Check intents; dropped if check 4 fails or check 2 is below 90% | 02 gives no rule for "reworded". Approved before any result |
| 2026-12-19 | Owner | Check 2 does not apply to Q3 and Q4; for Q5 it needs the owner's confirmed reading of the pairs (not done) | Q3 and Q4 only count words |
| 2026-12-19 | Owner | A finding disappears without the Check intents if the sign flips, the interval includes 0 or check 3 starts to fail | 03 step 4 did not define it |
| 2026-12-19 | Owner | The negation and money samples were labelled by the owner alone | The report must say how each label was made |
| 2026-12-19 | Owner | A sixth table, `vocabulary_coverage`, is added; this changes 02's list of five tables | Q3 is approved and needs its curve |
| 2026-12-19 | S5 | `analysis.build` also writes the Tableau tables, from the same closest-message and log-odds results | One command keeps outputs and tables in step |
| 2026-12-19 | S5 | `overlap_pairs` holds only pairs at 0.80 or higher, single words | Lower scores were never checked |
| 2026-12-19 | S5 | `intents` holds counts beside shares; a category share in Tableau is SUM(count) / SUM(messages) | Averaging intent shares gives a different number |
| 2026-12-19 | S5 | Tableau CSV files have a byte order mark | Excel on Windows then reads £ and € correctly |
| 2026-12-20 | Owner | A draft team map (`src/triage/teams.csv`) arrives in S7, not S9; S9 freezes it | Milestone 2 says the app returns a team |
| 2026-12-20 | Owner | The model files are not committed; `python -m triage.train` rebuilds them | About 15 MB per retrain would stay in Git history |
| 2026-12-20 | Owner | `streamlit==1.68.0` approved, with its 21 indirect packages | The app's screen |
| 2026-12-20 | Owner | The metadata records the model file's SHA-256, checked before `joblib.load` | A damaged or swapped file is refused before it can run code |
| 2026-12-20 | S7 | Baseline: default regularisation, `max_iter=1000`, 5 shuffled stratified folds with seed 42 | The contract's common starting point; repeatable |
| 2026-12-20 | Owner | `LogisticRegression` sets `solver="lbfgs"` explicitly | scikit-learn 1.10's default "auto" may change without a warning |
| 2026-12-20 | Owner | `nltk==3.10.4` approved, with `regex`, `defusedxml` and `tqdm` | Porter stemming and WordNet lemmatization |
| 2026-12-20 | S8 | Alpha values 1, 0.1, 0.01, 0.001; a gap of 0.003 or less is a tie, won by the simpler option; fixed and committed before any result | Choices cannot be fitted to the numbers |
| 2026-12-20 | S8 | The linear SVM is compared but cannot be the final model | It gives no per-intent scores to sum by team |
| 2026-12-20 | Owner | Digits checked as one extra row (kept or a placeholder); a tie keeps them | 01 asks for numbers to be handled above 1% of messages; 2.1% have one |
| 2026-12-20 | Owner | If Naive Bayes wins, the final alpha check does not apply | Its alpha is smoothing, not regularisation |
| 2026-12-20 | S8 | Final pipeline: lowercase, Porter, 1-gram TF-IDF, Logistic Regression, alpha 0.1; results in `results/experiments.csv`, reasons in `docs/experiments.md` | Won or tied each comparison under the rule; CV macro-F1 0.888 |
| 2026-12-20 | S8 | WordNet data is downloaded once outside the repository and used only by `triage.experiments` | Tests, training and the app need no download |
| 2026-12-20 | Owner | Every session updates README.md and any document its change makes false, in the same pull request | Documents had fallen behind the code |
| 2026-12-20 | Owner | 04: "Nothing is written yet" replaced; S1 and S2 built the plan | The sentence was out of date |
| 2026-12-20 | Owner | 03: no longer a draft; approved on 2026-12-19 after reviewing 10 messages per Check intent, labels drafted by a tool and then reviewed and corrected by the owner | The mapping was approved |
| 2026-12-20 | Owner | 01, 02 and the contract README: "draft" removed from the category mapping | The mapping was approved |
| 2026-12-20 | Owner | 02: the dashboard views were chosen in S5 | The sentence said they were still to be chosen |
| 2026-12-20 | Owner | 02: a note under "Provisional" says what is settled and what is open (dashboards built, not reviewed, not in the repository; Q5 pairs not confirmed) | The table read as if nothing was settled |
| 2026-12-20 | Owner | 05: S9 freezes the team map | The draft map arrived in S7 |
| 2026-12-20 | Owner | 05: the Claude Project text says plain English; sessions run in the cloud or on Linux | Matches the 2026-12-18 language change and how sessions run |
| 2026-12-20 | Owner | 02: the time-rule sample is described as labels drafted by a tool, then reviewed and corrected by the owner, not "by hand" | States how the evidence was made, as the 2026-12-19 row requires |
| 2026-12-20 | Owner | Team mapping frozen as drafted: all nine ambiguous intents keep their drafted team; every `teams.csv` row is `Final` | The owner read training messages for the nine; frozen before any threshold |
| 2026-12-20 | Owner | Security wording adds stole, steal, thief, mugged, fraudulent, fraudster, hacker, unrecognised, didn't recognise, didn't authorise and lost mobile to 01's list | Common word forms the list missed; approved before any run |
| 2026-12-20 | S9 | Step 4 order: language, unsupported, no known word. Routing is chosen with every step 3 and step 4 message set aside | The more precise reason wins; the choice follows the flowchart |
| 2026-12-20 | S9 | Thresholds are generated by `triage.thresholds`; rules and targets are in `policy.toml`. Security 0.18, routing 0.652 | Generated values are never typed |
| 2026-12-20 | Owner | 01: chosen thresholds are generated into `results/thresholds.json` | The config sentence now matches the build |
| 2026-12-20 | Owner | 01: the six teams and nine mappings are accepted | Frozen in S9 |
| 2026-12-20 | Owner | 01: the 1% wrong-team and 97% security targets are accepted as stated assumptions | Used to choose the thresholds |
| 2026-12-20 | Owner | The dashboards are reviewed; 02's "Provisional" note says the workbook and three screenshots are in `analysis/tableau/` | The owner uploaded them and reviewed them |
| 2026-12-20 | Owner | S10 is split: S10a (CSV, sample data, Inbox, navigation) and S10b (Try a Message examples, Model Insights) | Each review stays small |
| 2026-12-20 | Owner | A repeated `message_id` is kept with a warning; corrections are tied to the row number | One repeated id should not block a batch, or send a correction to the wrong row |
| 2026-12-20 | Owner | A blank line in a CSV is a row with an empty message (Invalid) | Nothing is dropped silently |
| 2026-12-20 | Owner | A parse error says "Line {n}" and names the file line | A quoted message with a line break makes lines and rows differ |
| 2026-12-20 | S10a | The line is found with Python's `csv` module | pandas counts rows, not lines, despite what its message says |
| 2026-12-20 | Owner | Export escapes text starting with `=`, `+`, `-`, `@`, tab or carriage return with an apostrophe | 01's rule plus the two characters common advice adds |
| 2026-12-20 | Owner | Uploads are capped at 10 MB | A huge file is refused before parsing |
| 2026-12-20 | S10a | The table's built-in CSV export is switched off | It does not escape formulas, so it broke 01's export rule |
| 2026-12-20 | Owner | 01: "three screens, with batch work and review combined in the inbox" is approved | Built as described, starting in S10a |
| 2026-12-20 | S10b | The Try a Message examples live in `src/triage/examples.py` | A test can check each one's status with the real model |
| 2026-12-20 | S10b | Model Insights reads `results/` only through `triage/insights.py`; a broken file hides its section with a message | No typed numbers, and the rest of the page stays useful |
| 2026-12-20 | S10b | The routing curve leaves out the threshold that routes nothing | It has no wrong-team rate to draw |
| 2026-12-20 | Owner | Inbox title is "Triage Inbox sys" and the customer-data warning is replaced by the owner's credit | The owner's choice for the screen |
| 2026-12-20 | Owner | 01: "the public demo asks users not to upload real customer data" removed | The screen no longer shows that warning |
| 2026-12-20 | Owner | The workbook's Summary page and story are kept and disclosed as not approved; 02: "It also holds a Summary page and a story that are not part of the approved results." | The workbook holds more than the three specified dashboards |
| 2026-12-20 | Owner | 02: publishing to Tableau Public is optional and has not been done | The report uses the file in the repository |
| 2026-12-20 | Owner | 02: the repository layout lists screenshots; a public link is optional | No link exists |
| 2026-12-20 | Owner | 02: the dashboards were built by Claude under the owner's direction | The old sentences could be read as the owner building them |
| 2026-12-20 | Owner | 05: the introduction says Claude built the dashboards under the owner's direction | The sentence said the owner builds them |
| 2026-12-20 | Owner | 05: "After S5" asks the owner to have the dashboards built and to review them | The same reason |
| 2026-12-20 | Owner | 05: "Before S6" needs screenshots; a public link is optional | No link exists or is needed |
| 2026-12-20 | Owner | 05: the Data Analysis demo backup no longer requires a public link | No link exists |
| 2026-12-20 | Owner | `CLAUDE.md`: "reviewing" the Tableau dashboards is left to the owner | The same reason as 05 |
| 2026-12-20 | Owner | S11 is split: S11a (evaluation code, CLINC150 file, no test number), S11b (tag, one run, results, Model Card, README), S11c (optional replication) | Everything that decides a result is merged before the run |
| 2026-12-20 | Owner | Only `main()` of `banking_data.source`, `prepare`, `audit` and `triage.evaluate` may load the raw test split; a test scans `src/` and `app/` | Counts and overlap detection were already allowed by 02 |
| 2026-12-20 | Owner | The sensitivity run (25 overlap rows kept in, thresholds unchanged) runs in the same command at the same frozen commit; its model stays in memory | 01 asks for it; it is part of the one run and never used to choose |
| 2026-12-20 | Owner | CLINC150: all 1,000 `oos_test` messages, not 01's 200; 01's row now says so | A narrower interval and no sampling choice |
| 2026-12-20 | S11a | CLINC150 is saved in `data/external/clinc150/` (CC BY 3.0, commit `828f809`), hash in `CLINC_SHA256` in `evaluate.py`; no download script | Same as the Banking77 files |
| 2026-12-20 | S11a | Shares get 95% Wilson intervals; macro-F1 a percentile bootstrap (1,000 resamples within intents, seed 42); "met" is judged on the point value | Fixed before the run; no new dependency |
| 2026-12-20 | S11a | Rates reuse `thresholds.measure` and `summary` on a test `Scored`; a message-by-message check against `TriageService` stops the run, writing nothing, if they differ | One definition for training and test |
| 2026-12-20 | S11a | Three failure rules: wrong team among auto-routed (10), security auto-routed (all), most confident wrong intent (10) | Fixed before any test message is seen |
| 2026-12-20 | Owner | `analysis/tableau/Banking77_analysis/` is Git-ignored | The clean-tree guard would refuse on the owner's computer |
| 2026-12-20 | Owner | S11b ran `triage.evaluate` once at tag `s11-frozen` (`87a01ff`); `results/test/` is committed unchanged; all seven expectations met | 01 milestone 6: one frozen test run |
| 2026-12-20 | Owner | The README gains four sections (problem and user, workflow, frozen test results, screenshots); other sections only had false sentences fixed | The case study for milestone 6, within the rule not to rewrite documents |
| 2026-12-20 | Owner | CI on Windows and Ubuntu is the fresh-install evidence for milestone 6; no new environment on the owner's computer | CI installs from `requirements.txt` on both systems for every pull request |
| 2026-12-20 | S11b | The S11a test that no results exist became a check that the results are complete and belong to the current fingerprint | The run happened; the check now guards against later changes |
| 2026-12-20 | S11b | Screenshots are taken with headless Chrome driven over its DevTools port by a scratch Node script, outside the repository | Clicks an example with no new dependency |

## Updating this file

Each session updates its own row, the "Next session" lines, the decision log and the "Project summary" section in its pull request. Keep the summary under 25 lines: rewrite "Where we are", add one line to "Per session", and remove any note that is no longer true. Mark a session `Merged` in the pull request itself, because the change only reaches `main` when the owner merges it.
