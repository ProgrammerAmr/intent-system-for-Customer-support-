# Status

Read this first in every session. It shows what is finished, what comes next, and which files to read.

**Next session:** S2. Audit and preparation
**State:** waiting for its plan. S1 added the package folders, the raw files and the loader.

## Project summary

**Where we are**
- The repo has the contract, the working rules and the virtual environment setup notes.
- S1 added the package folders, the raw Banking77 files and a hash-checked loader, with tests.
- Raw data: 10,003 train rows and 3,080 test rows, each with 77 intents.
- No audit, mapping, model or app exists yet.

**Per session**
- Setup: contract, `CLAUDE.md` working rules, venv notes (`docs/contract/`, `CLAUDE.md`).
- S1 Setup and raw data: loader `src/banking_data/source.py`, raw files `data/raw/train.csv` and `test.csv`, provenance `data/raw/SOURCE.md`, tests in `tests/`.

**Things a new session must know**
- Raw columns are only `text` and `category`. Values are read as strings and nothing becomes NaN (`load_raw` in `source.py`).
- Expected SHA-256 hashes live in `EXPECTED_SHA256` in `source.py`. `data/raw/SOURCE.md` repeats them, and a test fails if they differ.
- Raw CSV files use CRLF line endings. `.gitattributes` keeps them unchanged.
- Check the raw files with `<venv>/bin/python -m banking_data.source`. It prints counts only.
- Python is 3.12. Only `requirements.txt` holds versions (pandas 3.1.2, pytest 9.2.0).

## Sessions

States: `Not started`, `Planning`, `Approved`, `In review`, `Merged`.

| Session | State | Needs | Read before planning (in `docs/contract/`) |
| --- | --- | --- | --- |
| S1. Setup and raw data | Merged | Nothing | 04: work order steps 1-2, files, hashes, tests; 02: packages and repository; 05 |
| S2. Audit and preparation | Not started | S1 merged | 04: all; 02: versions of the text, test data policy |
| S3. Mapping and text rules | Not started | S2 merged | 03: all; 02: methods and definitions, decisions |
| S4. Exploration | Not started | S3 merged, owner's labels done | 02: questions, methods, test data policy |
| S5. Tableau tables | Not started | S4 merged | 02: Tableau workbook |
| S6. Data report | Not started | S5 merged, dashboards built by the owner | 02: all; 04: expected outputs |
| S7. Thin NLP version | Not started | S2 merged | 01: inputs and outputs, data and ML plan, architecture |
| S8. Experiments | Not started | S7 merged | 01: data and ML plan, evaluation |
| S9. Decision policy | Not started | S8 merged | 01: teams, decision policy, evaluation |
| S10. Full app | Not started | S9 merged | 01: inputs and outputs, screens, decision policy |
| S11. Frozen test and release | Not started | S1 to S10 merged | 01: evaluation, limitations; 02: test data policy |

What each session delivers and leaves out is in [05-build-plan.md](contract/05-build-plan.md).

**Parallel work:** one session at a time until S2 is merged. After that, at most two, one from S3-S6 and one from S7-S10. Never run two sessions that change `banking_data`.

## Waiting on the owner

- [ ] Data Analysis submission deadline
- [ ] NLP submission deadline
- [ ] NLP instructor allows NLTK and scikit-learn
- [ ] Both instructors know the courses share a dataset and repository
- [ ] Each course's policy on AI coding tools

None of these blocks planning S1.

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

## Updating this file

Each session updates its own row, the "Next session" lines, the decision log and the "Project summary" section in its pull request. Keep the summary under 25 lines: rewrite "Where we are", add one line to "Per session", and remove any note that is no longer true. Mark a session `Merged` in the pull request itself, because the change only reaches `main` when the owner merges it.
