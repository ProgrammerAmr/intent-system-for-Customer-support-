# Working in this repository

Two linked deliverables share one prepared dataset, Banking77:

1. **Data Analysis project:** an independent university analysis, shown in Tableau.
2. **Smart Support Triage:** a classical-ML app that suggests a support team and flags uncertain messages for a person.

## Start here

1. Read [docs/STATUS.md](docs/STATUS.md) for the next session and the files it needs.
2. Read those files in [docs/contract/](docs/contract/README.md).
3. Post a plan and wait. Write no code until the owner replies "approved".

Work on one session only. If the task conflicts with the contract, explain the conflict and stop.

## Plan format

- Goal, in one or two sentences
- Files to add or change, and what each is for
- Decisions, each with the alternative and the trade-off
- Tests
- What is left out
- Conflicts with the contract, or open questions

## Data rules

- Never edit files in `data/raw/`. Never type generated files by hand.
- Before S11, never print, quote or analyse test messages. Counts and automatic overlap detection are allowed.
- Choose models, rules and thresholds with training data only. Use the test set once, in S11.
- Fit anything that learns from text, such as TF-IDF, inside cross-validation folds.
- Never change code to match a preliminary number. Report both numbers and find the cause.
- Message counts per intent reflect how the dataset was built. Never call them customer demand.

## Code rules

- `analysis` and `triage` may import `banking_data`. They never import each other.
- Python packages live in `src/`. The top-level `analysis/` folder holds notebooks, the report and Tableau files; do not add `__init__.py` to it.
- Cleaning logic lives in `src/banking_data`, never in notebooks.
- Everything runs on Linux and Windows: use `pathlib`, UTF-8 and Python commands, not shell scripts.
- Prefer simple code the owner can explain. Docstrings say why, not only what.
- Ask before adding a dependency. No LLMs, deep learning, database or API server.

## Python environment

- Use the project's existing virtual environment. It lives outside the repository, and its path differs on each computer.
- On the owner's computer, the path is in `CLAUDE.local.md`, which Git ignores. If that file is missing on a local computer, ask for the path. Do not create another environment there.
- Call that environment's Python by its full path, because activation does not carry over between commands: `<venv>/bin/python -m pip install ...` on Linux, `<venv>\Scripts\python.exe -m pip install ...` on Windows.
- Never install into the system Python, and never use `sudo pip` or `--break-system-packages`.
- In a cloud session, create a temporary environment outside the repository.
- Add every approved dependency to the project's pinned dependency file in the same change.
- Never write a personal path into a committed file.

## Git

- Branch from `main`, named `s1-setup`, `s2-audit` and so on.
- One draft pull request per session. Never merge, force-push or commit to `main`.
- Keep the change reviewable. If it grows too large, propose a split.

## Before saying done

1. Run all tests and paste the summary line.
2. Until S5 is merged: push the branch, then confirm that the GitHub Actions "tests" check passed on both Windows and Ubuntu for the pull request, and paste the result. If it fails on Windows, fix the cause before saying done. If you cannot read the check, say so and ask the owner to look at the pull request page. From S6 on, this step is optional.
3. Update `README.md` and every other document your change makes false, in the same pull request. Fix the false sentence only; do not rewrite the document.
4. Update `docs/STATUS.md`: your session's row, the "Next session" lines, the decision log, and the "Project summary" section. Edit the summary in place so it stays short: rewrite "Where we are", add one line to "Per session", and remove any note that is no longer true.
5. Report: what changed, files to review in order, commands to run, known limits.
6. End your report with a handover for the next session, so it starts with full context:
   - "Where the project is now": a short summary of the latest state of the project.
   - "Problems met": every problem you ran into, conflict with the contract or risk, even if it is small or you already handled it. Write "none" if there were none.
   - Add a one-line note in the "Things a new session must know" part of the `docs/STATUS.md` summary for each problem a later session must know about.

Do not end any reply with questions for the owner. Ask a question only when the work is blocked or a decision is needed before you can continue, and then ask it at the start of the reply, not at the end.

If something is missing or blocked, say exactly what and stop. Do not guess, mock data or invent results.

## Left to the owner

Labelling samples, approving the category mapping, reviewing the Tableau dashboards, and merging.

## Language

Talk to the owner in plain English. Write code, comments, commits and documents in English. Keep replies short and clear, and explain technical terms briefly. Do not add Egyptian Arabic.

## Commands

Run these from the repository root. `<python>` is the virtual environment's Python:
`<venv>/bin/python` on Linux, `<venv>\Scripts\python.exe` on Windows.

Create the environment once, only if this computer has none (Python 3.12):

- Linux: `python3.12 -m venv <venv>`
- Windows: `py -3.12 -m venv <venv>`

Set up, the same on both systems:

```text
<python> -m pip install -r requirements.txt
<python> -m pip install -e . --no-deps
```

Check the raw files and run the tests:

```text
<python> -m banking_data.source
<python> -m pytest
```

The same tests run automatically on GitHub for every pull request, on Windows and Ubuntu.

Audit the raw files and rebuild the prepared data in `data/prepared/`. Commit the
rebuilt files whenever the code that makes them changes:

```text
<python> -m banking_data.audit
<python> -m banking_data.prepare
```

Rebuild `analysis/outputs/`, the Tableau tables in `analysis/tableau/` and the
samples in `analysis/samples/`, and show the labelling progress. Never write into `analysis/labels/`:

```text
<python> -m analysis.build
```

Rerun a notebook after `banking_data` or `analysis` changes (change the file name
for `02_mapping_and_rules.ipynb` or `03_exploration.ipynb`). No test checks that its outputs are current:

```text
<python> -c "import nbformat; from nbclient import NotebookClient as C; p='analysis/notebooks/01_audit.ipynb'; nb=nbformat.read(p, 4); C(nb, record_timing=False).execute(); nbformat.write(nb, p)"
```

Train the model (about 20 seconds on 12 cores, longer on a small laptop). It writes `models/`, which Git
ignores, so run this once after cloning and again when the prepared data or the
scikit-learn version changes. Then start the app:

```text
<python> -m triage.train
<python> -m streamlit run app/streamlit_app.py
```

Choose the decision thresholds again (about 10 seconds on 12 cores) after a change
to `src/triage/policy.toml`, `teams.csv`, the model settings or the prepared data.
It rewrites the threshold files in `results/`; commit them. The model is not retrained:

```text
<python> -m triage.thresholds
```

Rerun the experiments, which rewrite `results/experiments.csv` (about 7 minutes on
12 cores, perhaps 20 to 30 on a 4-core laptop). They need the WordNet data once, in
NLTK's own folder outside the repository; tests and the app never need it:

```text
<python> -c "import nltk; nltk.download('wordnet')"
<python> -m triage.experiments
```

If the chosen settings change, update `FINAL_SETTINGS` in `src/triage/train.py`; a
test fails until they agree.

After an approved dependency change, rebuild the pins and save the output to
`requirements.txt` as UTF-8:

```text
<python> -m pip freeze --exclude-editable
```
