# Build Plan

Claude Code builds the project in 11 medium-sized sessions. Each session plans first, waits for approval, then builds on its own branch. The Tableau dashboards were built on Windows by Claude under your direction, and you reviewed them.

## How every session runs

1. **Plan.** Claude reads the contract and posts a plan. It writes no code yet.
2. **Discuss.** You review the plan, question it, and ask for changes.
3. **Approve.** You reply "approved" in that session.
4. **Build.** Claude works on one branch, runs the tests and opens a draft pull request.
5. **Review.** You read the code, run it, and answer the session's check question without help.
6. **Merge.** You merge. The next session starts from the updated main branch.

A plan must state the goal, files to add or change, decisions with alternatives, tests, what is left out, and any conflict with the contract.

If you cannot explain a file, ask Claude to explain or simplify it before merging. You will defend this code in front of two instructors.

## Sessions

S1 to S6 complete the Data Analysis project. S7 to S11 complete the NLP product.

| Session | Delivers | Leaves out | Check question for you | Contract milestone |
| --- | --- | --- | --- | --- |
| **S1. Setup and raw data** | Package folders, pinned dependencies, commands added to `CLAUDE.md`, raw files, `SOURCE.md`, hash check, first tests | Audit, cleaning | What happens if a raw file changes silently? | 1, steps 1–2 |
| **S2. Audit and preparation** | Audit summary, prepared data, change log, removed rows, audit notebook | Charts beyond the audit | Why is the test overlap removed first? | 1, steps 3–6 |
| **S3. Mapping and text rules** | Category config, time rules, log-odds, similarity, samples for you to label | Final conclusions | Why is word overlap not meaning? | A2 |
| **S4. Exploration** | Six questions tested; each approved, reworded or dropped | Tableau files, model training | Which finding is weakest, and why? | A3 |
| **S5. Tableau tables** | Exported tables, count checks, dashboard specification | The dashboards themselves | What is one row in each table? | A4 |
| **S6. Data report** | Report, analysis README, Dataset Card | New analysis | Can someone follow it without the NLP app? | A5 |
| **S7. Thin NLP version** | Simple saved pipeline, one-message Streamlit screen | Tuning, styling | What is inside the saved pipeline? | 2 |
| **S8. Experiments** | Five comparisons, final pipeline, results table | Thresholds, test set | Why was this model chosen? | 3 |
| **S9. Decision policy** | Team mapping frozen, security check, unsupported check, thresholds, branch tests | New screens | Why is security checked before the score? | 4 |
| **S10. Full app** | Three screens, CSV upload and download, sample data | New model work | What happens with a broken CSV? | 5 |
| **S11. Frozen test and release** | One test run, replication check, Model Card, README | Any change after the test run | What would be wrong with tuning now? | 6 |

**Your work between sessions**

- **During S3:** label the time-expression samples and review the 16 intents marked Check. Claude must not label them for you.
- **After S5:** have the three dashboards built on Windows from the exported tables, and review them.
- **Before S6:** send the dashboard screenshots, so the report can use them. A public dashboard link is optional.

**Order.** Run one session at a time through S2. After S2 is merged, one analysis session and one NLP session may run together, for example S3 with S7. Never run two sessions that change `banking_data`.

If the Data Analysis deadline is close, finish S1 to S6 first.

## Linux, Windows and the demo

Use Linux to review and run code, and Windows for Tableau and every demo. GitHub is the only bridge between them.

| Work | Where |
| --- | --- |
| Claude sessions | Cloud or Linux, working on the GitHub repository |
| Reviewing and running Python code | Linux |
| Building Tableau dashboards | Windows |
| Showing Tableau or the Streamlit app | Windows |

**Rules for two systems**

- Clone the repository separately on each system. Do not share one folder between them.
- Create a separate virtual environment on each, with the same Python version and pinned dependencies.
- Push before restarting into the other system, and pull after it starts.
- Commit the exported Tableau tables, so Windows needs no Python step before opening Tableau.
- Keep `data/raw/*.csv -text` in `.gitattributes`. Otherwise Git on Windows may change line endings, and the raw file hashes will fail.

**Demo plan**

| Instructor | Show | Backup |
| --- | --- | --- |
| Data Analysis | Tableau workbook on Windows, then the report | A PDF or screenshots; a Tableau Public link is optional |
| NLP | Streamlit app on Windows, then the evaluation results | Screenshots and a short recording |

Rehearse both on Windows at least one day early. Run the app from a fresh clone, and turn off the internet once to see what still works.

## Text for the Claude Project

### Name

```text
Smart Support Triage
```

### What do you want to work on?

```text
Build and document a Banking77 data analysis project and a support-triage NLP app in one GitHub repository, one approved milestone at a time.
```

### Project instructions

```text
This project builds two linked university and portfolio deliverables in one repository:
1. An independent Data Analysis project on Banking77, shown in Tableau.
2. Smart Support Triage, a classical-ML app that suggests a support team and flags uncertain messages for human review.

SOURCE OF TRUTH
- Before planning, read CLAUDE.md, docs/STATUS.md and the docs/contract/ files listed there for your session.
- If a task conflicts with the contract, stop and explain the conflict. Do not change the contract on your own.
- Numbers in the contract are preliminary. If your result differs, report both and find the cause. Never adjust code to match a number.

WORKFLOW
- Work only on the session I name (S1 to S11). Do not start the next one.
- First post a plan: goal, files, decisions with alternatives, tests, what is left out, and conflicts. Write no code until I reply "approved" in the thread.
- Branch from main and open one draft pull request per session. Never merge, force-push or edit main.
- Keep the change small enough for me to review. If it grows too large, propose a split.

DATA RULES
- Never edit files in data/raw.
- Never print, quote or analyse test messages before S11. Counts and automatic overlap detection are allowed.
- Choose models, rules and thresholds with training data only.
- analysis and triage may import banking_data. They must never import each other.
- Do not label samples or approve the category mapping for me.

CODE
- Python, simple and readable, with short docstrings that explain why.
- Cleaning logic lives in src, never in notebooks.
- No LLMs, deep learning, database, API server or new dependency unless I approve it.
- Code must run on Linux and Windows: use pathlib and UTF-8, and no shell-only steps.

BEFORE YOU SAY DONE
- Run the full test suite and paste the summary line.
- Finish with: what changed, files to review in order, commands to run, known limits, and three questions I should be able to answer.
- If something is missing or blocked, say so and stop. Do not guess, mock data or invent results.

LANGUAGE
- Talk to me in plain English. Explain why before how.
- Write code, comments and repository documents in English.
```

### First message to the coordinator

```text
Read CLAUDE.md, docs/STATUS.md, docs/contract/ and the project instructions.

Propose threads and wait for my go-ahead before starting them. Run one thread at a time until S2 is merged, then at most two, and only when they belong to different tracks. Use one thread per session, S1 to S11. Reuse the same thread for fixes to that session.

Start with S1 only. Post its plan in the thread and wait for my approval before writing code.
```

### Before creating the project

- [x] Create a GitHub repository with a README, so the main branch exists.
- [x] Add the tabs of this document as Markdown files in `docs/contract/`.
- [ ] Connect GitHub to Claude and install the Claude GitHub App on that repository.
- [ ] Check each course's rules on using AI tools, and say how they were used.

Setup details are in the [Projects documentation](https://code.claude.com/docs/en/claude-projects).
