# Milestone 1: Data Audit

This milestone turns the raw files into a prepared training set that anyone can rebuild, with a record of every change. It has two parts: the audit only observes, and the preparation changes rows. Nothing is written yet; this is the plan to build and review one step at a time.

All expected numbers are **preliminary**. If a script gives a different number, stop and find out why before accepting either one.

## Work order

Each step ends with a short review. Do not start the next step until you can answer its question without looking at the code.

1. **Set up the project.** Create the folders, the virtual environment and pinned dependencies. *Why does the project need fixed versions?*
2. **Store and verify the raw data.** Save both files unchanged and record source, licence, commit and SHA-256 hash. *What would happen if the source file changed silently?*
3. **Audit.** Run the checks below without changing anything. *Why separate looking from changing?*
4. **Review findings.** Read the affected training rows and decide what to do about each issue. *Which problem is real, and which is only unusual?*
5. **Prepare.** Apply the approved row decisions in a fixed order. *Why can order change the counts?*
6. **Test and write up.** Add the tests and complete the audit section of the report. *Could someone else get the same file?*

## Files and scripts

| File | Responsibility |
| --- | --- |
| `data/raw/train.csv`, `data/raw/test.csv` | Original files, never edited |
| `data/raw/SOURCE.md` | Link, commit, licence, download date, hashes |
| `src/banking_data/source.py` | Load raw files; stop if a hash or column is wrong |
| `src/banking_data/text.py` | Build `text_display`, `text_analysis` and the matching key |
| `src/banking_data/audit.py` | Run the checks and save a summary |
| `src/banking_data/prepare.py` | Apply row decisions; write the prepared data and logs |
| `analysis/notebooks/01_audit.ipynb` | Show the evidence and explain each decision |
| `tests/test_banking_data.py` | Protect the rules listed below |

```text
python -m banking_data.audit
python -m banking_data.prepare
pytest tests/test_banking_data.py
```

**Raw file hashes**

| File | Rows | SHA-256 |
| --- | --: | --- |
| `train.csv` | 10,003 | `b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b` |
| `test.csv` | 3,080 | `d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d` |

## Audit checks

Text checks run on training messages. For test data, the script reports counts only and never prints a message.

| Check | Expected | Proposed decision |
| --- | --: | --- |
| Missing text or label | 0 | None needed |
| Intents in training and test | 77 and 77, same names | None needed |
| Training messages per intent | 35 to 187 | Keep; report the imbalance |
| Test messages per intent | 40 each | Keep |
| Message length in words | 2 to 79 | Keep; read the shortest and longest |
| Spaces at the start or end | 9 | Fix in `text_display` |
| Repeated spaces inside | 454 | Fix in `text_display` |
| Non-ASCII characters | 52, mostly £ and € | Write currency as a word in `text_analysis` |
| Messages with digits | 212 | Keep for now; decide after exploration |
| A letter repeated three or more times | 0 | Skip this cleaning technique |
| Training rows matching a test message | 25 | Remove from training |
| Repeated pairs left in training | 29 | See the next section |

### The matching key

Two messages count as the same when their matching keys are equal. The key is lowercase, with currency symbols written as words, then punctuation and extra spaces removed.

Currency must be handled first. A simpler key that dropped symbols treated "an extra £1 charge" and "an extra €1 charge" as repeats and would have removed two valid messages.

## Preparation steps

The order is fixed. Overlap with the test set is removed first, because it is the leakage risk.

| Step | Action | Rows removed | Rows left |
| --: | --- | --: | --: |
| 0 | Load raw training data | 0 | 10,003 |
| 1 | Remove rows that match a test message | 25 | 9,978 |
| 2 | Remove both copies of a pair with conflicting labels | 2 | 9,976 |
| 3 | Keep the first copy of each remaining pair | 28 | **9,948** |

The conflicting pair is "Has my top up gone through?", labelled both `pending_top_up` and `top_up_reverted`. Neither label can be shown to be right, so both rows go.

Labels are never corrected in this milestone. Suspicious labels are listed for discussion only.

## Expected outputs

| Output | One row is | Contents |
| --- | --- | --- |
| `data/prepared/train_prepared.csv` | One message | `message_id`, `text_raw`, `text_display`, `text_analysis`, `intent` |
| `data/prepared/change_log.csv` | One step | Step, problem, decision, rows before, removed and after |
| `data/prepared/removed_rows.csv` | One removed row | `message_id`, text, intent, step, matched row |
| `data/prepared/audit_summary.json` | One run | Every check result, file hashes, run date |
| Audit section in `analysis/report.md` | Not a table | Each problem as: evidence, options, decision, trade-off, rows affected, effect |

`message_id` comes from the original row position, for example `train-00001`. It stays the same when rows are removed, so any result can be traced back to the raw file.

## Tests

- Loading stops when a raw file has the wrong hash.
- Rows before minus rows removed equals rows after, at every step.
- No prepared key appears in the test set or appears twice.
- All 77 intents remain, and every `message_id` is unique.
- The key treats "top-up" and "top up" as equal, and £1 and €1 as different.
- Running the preparation twice gives identical data files.
- Audit output contains no test message text.

## Done when

- [ ] One command rebuilds the prepared data from the raw files.
- [ ] All tests pass.
- [ ] Every removed row has a recorded reason.
- [ ] The audit section explains each decision and its trade-off.
- [ ] You can explain the matching key, the step order and the leakage risk without notes.
