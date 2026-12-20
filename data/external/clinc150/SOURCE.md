# CLINC150 out-of-scope test messages

Used only to test how the app treats requests that fit no intent. **Never used
for training, and never edit this file.** It is checked by its SHA-256 in
`src/triage/evaluate.py` (`CLINC_SHA256`); a test keeps the two equal.

| Item | Value |
| --- | --- |
| Repository | https://github.com/clinc/oos-eval |
| File | `data/data_full.json`, key `oos_test` |
| Commit | `828f8093932c8fe6ca7936c3d2e52903b1c523de` (2021-06-01, the latest) |
| Upstream file's Git blob | `7a7b26c5f2dfbbf213f3e67d2dd0727e1af545aa` (2,495,390 bytes) |
| Licence | [CC BY 3.0 Unported](https://creativecommons.org/licenses/by/3.0/), the repository's `LICENSE` file. GitHub's licence field shows "NOASSERTION" because it does not recognise the file |
| Downloaded | 2026-12-20 |

## File

| File | Rows | SHA-256 |
| --- | --: | --- |
| `oos_test.csv` | 1,000 | `b9c3a71d3ccfbed2feedac10ed838567ba6d232b839dc2a69b32ca0c7d17d777` |

One column, `text`. UTF-8, LF line endings; `.gitattributes` stops Git from
converting them.

**Changes from the original (as CC BY asks):** only the 1,000 `oos_test`
messages are kept, without their label (every one is `oos`), and they are
converted from JSON to CSV. The text is unchanged. No other CLINC150 data is in
this repository.

## How it was made

`data_full.json` was fetched once into an empty folder outside the repository:

```text
https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json
```

`git hash-object data_full.json` gave the blob above, so it is the file at that
commit. Then, from the repository root (only counts were printed, never a
message):

```text
<python> -I -c "import csv, json, sys; rows = json.load(open(sys.argv[1], encoding='utf-8'))['oos_test']; f = open(sys.argv[2], 'w', encoding='utf-8', newline=''); w = csv.writer(f, lineterminator='\n'); w.writerow(['text']); w.writerows([[text] for text, _ in rows]); f.close(); print(len(rows))" <folder>/data_full.json data/external/clinc150/oos_test.csv
```

## Citation

Larson, S., Mahendran, A., Peper, J. J., Clarke, C., Lee, A., Hill, P.,
Kummerfeld, J. K., Leach, K., Laurenzano, M. A., Tang, L., and Mars, J. (2019).
An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction. In
*Proceedings of EMNLP-IJCNLP 2019*. https://aclanthology.org/D19-1131/
