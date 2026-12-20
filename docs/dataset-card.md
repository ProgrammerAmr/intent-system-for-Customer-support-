# Dataset Card: Banking77, as used in this project

## Source and licence

- **Dataset:** Banking77, published by PolyAI in [task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets), folder `banking_data/`.
- **Licence:** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
- **Citation:** Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., and Vulić, I. (2020). Efficient Intent Detection with Dual Sentence Encoders. *Proceedings of the 2nd Workshop on NLP for Conversational AI*. <https://arxiv.org/abs/2003.04807>
- **Exact version:** the commit, download date and file hashes are in [SOURCE.md](../data/raw/SOURCE.md).

## Content and size

Short English banking messages. Each has one intent label: what the writer wants.

| Item | Value |
| --- | --- |
| Raw training messages | 10,003 |
| Raw test messages | 3,080 |
| Intents | 77, the same names in both files |
| Training messages per intent (raw) | 35 to 187 |
| Test messages per intent | 40 each |
| Words per training message (raw) | 2 to 79 |
| Prepared training messages | 9,948 |

## What preparation removed

55 training rows, for three reasons. The test file is unchanged, and no label was changed.

| Reason | Rows |
| --- | --: |
| The row matches a test message | 25 |
| Two copies of one message have different labels (both removed) | 2 |
| A repeat of a kept message | 28 |

Every step is in the [change log](../data/prepared/change_log.csv), every removed row in [removed_rows.csv](../data/prepared/removed_rows.csv), and the reasons in the [report](../analysis/report.md#data-audit-and-preparation).

## Columns of the prepared file

File: [train_prepared.csv](../data/prepared/train_prepared.csv), one row per message.

| Column | Meaning |
| --- | --- |
| `message_id` | Position in the raw file, such as `train-00001`; it stays the same when rows are removed |
| `text_raw` | The message, unchanged |
| `text_display` | Extra spaces and line breaks turned into one space |
| `text_analysis` | Lowercase, no punctuation (apostrophes inside words stay), currency symbols written as words |
| `intent` | The label |

## Known risks

- **Unknown origin.** The [paper](https://arxiv.org/pdf/2003.04807) and the [publisher's dataset card](https://huggingface.co/datasets/PolyAI/banking77) do not appear to say whether the messages came from real customers.
- **Possible label errors.** [One study](https://aclanthology.org/2022.insights-1.19/) flagged about 14% of training labels. This project did not correct any.
- **Equal class sizes in the test set.** Real traffic would not be equal, so shares measured on the test set may differ in real use.
- **Counts reflect how the dataset was built.** They are not customer demand.
- **No context.** There are no dates, customers, amounts as data or satisfaction scores.

## Test data policy

- All exploration uses prepared training messages. Test messages stay unread until the model is frozen.
- Before that, only counts, class counts, length totals and automatic overlap detection are allowed on test data.
- After the frozen test run, the same analysis code may run on test data, unchanged. Nothing may be tuned because of the result.

The full policy is in the [Data Analysis Track](contract/02-data-analysis-track.md#training-and-test-data-policy). One small breach is recorded in the [report's limits](../analysis/report.md#limits).

## Uses

**Intended**

- Learning and teaching data analysis and intent classification.
- Building and comparing prototypes on a public benchmark.

**Not intended**

- Measuring customer demand or ranking a bank's "top issues".
- Claiming how a system would perform on a real bank's messages.
- Fraud detection, or deciding about any real customer without a person.
