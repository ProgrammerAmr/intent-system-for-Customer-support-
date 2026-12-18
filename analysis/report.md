# How people phrase banking requests

## Data audit and preparation

The raw training file has 10,003 messages and 77 intents. The preparation removes 55 rows and keeps 9,948. No label is changed, and the raw files are never edited.

The evidence is in [notebooks/01_audit.ipynb](notebooks/01_audit.ipynb). The counts are in `data/prepared/audit_summary.json`. All counts below are for the raw training file unless they say otherwise.

### Checks that needed no action

| Check | Result |
| --- | --- |
| Missing text or label | 0 in training, 0 in test |
| Intents | 77 in training and in test, same names |
| A letter repeated three or more times | 0 messages |

### Imbalance between intents

- **Evidence:** intents have 35 to 187 training messages. Each intent has 40 test messages.
- **Options:** keep; drop rows from large intents; copy rows in small intents.
- **Decision:** keep.
- **Trade-off:** large intents weigh more in any overall count, so results must also be read per intent.
- **Rows affected:** none.
- **Effect:** the counts describe how the dataset was built. They are not customer demand.

### Message length

- **Evidence:** 2 to 79 words. The shortest are real requests in two words. The longest reads like a reply from support, not a customer question.
- **Options:** keep all; remove very long or very short messages.
- **Decision:** keep all. The longest one is listed for discussion only.
- **Trade-off:** a few unusual messages stay in the data.
- **Rows affected:** none.
- **Effect:** none.

### Extra whitespace and line breaks

- **Evidence:** 9 messages start or end with whitespace, and in all of them it is a line break. 454 messages contain a double space. 10 messages contain a line break.
- **Options:** keep the text as it is; collapse only double spaces; turn every run of whitespace into one space.
- **Decision:** `text_display` turns every run of whitespace, including line breaks and non-breaking spaces, into one space. `text_raw` is unchanged.
- **Trade-off:** `text_display` loses the one line break inside a message.
- **Rows affected:** 466 messages differ between `text_raw` and `text_display`.
- **Effect:** one message per line in tables and in Tableau.

### Non-ASCII characters and currency

- **Evidence:** 52 messages contain a non-ASCII character: £, €, a non-breaking space or "…". The dollar sign is ASCII, so this count misses it. It appears in 65 messages, £ in 28 and € in 21.
- **Options:** drop the symbols; write them as words; write them as codes such as GBP.
- **Decision:** write £, € and $ as "pound", "euro" and "dollar", before punctuation is removed.
- **Trade-off:** a typed word "pound" and the symbol £ become the same.
- **Rows affected:** the messages with a currency symbol, in the matching key and `text_analysis`.
- **Effect:** amounts in different currencies stay different. Without currency words, two more pairs would count as repeats and the prepared set would have 9,946 rows.

### Digits

- **Evidence:** 212 messages contain a digit.
- **Options:** keep; replace with a placeholder; remove.
- **Decision:** keep. This is decided again after exploration.
- **Trade-off:** each number counts as its own word until then.
- **Rows affected:** none.
- **Effect:** none yet.

### The matching key

Two messages count as the same when their keys are equal. The key is the lowercase text, with currency written as words, every other character that is not a letter or digit turned into a space, and repeated spaces collapsed.

Punctuation becomes a space, not nothing. Deleting it would turn "top-up" into "topup", which no longer equals "top up", and many repeats would be missed.

The key finds repeats of wording only. Two messages that mean the same in different words both stay.

### Training rows that match a test message

- **Evidence:** 25 training rows have the same key as a test message.
- **Options:** keep them; remove them from training; remove them from test.
- **Decision:** remove them from training. The test set stays as published.
- **Trade-off:** 25 fewer training examples.
- **Rows affected:** 25.
- **Effect:** the test score cannot be raised by exact matches of messages the model has already seen. In `removed_rows.csv` these rows have no text, because the text is a copy of a test message; `message_id` leads back to the raw file.

### Repeated messages with conflicting labels

- **Evidence:** one pair, "Has my top up gone through?", is labelled both `pending_top_up` and `top_up_reverted`.
- **Options:** keep both; pick one label; remove both.
- **Decision:** remove both. Neither label can be shown to be right.
- **Trade-off:** one real message is lost.
- **Rows affected:** 2.
- **Effect:** the model is not trained on two answers for one message.

### Other repeated messages

- **Evidence:** 28 more pairs, each with one label. No pair is an exact copy; they differ in hyphens, punctuation, capital letters or spaces.
- **Options:** keep both copies; keep the first.
- **Decision:** keep the copy with the lower `message_id`.
- **Trade-off:** small differences in writing, such as "top-up" and "top up", lose one of their two examples.
- **Rows affected:** 28.
- **Effect:** a repeated message cannot sit in both a training fold and a validation fold.

### Order of the steps

| Step | Action | Rows removed | Rows left |
| --: | --- | --: | --: |
| 0 | Load raw training data | 0 | 10,003 |
| 1 | Remove rows that match a test message | 25 | 9,978 |
| 2 | Remove both copies of a pair with conflicting labels | 2 | 9,976 |
| 3 | Keep the first copy of each remaining pair | 28 | 9,948 |

The test overlap goes first because it is the leakage risk, and each such row is then recorded with that reason. If a matching row were first removed as a repeat, the log would hide that it also matched the test set. In this data no row is both, so moving step 1 would not change any count.

Steps 2 and 3 cannot be swapped. Keeping the first copy first would leave one row of the conflicting pair in the data.

### Limits

- Only exact key matches are found. Near-repeats may remain, within training and between training and test; this was not measured.
- Labels are not checked beyond the conflicting pair.
- While the audit was planned, the punctuation characters that appear only in the test file were listed once. That is more than the test data policy allows. No message was shown, and no rule was chosen from it.
