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
- **Decision:** keep. Exploration did not revisit it.
- **Trade-off:** each number counts as its own word until then.
- **Rows affected:** none.
- **Effect:** each number stays its own word.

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

## Questions tested

Six questions about the 9,948 prepared training messages. Test messages were not used. The evidence is in [notebooks/03_exploration.ipynb](notebooks/03_exploration.ipynb) and in `outputs/q*.csv`.

### How a question is judged

1. **Defined first:** the rule was committed before the final number.
2. **Manual sample:** labelled matches show the rule finds what it says.
3. **Across intents:** one or two large intents do not carry the pattern.
4. **Settings:** the result survives one reasonable change.
5. **One sentence:** the finding can be stated with its caveat.

The pass rules for checks 3 and 4 are written in `src/analysis/questions.py`. A question is **approved** if every check that applies passes. It is **reworded** if check 4 passes but check 2 was not done, check 3 fails, or the finding disappears without the Check intents. It is **dropped** if check 4 fails or check 2 is below 90%.

### Summary

| Question | Verdict | Checks passed | Weakest point |
| --- | --- | --- | --- |
| Q1 Does style differ by kind of need? (negation) | approved | 5 of 5 | About half of the gap comes from intents named after something not happening |
| Q2 When do people state a time? | approved | 5 of 5 | The manual sample holds only 23 matches of the two kinds used |
| Q3 How concentrated is the vocabulary? | approved | 4 of 4 | Security is close to the 5% limit once common words are removed |
| Q4 Which words set each intent apart? | reworded | 3 of 4 | Fewer than half of the intents have three words of their own |
| Q5 Where does similar wording carry a different intent? | reworded | 4 of 5 | No confirmed reading of the pairs; check 4 passes with nothing to spare |
| Q6 Where do money amounts appear? | reworded | 4 of 5 | The category pattern is mostly one intent |

Differences are in percentage points, with a 95% interval. The interval treats messages as independent. Messages of one intent are alike, so the real uncertainty is larger.

### Q1. Negation (approved)

**Finding:** negation words appear in 47% of Failure or delay messages and 10% of Information & requests messages: 37.0 points (35.0 to 38.9).

**Caveat:** the categories are ours, and some intent names already say that something did not happen. Without those intents, only 9 Failure or delay intents remain and the gap is 17.8 points (15.2 to 20.5).

- Preliminary: 46% and 10%. Here: 46.6% and 9.6%. The first would round to 47%; the preliminary code is not available, so the cause was not found.
- Check 2: 20 of 20 matches correct.
- Check 3: all 23 intents are above the other group's 9.6%. They range from 9.7% to 75%.
- Check 4: without "no" and the forms typed without an apostrophe, the gap is 35.5 points.
- Without the Check intents: 43.4 points.

The other style measures are descriptive and were not tested. Median words: 10 for Failure or delay, 9 for Information & requests. Two or more sentences: 27.2% and 8.1% (preliminary 26% and 8%; the cause of the first gap was not found). Question mark: 57% and 73%.

### Q2. Stated time (approved)

**Finding:** a duration or a moment is stated in 10.1% of Failure or delay messages and 1.3% of Information & requests messages: 8.8 points (7.7 to 9.9).

**Caveat:** this is what people write, not how long they really waited.

- Preliminary: 34% for cheque or cash deposits and 5.5% overall. Here: 30.4% (55 of 181) and 4.6%. The time rules in this project count less than the preliminary ones (207 and 260 messages against 287 and 274). The preliminary code is not available, so the cause was not found.
- Check 2: 50 of 50 matches correct, of which 13 were durations and 10 moments (a message can hold both). 8 of 50 unmatched messages were marked as missed.
- Check 3: 19 of 23 intents are above 1.3%.
- Check 4: counting timing questions ("how long") too, the gap is 12.1 points.
- Without the Check intents: 9.4 points.

### Q3. Vocabulary (approved)

**Finding:** 32 of 2,381 distinct words (1.3%) cover half of all word uses, and the share is under 5% in each of the four categories.

**Caveat:** these are mostly common words such as "i" and "my".

- Preliminary: 31 of 2,341. Splitting words at apostrophes gives 2,341 distinct words, so that rule explains the word count. It gives 32, not 31, and that difference was not explained.
- Check 4: with common words hidden, 65 of 2,346 words (2.8%) cover half. Security is highest at 4.7%.
- Without the Check intents: 33 of 2,190 words.

### Q4. Distinctive words (reworded)

**Finding:** only 35 of 77 intents have three or more top log-odds words that no other intent's top ten holds, so the lists often do not set an intent apart from its neighbours.

**Caveat:** the lists depend on the ranking method, and common words are hidden.

- Preliminary example, `card_arrival`: track, delivery, sent. All three are among its top five words here.
- Check 3: fails, 35 of 77 where 52 were needed.
- Check 4: the raw and standardised rankings share at least 6 of 10 words for 12 of the 13 compared intents (62 of all 77).
- Check 1 is weaker than for Q1: the word lists existed before the pass rules were written.

### Q5. Word-overlap similarity (reworded, not validated)

**Finding:** at a word-overlap similarity of 0.85, 123 messages have a closest message with another intent, and these form 77 message pairs of which no single intent pair holds more than 7.

**Caveat:** this measures shared words, not meaning, and whether these pairs really are different problems is not confirmed.

- The largest intent pair is `get_disposable_virtual_card` with `getting_virtual_card`.
- Preliminary: 128 messages. This project keeps "don't" as one word; splitting apostrophes reproduces the preliminary counts.
- Check 2: not done. Reading the pairs was not confirmed.
- Check 3: passes, the largest intent pair holds 7 of 77.
- Check 4: passes at the minimum. Three of the top five intent pairs stay at 0.80, and three at 0.90. At 0.90 there are only 20 pairs.
- At 0.80 and 0.90 there are 259 and 35 such messages.
- Check 1 is weaker than for Q1: the word-overlap similarity counts existed before the pass rules were written.

### Q6. Money amounts (reworded)

**Finding:** messages rarely show an amount of money, and most that do belong to one intent: 82 of 136 are in `extra_charge_on_statement`, which is 49% of that intent.

**Caveat:** this probably reflects how the messages were collected.

- Preliminary: 77 of 129. Here: 82 of 136. The preliminary code is not available, so the cause was not found.
- Check 2: 20 of 20 matches correct.
- Check 3: fails. Fees & amounts messages show an amount more often than other messages (6.7% against 0.2%), but only 3 of its 12 intents are above 0.2%. So this is not reported as a pattern of the category.
- Check 4: passes, but it tests little: dropping bare decimals such as "12.50" changes 2 messages. Neither of them is in the manual sample, so that part of the rule was never checked.

### The weakest finding

**Q6** is the weakest. Its category comparison looks large and has a tiny p-value, yet the typical Fees & amounts intent has no amount at all. One intent holds two thirds of the category's messages with an amount (82 of 123). Its settings check could hardly fail, and its manual sample checks only what the rule finds, not what it misses.

### Limits that apply to all six

- Counts per intent reflect how the dataset was built. They are not customer demand.
- The category mapping is ours. The 16 intents marked Check were read on 10 messages each; the 61 others were not read again.
- The time and mapping labels were drafted by a tool, then reviewed and corrected by the owner. The negation and money samples (20 messages each) were labelled by the owner alone.

