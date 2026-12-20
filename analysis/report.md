# How people phrase banking requests

This report asks: **how do people phrase banking requests, and where does similar wording hide a different problem?**

- **Data:** [Banking77](../docs/dataset-card.md), short English banking messages, each labelled with one of 77 intents (an intent is what the writer wants).
- **What was analysed:** training messages only, 9,948 after preparation.
- **What Banking77 cannot show:** it has no dates, no customers, no money amounts as data and no satisfaction scores. The number of messages per intent reflects how the dataset was built. It is not customer demand.

You can read this report on its own. It does not depend on the support triage app in the same repository.

## Methods in brief

| Method | What it does | Settings used | Code |
| --- | --- | --- | --- |
| Categories | Groups the 77 intents into Information & requests, Failure or delay, Fees & amounts, and Security | [The mapping and the reason for each intent](../docs/contract/03-category-mapping.md) | [categories.csv](../src/analysis/categories.csv) |
| Time rules | Finds a stated duration ("3 days"), a time point ("yesterday") or a timing question ("how long") | Fixed word patterns. "Stated time" means a duration or a time point | [time_rules.py](../src/analysis/time_rules.py) |
| Log-odds | Finds words that are more common inside one intent than in all the others | A word counts once per message; at least 10 messages overall and 5 in the intent; smoothing 0.5; ranked by log-odds divided by its standard error; common words hidden in the shown lists | [log_odds.py](../src/analysis/log_odds.py) |
| Word-overlap similarity | Measures how much wording two messages share, from 0 to 1. It does not measure meaning | TF-IDF (rarer words weigh more) on single words, fitted on the 9,948 messages; cosine similarity; each message's closest message; main threshold 0.85, also 0.80 and 0.90 | [similarity.py](../src/analysis/similarity.py) |

The exact definition of each question is in [questions.py](../src/analysis/questions.py). The results are in the notebooks [02](notebooks/02_mapping_and_rules.ipynb) and [03](notebooks/03_exploration.ipynb).

## How the evidence was made

| Evidence | Size | Who made it |
| --- | --- | --- |
| Time labels | 50 messages the rules matched and 50 they did not | Drafted by a tool, then reviewed and corrected by the owner |
| Mapping labels | 10 messages for each of the 16 intents marked Check | Drafted by a tool, then reviewed and corrected by the owner |
| Negation labels | 20 matched messages | The owner alone |
| Money labels | 20 matched messages | The owner alone |

- The other 61 intents, marked Draft, were not read again.
- The label files are in [labels/](labels/README.md).
- The analysis code was written with Claude Code and reviewed by the owner.
- The three Tableau dashboards were built by Claude (computer use on the owner's computer) under the owner's direction, from [this specification](tableau/README.md), and reviewed by the owner.

### Time rules result

- **Matches:** 50 of 50 were correct.
- **Misses:** 8 of 50 unmatched messages were marked as missed. Most of them are outside the three kinds, for example a request for faster delivery with no time stated.
- **A real gap:** `train-01045` asks "when can I expect" to get a card. The timing-question rule looks for "how long", "how soon" and "when will", so it misses this wording. The rule was not changed afterwards.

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

## Dashboards

The workbook is [tableau/Banking77_analysis.twbx](tableau/Banking77_analysis.twbx). It opens in the free Tableau Public app. It is not published online. Tableau only filters, counts and divides; Python calculates the values ([specification](tableau/README.md)).

**The workbook also holds a Summary page and a four-point story, "Banking77 Story". They are not part of the approved results.**

- One story caption is false: it says "failure messages use negation words most often". Security messages use them more often (57.8% against 46.6% for Failure or delay).
- The Summary page leaves out caveats, among them the ones on intent names (Q1), on waiting time (Q2) and on how money messages were collected (Q6).
- The Summary page words the Q4 finding more strongly than this report does, and never says that Q5 is "not validated".

Where they differ from this report, this report is right.

### How People Write

![How People Write dashboard](tableau/screenshots/how-people-write.jpg)

- **Answers:** how often do Failure or delay messages use a negation word (Q1) and state a time (Q2), compared with Information & requests? How few words cover half of all word uses (Q3)? What did preparation remove?
- **Caveat for [Q1](#q1-negation-approved) (approved):** the categories are ours, and some intent names already say that something did not happen. Without those intents, only 9 Failure or delay intents remain and the gap is 17.8 points (15.2 to 20.5).
- **Caveat for [Q2](#q2-stated-time-approved) (approved):** this is what people write, not how long they really waited.
- **Caveat for [Q3](#q3-vocabulary-approved) (approved):** these are mostly common words such as "i" and "my".

### Intent Explorer

![Intent Explorer dashboard](tableau/screenshots/intent-explorer.png)

- **Answers:** which intents are in a category, which words are over-represented in one intent (Q4), what its messages say, and which intents show an amount of money (Q6).
- **In this screenshot:** no intent is selected, so the word and message views are empty; they fill when you select one. The money view is also scrolled past `extra_charge_on_statement`, so the largest bar in the picture is not the largest in the data.
- **Caveat for [Q4](#q4-distinctive-words-reworded) (reworded):** the lists depend on the ranking method, and common words are hidden.
- **Caveat for [Q6](#q6-money-amounts-reworded) (reworded):** this probably reflects how the messages were collected.
- The money view is by intent only, because the pattern does not hold across the Fees & amounts category.

### Where Wording Overlaps

![Where Wording Overlaps dashboard](tableau/screenshots/where-wording-overlaps.png)

- **Answers:** which intent pairs share wording, what the two messages of each pair say, and how many pairs reach the chosen threshold (Q5).
- **Caveat for [Q5](#q5-word-overlap-similarity-reworded-not-validated) (reworded, not validated):** this measures shared words, not meaning, and whether these pairs really are different problems is not confirmed.

## What each finding influenced

Each finding has one label:

- **Understand:** it explains the dataset only.
- **Decide:** it informed a preprocessing or model decision.
- **Transform:** it changed the prepared data.

| Finding | Label | Why |
| --- | --- | --- |
| Imbalance between intents | Understand | Every row was kept |
| Message length | Understand | Every row was kept |
| Extra whitespace and line breaks | Transform | `text_display` in the prepared data was changed |
| Currency symbols | Transform | They are written as words in `text_analysis` and the matching key |
| Digits | Decide | The digit count led to the digits check in the model experiments ([decision log](../docs/STATUS.md#decision-log)) |
| Training rows that match a test message | Transform | 25 rows removed |
| Repeats with conflicting labels | Transform | 2 rows removed |
| Other repeats | Transform | 28 rows removed |
| Negation (Q1) | Understand | No preprocessing or model decision came from it |
| Stated time (Q2) | Understand | No preprocessing or model decision came from it |
| Vocabulary (Q3) | Understand | It added a Tableau table, not a model or preprocessing change |
| Distinctive words (Q4) | Understand | No preprocessing or model decision came from it |
| Word-overlap similarity (Q5) | Understand | No preprocessing or model decision came from it |
| Money amounts (Q6) | Understand | No preprocessing or model decision came from it |

## Preliminary and project numbers

The [plan for this track](../docs/contract/02-data-analysis-track.md) holds preliminary numbers from exploratory code that is not in the repository. These are the ones this project calculated and did not reproduce. No rule was changed to match them. The two example pair scores (0.82 and 0.90) and the "9% to 51%" range there were not recalculated.

| Measure | Preliminary | Project | Cause |
| --- | --: | --: | --- |
| Negation, Failure or delay | 46% | 46.6% | Cause not found |
| Two or more sentences, Failure or delay | 26% | 27.2% | Cause not found |
| Two or more sentences, Fees & amounts | 19% | 19.8% | Cause not found |
| Stated durations (messages) | 287 | 207 | Cause not found |
| Time points (messages) | 274 | 260 | Cause not found |
| Timing questions (messages) | 439 | 388 | Cause not found |
| Stated time, cheque or cash deposits | 34% | 30.4% | Cause not found |
| Stated time, all messages | 5.5% | 4.6% | Cause not found |
| Words covering half of all uses | 31 of 2,341 | 32 of 2,381 | Splitting at apostrophes gives 2,341; why 31 and not 32 is not known |
| Similar messages, single words, at 0.80 | 268 | 259 | Apostrophes: we keep "don't" as one word |
| Similar messages, single words, at 0.85 | 128 | 123 | Apostrophes |
| Similar messages, single words, at 0.90 | 38 | 35 | Apostrophes |
| Similar messages, words and word pairs, at 0.80 | 90 | 88 | Apostrophes |
| Similar messages, words and word pairs, at 0.90 | 4 | 2 | Apostrophes |
| Message pairs at 0.85 | 80 | 77 | Apostrophes |
| Messages with a money amount, in `extra_charge_on_statement` and in all | 77 of 129 | 82 of 136 | Cause not found |

## Replication on test data

Not done yet. It runs only after S11's frozen test run of the model, with the same analysis code, unchanged. No rule or category may change because of its result. This project is complete without it.

## Limits

### The data and its preparation

- Only exact key matches are found. Near-repeats may remain, within training and between training and test; this was not measured.
- Labels are not checked beyond the conflicting pair.
- While the audit was planned, the punctuation characters that appear only in the test file were listed once. That is more than the test data policy allows. No message was shown, and no rule was chosen from it.

### The six questions

- Counts per intent reflect how the dataset was built. They are not customer demand.
- The category mapping is ours. The 16 intents marked Check were read on 10 messages each; the 61 others were not read again.
- The time and mapping labels were drafted by a tool, then reviewed and corrected by the owner. The negation and money samples (20 messages each) were labelled by the owner alone.

### The whole report

- Only training messages were analysed.
- The origin of the messages is unclear: the source does not appear to say whether they came from real customers.
- Word-overlap similarity measures shared words, not meaning.

## Reproduce

Run from the repository root with Python 3.12, on Linux or Windows. `<python>` is the Python of your virtual environment ([how to create one](../CLAUDE.md#commands)).

```text
<python> -m pip install -r requirements.txt
<python> -m pip install -e . --no-deps
<python> -m banking_data.source
<python> -m banking_data.audit
<python> -m banking_data.prepare
<python> -m analysis.build
<python> -m pytest
```

- `source` checks the raw files. `audit` and `prepare` rebuild `data/prepared/`; the audit writes today's date into `audit_summary.json`.
- `analysis.build` rebuilds `outputs/`, the Tableau tables and the samples.

To rerun a notebook, use this command, and change the file name for the other two:

```text
<python> -c "import nbformat; from nbclient import NotebookClient as C; p='analysis/notebooks/01_audit.ipynb'; nb=nbformat.read(p, 4); C(nb, record_timing=False).execute(); nbformat.write(nb, p)"
```
