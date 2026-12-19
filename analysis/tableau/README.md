# Tableau tables and dashboard specification

Python calculates every value. Tableau only filters, counts and divides those
counts. `<python> -m analysis.build` rewrites the CSV files here; never edit them
by hand.

## The tables

Grain means what one row stands for.

| File | One row is | Key | Rows |
| --- | --- | --- | --: |
| `messages.csv` | one prepared training message | `message_id` | 9,948 |
| `intents.csv` | one intent | `intent` | 77 |
| `intent_terms.csv` | one word within one intent | `intent`, `term` | 4,619 |
| `overlap_pairs.csv` | one unordered pair of messages with different intents, at 0.80 or higher | `pair_id` | 172 |
| `preparation_steps.csv` | one cleaning step | `step` | 4 |
| `vocabulary_coverage.csv` | one word rank within one scope | `scope`, `k` | 6,703 |

Notes on the columns:

- `intents.csv` holds a count and a share for each measure.
- `intent_terms.csv`: `rank` counts every word. `rank_shown` skips the common
  words marked `hidden`; 1 to 10 are an intent's shown list. `own_word` is a
  shown word that no other intent's list holds.
- `overlap_pairs.csv`: the similarity setting is single words, the main one of
  the project. `intent_pair` joins the two intents in alphabetical order. The
  project's contract expected a preliminary 80 pairs at 0.85; the scripts find
  77, because this project keeps "don't" as one word.
- `vocabulary_coverage.csv`: `scope` is all messages or one category. `k` is the
  number of most used words taken so far, and `share_of_uses` what they cover.

## How to connect them

Make three or four data sources in one workbook:

| Data source | Files | How |
| --- | --- | --- |
| Messages and intents | `intents.csv`, `messages.csv`, `intent_terms.csv` | Relationships, not joins: `intents` to `messages` and `intents` to `intent_terms`, each one-to-many on `intent` |
| Overlap pairs | `overlap_pairs.csv` | On its own: a pair has two intents |
| Preparation | `preparation_steps.csv` | On its own |
| Vocabulary | `vocabulary_coverage.csv` | On its own |

A join would repeat each message once per word and break every count.

For every category filter in the first data source, use `category` from
`intents.csv`, not the copy in `messages.csv`.

**Check with no filters:** 9,948 messages (count of `message_id`), 77 intents
(distinct count of `intents.intent`), 4 categories (distinct count of
`intents.category`).

## Step list (Windows, free Tableau Public app)

1. Get the latest repository files on Windows.
2. Install and open Tableau Public (Tableau's help calls the free app "Tableau
   Desktop Public Edition").
3. Under **Connect**, choose **Text file** and open `analysis/tableau/intents.csv`.
4. From the file list on the left, drag `messages.csv` next to `intents`. In the
   relationship box, match `intent` to `intent`.
5. Drag `intent_terms.csv` next to `intents` (not next to `messages`). Match
   `intent` to `intent`.
6. After each file is connected, do the check below.
7. Choose **Data > New Data Source** for `overlap_pairs.csv`, again for
   `preparation_steps.csv`, and again for `vocabulary_coverage.csv`.
8. Make one sheet with the three numbers of "Check with no filters". Do not go
   on until they match.
9. Build each view on its own sheet, then add the sheets to a dashboard. Make
   three dashboards.
10. Save (see "Saving" below).

### Check each file after connecting it

The files start with a byte order mark (BOM), an invisible marker that tells
Windows programs the text is UTF-8. The first column name must show with no
strange characters before it (such as `ï»¿`):

| File | First column |
| --- | --- |
| `messages.csv` | `message_id` |
| `intents.csv`, `intent_terms.csv` | `intent` |
| `overlap_pairs.csv` | `pair_id` |
| `preparation_steps.csv` | `step` |
| `vocabulary_coverage.csv` | `scope` |

If strange characters show, the relationship on `intent` will fail because the
two names differ. Open the table's menu, choose **Text File Properties**, set
**Character set** to **UTF-8**, and look again. If they are still there, rename
the column to its plain name, then set the relationship.

Also check once:

- A message with `£` shows `£`, not `Â£`.
- True/False columns have the Boolean icon. If one shows `Abc`, change its type
  to **Boolean**.
- Shares such as `share_negation` are decimals, not text. If they show as text,
  set the file's **Locale** to English (United States) in Text File Properties.
- Show shares as percentages: right-click the field, then **Default
  Properties > Number Format > Percentage**.

### Saving

- **Save to Tableau Public** (the Server menu, then Tableau Public) puts the
  workbook on the web. It needs a free account, and anyone can see and download
  the workbook **and its data**.
- **Saving locally:** Tableau's help says the free Desktop Public Edition can
  also save workbooks on your computer. If your version offers
  **File > Save As**, choose "Tableau Packaged Workbook (.twbx)", which holds
  the data too. This was not tried in every version: if the option is missing,
  update the app, or use Save to Tableau Public.
- **Tableau Desktop** (the paid product) saves a `.twbx` file locally.

Publish only with the credit below on the dashboard.

### Credit

Put this on every dashboard:

> Data: Banking77 by PolyAI
> (github.com/PolyAI-LDN/task-specific-datasets), licensed CC-BY-4.0
> (creativecommons.org/licenses/by/4.0). Casanueva et al. (2020), "Efficient
> Intent Detection with Dual Sentence Encoders". Training messages only, with
> repeated, conflicting and test-matching rows removed.

## Rules for every view

- The view title is a question, as written below.
- Every caption ends with: "Counts per intent reflect how the dataset was built;
  they are not customer demand or top issues."
- Call the similarity "word-overlap similarity". It measures shared words, not
  meaning.
- A category share is a calculated field, `SUM([count]) / SUM([messages])`, for
  example `SUM([negation]) / SUM([messages])`. Never average the intent shares:
  that gives a small intent the same weight as a large one.
- Word count, question marks and two or more sentences were not tested. Show
  them only as columns of the message list, never as a finding.

## Dashboard 1: How People Write

Filter: `intents.category` (views 1 and 2).

### 1. How much more often do Failure or delay messages use a negation word than Information & requests messages?

- **Fields:** `intents.category`, `SUM(negation) / SUM(messages)`; a dot plot.
- **Filter:** category; `negation_in_name` (set to False to see the smaller gap).
- **Caption:** "negation words appear in 47% of Failure or delay messages and
  10% of Information & requests messages: 37.0 points (35.0 to 38.9)." Caveat:
  "the categories are ours, and some intent names already say that something did
  not happen. Without those intents, only 9 Failure or delay intents remain and
  the gap is 17.8 points (15.2 to 20.5)."

### 2. How often do messages state a duration or a moment?

- **Fields:** `intents.category`, `SUM(states_time) / SUM(messages)`; ranked bars.
- **Filter:** category.
- **Caption:** "a duration or a moment is stated in 10.1% of Failure or delay
  messages and 1.3% of Information & requests messages: 8.8 points (7.7 to
  9.9)." Caveat: "this is what people write, not how long they really waited."

### 3. How many distinct words cover half of all word uses?

- **Fields:** from Vocabulary: `k` on columns, `share_of_uses` on rows, both as
  continuous values; a line, with a reference line at 0.5. Tooltip: `word`,
  `uses`.
- **Filter:** `scope`, single choice, default "All messages".
- **Caption:** "32 of 2,381 distinct words (1.3%) cover half of all word uses,
  and the share is under 5% in each of the four categories." Caveat: "these are
  mostly common words such as "i" and "my"."

### 4. What did preparation remove before the analysis?

- **Fields:** from Preparation: `step`, `problem`, `decision`, `rows_removed`,
  `rows_after`; a text table. Set `step` to a dimension.
- **Filter:** none.
- **Caption:** "The analysis starts from 9,948 of 10,003 raw training messages."

## Dashboard 2: Intent Explorer

Add filter actions (**Dashboard > Actions > Filter**): selecting a category in
view 1 filters the intents, and selecting an intent filters views 2 and 3. If
you show a category filter, set it to **Apply to Worksheets > Only This
Worksheet** on view 1, so it never filters the money view.

### 1. Which intents are in each category?

- **Fields:** `intents.category`, `intents.intent`, `messages`; a list sorted
  alphabetically, not by count.
- **Filter:** category.
- **Caption:** "The categories are ours. They are not support teams."

### 2. Which words are most over-represented in this intent?

- **Fields:** from `intent_terms`: `term` sorted by `rank_shown`, bar length
  `z`, colour `own_word`.
- **Filter:** `rank_shown` at most 10; the selected intent.
- **Caption:** "only 35 of 77 intents have three or more top log-odds words that
  no other intent's top ten holds, so the lists often do not set an intent apart
  from its neighbours." Caveat: "the lists depend on the ranking method, and
  common words are hidden."

### 3. What do this intent's messages say?

- **Fields:** `message_id`, `text_display`, `word_count`, `has_negation`,
  `states_time`, `has_question_mark`, `two_or_more_sentences`,
  `has_money_amount`; a text table.
- **Filter:** the selected intent.
- **Caption:** "Prepared training messages. A question mark undercounts
  questions, because many writers omit it."

### 4. Which intents show an amount of money?

- **Fields:** `intents.intent`, `share_money`, `money`, `messages`; bars sorted
  by `share_money`. **Do not group, colour or filter this view by category.**
  Leave it out of the category action.
- **Filter:** `money` at least 1.
- **Caption:** "messages rarely show an amount of money, and most that do belong
  to one intent: 82 of 136 are in `extra_charge_on_statement`, which is 49% of
  that intent." Caveat: "this probably reflects how the messages were
  collected." Add: "This is not a pattern of the Fees & amounts category: only 3
  of its 12 intents show an amount more often than other messages."

## Dashboard 3: Where Wording Overlaps

All three views use Overlap pairs. Give the threshold three fixed choices:

1. Create a parameter named `Threshold`: type Float, allowable values **List**
   0.80, 0.85, 0.90, current value 0.85.
2. Create a calculated field `Above threshold`: `[score] >= [Threshold]`.
3. Put it on **Filters** of all three sheets and keep True.
4. Show the parameter on the dashboard.

Put this caption on the dashboard: "at a word-overlap similarity of 0.85, 123
messages have a closest message with another intent, and these form 77 message
pairs of which no single intent pair holds more than 7." Caveat: "this measures
shared words, not meaning, and whether these pairs really are different problems
is not confirmed." The 123 messages are not a count of these rows: do not try to
rebuild it from the pairs.

### 1. Which intent pairs share wording most often? (not validated)

- **Fields:** `intent_pair`, `COUNTD(pair_id)`; ranked bars, top rows first.
- **Filter:** `Above threshold`.
- **Caption:** "Word-overlap similarity measures shared words, not meaning. Not
  validated."

### 2. Which messages share wording across two intents?

- **Fields:** `intent_a`, `text_display_a`, `intent_b`, `text_display_b`,
  `score`; a text table with the two messages side by side.
- **Filter:** `Above threshold`; a filter action from view 1 on `intent_pair`.
- **Caption:** "Word-overlap similarity measures shared words, not meaning.
  Whether these pairs are different problems is not confirmed."

### 3. How many message pairs reach the chosen word-overlap similarity?

- **Fields:** `COUNTD(pair_id)` as one large number. It reads 172 at 0.80, 77 at
  0.85 and 20 at 0.90.
- **Filter:** `Above threshold`.
- **Caption:** "The threshold is a choice. Word-overlap similarity measures
  shared words, not meaning."
