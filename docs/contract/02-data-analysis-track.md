# Data Analysis Track

This track is a complete Data Analysis project on Banking77 that can be submitted and defended without the NLP application. It also documents how the data was understood and prepared for that application.

Every number here is a **preliminary result** from exploratory code. It becomes final only when the project's own scripts reproduce it.

## Purpose and deliverables

**Central question:** how do people phrase banking requests, and where does similar wording hide a different problem?

| Deliverable | What it answers | Serves |
| --- | --- | --- |
| Data report | What did we find, what did we change, and why? | University and portfolio |
| Change log | Exactly which rows changed at each step? | Reproducibility |
| Analysis notebooks | How was each result produced? | University and portfolio |
| Tableau workbook | What can a reader explore alone? | University and portfolio |
| Prepared training data | What does the model start from? | NLP track |

**Relation to the NLP track.** Both tracks share the raw data, the preparation step and its change log. After that they are independent: analysis does not need a trained model, and the model does not depend on any chart.

Each finding carries one label, so readers can see what influenced what:

- **Understand:** explains the dataset only.
- **Decide:** informed a preprocessing or model decision.
- **Transform:** changed the prepared data.

**What Banking77 cannot show.** It has no dates, customers, money amounts as data, or satisfaction scores. Message counts per intent reflect how the dataset was built, so they are never presented as customer demand or "top issues".

## Initial analytical questions

These six questions are starting points, not promised charts. A question that fails validation is reported as tested and dropped.

| # | Question | Preliminary result | Possible view | Main caveat |
| --: | --- | --- | --- | --- |
| 1 | Does writing style differ by the kind of need? | Negation appears in 46% of Failure messages and 10% of Information messages | Dot plot | Categories are ours; some intents contain "not" by definition |
| 2 | When do people state a time or duration? | 34% for cheque or cash deposits, 5.5% overall | Ranked bars | Not a measure of real waiting time |
| 3 | How concentrated is the vocabulary? | 31 of 2,341 words cover half of all word uses | Cumulative curve | Mostly function words |
| 4 | Which words set each intent apart? | `card_arrival`: track, delivery, sent | Ranked bars | Sensitive to method settings |
| 5 | Where does similar wording carry a different intent? | 128 messages at similarity 0.85 or higher | Ranked pairs with messages | Measures shared words, not meaning |
| 6 | Where do money amounts appear? | 77 of 129 in `extra_charge_on_statement` | Small table | Probably reflects how the data was collected |

**Validation: a question is approved only if it passes all five checks**

1. The definition is written before the final number is calculated.
2. A manual sample confirms the rule finds what it claims to find.
3. The pattern holds across most intents in a group, not one or two large ones.
4. The conclusion survives a reasonable change in settings.
5. The finding can be stated in one sentence with its caveat.

With about 10,000 messages, tiny differences become statistically significant. Report the size of each difference first, and use p-values only as support.

## Methods and definitions

### Analytical categories

The 77 intents are grouped into four categories: Information & requests, Failure or delay, Fees & amounts, and Security. Definitions and the reason for every intent are in [Category Mapping](03-category-mapping.md).

| Category | Intents | Messages | Median words | Negation | Two or more sentences | Question mark |
| --- | --: | --: | --: | --: | --: | --: |
| Information & requests | 36 | 4,225 | 9 | 10% | 8% | 73% |
| Failure or delay | 23 | 3,082 | 10 | 46% | 26% | 57% |
| Fees & amounts | 12 | 1,843 | 11 | 16% | 19% | 62% |
| Security | 6 | 798 | 12 | 58% | 28% | 36% |

*Preliminary.* Counts are from 9,948 prepared messages. Question marks undercount questions, because many writers omit them.

### Time expressions

Three kinds are measured separately, because they mean different things. One message can contain more than one kind.

| Kind | Definition | Example | Preliminary count |
| --- | --- | --- | --: |
| Stated duration | A number or quantity word followed by minute, hour, day, week, month or year | "a few days ago" | 287 |
| Time point | Yesterday, today, this morning, last week, or a weekday name | "last Friday" | 274 |
| Timing question | "How long", "how soon" or "when will" | "How long does it take?" | 439 |

Question 2 uses the first two kinds together. A first, looser rule also caught "How much can I top up in a day?", which is a limit and not a time reference.

**Before using any number:** label 50 matched and 50 unmatched messages: the labels are drafted by a tool, then reviewed and corrected by the owner. Accept the rule if at least 90% of matches are correct, and report what it misses. This smaller sample was the owner's choice, for time reasons.

### Distinctive words: log-odds

This compares how often a word appears inside one intent with how often it appears in all other intents.

```math
\log\frac{x_1+s}{n_1-x_1+s}-\log\frac{x_2+s}{n_2-x_2+s}
```

Here x is the number of messages containing the word, n is the number of messages, 1 is the chosen intent, 2 is every other intent, and s is the smoothing value.

| Setting | Starting value | Reason |
| --- | --- | --- |
| Counting | Once per message | One repetitive message cannot dominate |
| Minimum frequency | 10 messages overall and 5 inside the intent | Removes words seen too rarely to trust |
| Smoothing | 0.5 | Avoids division by zero |
| Ranking | Log-odds divided by its standard error | Raw log-odds favours rare words such as "issued" and "gotten" |
| Stop words | Kept, with a filter to hide them | "From" and "how" can carry meaning here |

Smoothing values of 0.5, 1 and 5 gave nearly the same top words for the intents checked. Ranking by raw or standardised log-odds changed them more, so both are compared during validation.

### Word-overlap similarity

This measure says how much wording two messages share. **It does not measure meaning**, and every chart and caption must use the name "word-overlap similarity".

- **Text:** lowercase, with punctuation removed and stop words kept.
- **Vectors:** TF-IDF on single words, fitted on the prepared training messages.
- **Score:** cosine similarity, where 1 means the same words in the same proportions.
- **Unit:** each message and its single closest other message.

| Message pair | Score | Meaning |
| --- | --: | --- |
| "My transfer failed" and "Transfer has failed." | 0.82 | Same problem |
| "My card hasn't arrived." and "My transfer hasn't arrived" | 0.90 | Different problems |

The threshold is a choice, so results are shown at three values. Counts are messages whose closest message has a different intent:

| Vectors | 0.80 | 0.85 | 0.90 |
| --- | --: | --: | --: |
| Single words | 268 | 128 | 38 |
| Single words and word pairs | 90 | 26 | 4 |

The conclusion must rest on the message pairs themselves. The general share of "similar messages" is not reported, because it moved from 9% to 51% depending on the settings.

## Training and test data policy

All exploration uses prepared training messages. Test messages stay unread until the model is frozen, because the same person builds both tracks and cannot unsee them.

| Stage | Allowed on test data | Not allowed |
| --- | --- | --- |
| Before the model is frozen | Row counts, class counts, length totals, and automatic overlap detection | Reading messages, word analysis, Tableau exports |
| After the model is frozen and tested | Run the same analysis code, unchanged, to see whether the patterns repeat | Changing the model, thresholds, rules, team mapping or categories because of the result |

**Frozen** means the pipeline, thresholds, safety rules, team mapping and analysis code are committed and tagged in Git before the test run.

The second stage is a replication check and is reported in its own section. If the university deadline comes first, the project is submitted without it and is still complete.

Analysis that uses model predictions, such as which intents the model confuses, belongs to the NLP track and uses out-of-fold training predictions only.

## Tableau workbook

One workbook holds three dashboards. It also holds a Summary page and a story that are not part of the approved results. The views were chosen in S5, after the questions were tested; they are in `analysis/tableau/README.md`.

| Dashboard | Question | Candidate views | Interaction |
| --- | --- | --- | --- |
| How People Write | How does style change with the kind of need? | Category comparison, time expressions, short preparation summary | Filter by category |
| Intent Explorer | What is this intent about, and which words set it apart? | Intent list, distinctive words, message table | Category to intent to messages |
| Where Wording Overlaps | Where does similar wording carry a different intent? | Ranked intent pairs, messages side by side | Select a pair; filter by similarity |

Limit each dashboard to about four views. Every view has a question as its title and a caveat in its caption where one applies.

### Tables and grain

Grain means what one row represents. Python calculates everything below; Tableau displays, filters and counts.

| Table | One row is | Key | Expected rows |
| --- | --- | --- | --: |
| `messages` | One prepared training message | `message_id` | 9,948 |
| `intents` | One intent | `intent` | 77 |
| `intent_terms` | One word within one intent | `intent`, `term` | Set by the frequency rule |
| `overlap_pairs` | One unordered pair of messages with different intents | `pair_id` | 80 at 0.85, preliminary |
| `preparation_steps` | One cleaning step | `step` | 4 |

### Relationships that keep counts correct

- Connect `intents` to `messages` and `intents` to `intent_terms`, each one-to-many on `intent`.
- Use Tableau relationships, not joins. Joining messages to terms would repeat each message once per term.
- Keep `overlap_pairs` and `preparation_steps` as separate data sources. A pair has two intents, so linking it to `intents` would be ambiguous.
- Store each pair once, with the smaller `message_id` first.
- **Check:** with no filters, the workbook must show 9,948 messages, 77 intents and 4 categories.

Publishing is optional and has not been done: the workbook is read from the `.twbx` file in the repository. Publishing to Tableau Public makes the workbook and its data [available to anyone](https://help.tableau.com/v0.0/pro/desktop/en-gb/publish_workbooks_tableaupublic.htm). That suits this public dataset, as long as the source and CC-BY-4.0 licence are credited.

## Packages and repository

The code is split into one shared package and two that never import each other.

```mermaid
flowchart BT
    analysis["analysis<br/>questions, features, Tableau tables"] --> banking_data["banking_data<br/>raw checks, audit, preparation, shared text functions"]
    triage["triage<br/>model, evaluation, policy, TriageService"] --> banking_data
    report["Report and Tableau workbook"] --> analysis
    ui["Streamlit app"] --> triage
```

An arrow points to what a part depends on.

| Package | Owns | Must not do |
| --- | --- | --- |
| `banking_data` | Raw file checks, audit, row preparation, change log, shared text functions | Import `analysis` or `triage`; train anything |
| `analysis` | Categories, text features, log-odds, similarity, Tableau exports | Change the prepared data; import `triage` |
| `triage` | Model pipeline, evaluation, team mapping, decision policy, service | Read analysis outputs; import `analysis` |

### Versions of the text

| Column | Change from raw | Used for |
| --- | --- | --- |
| `text_raw` | None | Reference, and the model's input |
| `text_display` | Extra spaces removed | Tableau and reading |
| `text_analysis` | Lowercase, punctuation removed, currency symbols written as words | Word counts, log-odds, similarity |

The model never trains on `text_display` or `text_analysis`. Its own text changes happen inside the saved pipeline, so training and the app treat a message identically. A test checks this with the same message in both paths.

### Repository layout

```text
README.md               joint story, links to both tracks
data/
  raw/                  original files, SOURCE.md
  prepared/             prepared training data, change logs
src/
  banking_data/
  analysis/
  triage/
analysis/               entry point for the university project
  README.md
  notebooks/
  report.md
  tableau/              exported tables, workbook, screenshots (a public link is optional)
app/                    Streamlit
docs/                   dataset card, model card
tests/
```

Notebooks call functions from `src` and explain results. They contain no cleaning logic of their own.

## Track milestones

Milestone 1 is shared with the NLP track. The rest of this track can finish before any model is trained.

| # | Milestone | Done when |
| --: | --- | --- |
| 1 | Audit and preparation ([Milestone 1: Data Audit](04-milestone-1-data-audit.md)) | One command rebuilds the prepared data and change log |
| A2 | Mapping and definitions | The 77-intent mapping is reviewed; time, log-odds and similarity rules are validated |
| A3 | Exploration | Each of the six questions is approved, reworded or dropped, with evidence |
| A4 | Tableau | Tables are exported, counts match, and the dashboards answer only approved questions |
| A5 | Report and submission | The report reads on its own, without the NLP application |

## Decisions

### Approved

- Data Analysis is an independent track with its own university deliverables.
- `banking_data`, `analysis` and `triage` are separate, with the dependencies shown above.
- Exploration uses training data; the same analysis may run on test data after the freeze, with no later adjustment.
- The change log is generated by code, never typed by hand.
- Every exploratory number stays labelled preliminary until a project script reproduces it.
- The NLP product scope is unchanged.

### Provisional

| Decision | What settles it |
| --- | --- |
| Four categories and the 77-intent mapping | Reading 10 training messages for each flagged intent |
| The six questions | The five validation checks |
| Three dashboards and their views | Validated findings and a first paper sketch |
| Time expression rules | At least 90% correct in a sample whose labels were drafted by a tool, then reviewed and corrected by the owner |
| Log-odds frequency, smoothing and ranking | Comparison of settings on at least 10 intents |
| Similarity threshold of 0.85 | Reading the pairs found at 0.80, 0.85 and 0.90 |
| Handling of numbers and currency in `text_analysis` | Audit results |

Now settled (see the decision log in [STATUS.md](../STATUS.md)): the mapping, the six questions, the time rules, and the handling of numbers and currency. The three dashboards are also built (by Claude, under the owner's direction) and reviewed by the owner, and the workbook (`.twbx`) and three screenshots are in `analysis/tableau/`. Still open: the reading of the similarity pairs is not confirmed (Q5 is not validated).

### Still needed

- [ ] Data Analysis submission deadline.
- [ ] Both instructors know that the two courses share a dataset and repository.
