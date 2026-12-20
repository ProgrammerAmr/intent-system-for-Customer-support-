# Smart Support Triage: Product Contract

Smart Support Triage reads a short banking support message, suggests the team that should handle it, and holds back the messages a person should check first. It is a prototype built on a public benchmark, not a system proven on real bank traffic.

Numbers marked *exploratory* come from 5-fold cross-validation on deduplicated Banking77 training messages. They guided this contract and are not final results.

The project has two tracks. This page covers the NLP product. The independent university analysis is in [Data Analysis Track](02-data-analysis-track.md), with its [Category Mapping](03-category-mapping.md). Both tracks begin with [Milestone 1: Data Audit](04-milestone-1-data-audit.md).

## Product, user and workflow

**Problem.** A support team lead at a digital bank has a backlog of messages. Someone must read each one only to decide who should handle it. A wrong choice delays the customer, and a stolen-card message waiting in the wrong queue is the costliest case.

**Primary user.** The support team lead, working through a batch. Portfolio visitors and technical reviewers are secondary users.

**Main workflow**

1. Open the inbox, which already shows labelled sample data, or upload a CSV.
2. See how many messages are urgent, need review, or are ready to route.
3. Work through Urgent first, then Review, reading the reason beside each message.
4. Correct the team where the suggestion is wrong.
5. Download a CSV holding both the suggested and the final team.

**What it never does.** It does not reply to customers, move money, block cards, or detect fraud. "Auto-route eligible" is a recommendation; nothing is sent to another system.

## Scope

Anything not listed as must-have waits until every must-have is done.

| Area | Must-have | Optional polish | Out of scope |
| --- | --- | --- | --- |
| ML | Dummy baseline, Naive Bayes, Logistic Regression, Linear SVM, one saved pipeline | Words that influenced a prediction | Deep learning, LLMs, RAG, automatic retraining |
| Decisions | Team scores, security check, unsupported-request check, threshold, reason for every result | Slider showing how the threshold changes coverage and errors | Fraud detection, urgency levels beyond one Urgent status |
| App | Triage Inbox, Try a Message, Model Insights, CSV in and out | Hosted public demo | Chatbot, login, user roles, Flutter |
| Engineering | Config file, tests, pinned dependencies, saved model metadata | GitHub Actions, Docker | Database, FastAPI, microservices, Kubernetes |
| Presentation | README as the case study, screenshots, short Dataset Card and Model Card | 60–90 second demo video | Separate case-study site, invented "hours saved" claims |

An API becomes worth building only when a second system needs to call the model.

## Inputs, outputs and validation

Bad input is reported to the user and never dropped silently.

| Input case | Behaviour |
| --- | --- |
| Single message | 1 to 1,000 characters after trimming spaces |
| CSV file | UTF-8, up to 5,000 rows, with a `message` column; `message_id` is optional and generated if absent |
| Missing `message` column or unreadable file | Reject the file and say what is wrong |
| Empty or too-long row | Keep the row, mark it Invalid, process the rest |
| Mostly non-Latin text | Review, with the reason "Language not supported" |
| No word the model knows | Review, with the reason "Not enough recognisable text" |

Every processed message returns these fields:

| Field | Meaning |
| --- | --- |
| `predicted_intent`, `top_3_intents` | What the model thinks the message is about |
| `suggested_team`, `team_score` | The chosen team and the summed score of its intents |
| `status` | Urgent review, Review, Auto-route eligible, or Invalid |
| `reason` | One plain sentence explaining the status |
| `final_team` | Starts as the suggestion; the user can change it |
| `model_version` | Which saved model produced the result |

The interface says "score", not "probability of being correct". Message text is not logged, corrections last only for the session, and the public demo asks users not to upload real customer data. Exported cells that start with `=`, `+`, `-` or `@` are escaped so a spreadsheet cannot run them as formulas.

## Teams and intent mapping

The 77 Banking77 intents map to six teams. The mapping is our own business rule, stored in a config file; Banking77 supplies only the intents. A fee belongs to the team that runs the service, so Fees & FX covers only card-payment fees, currency exchange and unexplained charges.

Intents in **bold** are security intents. Their summed score decides whether the model marks a message urgent.

| Team | Count | Intents |
| --- | --: | --- |
| Cards | 23 | `activate_my_card`, `apple_pay_or_google_pay`, `card_about_to_expire`, `card_acceptance`, `card_arrival`, `card_delivery_estimate`, `card_linking`, `card_not_working`, `change_pin`, `contactless_not_working`, `declined_card_payment`, `disposable_card_limits`, `get_disposable_virtual_card`, `get_physical_card`, `getting_spare_card`, `getting_virtual_card`, `order_physical_card`, `pin_blocked`, `virtual_card_not_working`, `visa_or_mastercard`, **`card_payment_not_recognised`**, **`compromised_card`**, **`lost_or_stolen_card`** |
| Payments & Transfers | 17 | `balance_not_updated_after_bank_transfer`, `beneficiary_not_allowed`, `cancel_transfer`, `declined_transfer`, `failed_transfer`, `pending_card_payment`, `pending_transfer`, `receiving_money`, `Refund_not_showing_up`, `request_refund`, `reverted_card_payment?`, `transaction_charged_twice`, `transfer_fee_charged`, `transfer_into_account`, `transfer_not_received_by_recipient`, `transfer_timing`, **`direct_debit_payment_not_recognised`** |
| Top-ups | 12 | `automatic_top_up`, `balance_not_updated_after_cheque_or_cash_deposit`, `pending_top_up`, `supported_cards_and_currencies`, `top_up_by_bank_transfer_charge`, `top_up_by_card_charge`, `top_up_by_cash_or_cheque`, `top_up_failed`, `top_up_limits`, `top_up_reverted`, `topping_up_by_card`, `verify_top_up` |
| Account & Identity | 10 | `age_limit`, `country_support`, `edit_personal_details`, `passcode_forgotten`, `terminate_account`, `unable_to_verify_identity`, `verify_my_identity`, `verify_source_of_funds`, `why_verify_identity`, **`lost_or_stolen_phone`** |
| Cash & ATM | 8 | `atm_support`, `card_swallowed`, `cash_withdrawal_charge`, `declined_cash_withdrawal`, `pending_cash_withdrawal`, `wrong_amount_of_cash_received`, `wrong_exchange_rate_for_cash_withdrawal`, **`cash_withdrawal_not_recognised`** |
| Fees & FX | 7 | `card_payment_fee_charged`, `card_payment_wrong_exchange_rate`, `exchange_charge`, `exchange_rate`, `exchange_via_app`, `extra_charge_on_statement`, `fiat_currency_support` |

### Ambiguous intents to check

These nine could reasonably go elsewhere. Read about 20 training messages for each before freezing the mapping.

| Intent | Proposed team | Why it is ambiguous |
| --- | --- | --- |
| `get_physical_card` | Cards | The name suggests ordering a card, but sampled messages ask where to find the PIN |
| `supported_cards_and_currencies` | Top-ups | Sampled messages ask how to add money, not which cards exist |
| `transfer_into_account` | Payments & Transfers | Some messages describe topping up by transfer |
| `balance_not_updated_after_cheque_or_cash_deposit` | Top-ups | Could belong to Cash & ATM |
| `card_swallowed` | Cash & ATM | The customer also needs a replacement card |
| `wrong_exchange_rate_for_cash_withdrawal` | Cash & ATM | Could belong to Fees & FX |
| `extra_charge_on_statement` | Fees & FX | May hide an unrecognised payment |
| `country_support` | Account & Identity | About eligibility, but often phrased as getting a card |
| `lost_or_stolen_phone` | Account & Identity | Affects app access and cards together |

## Decision policy and safety rules

A security sign always goes to a person, however high the score is.

```mermaid
flowchart TD
    A["1. Is the input valid?"] -- no --> X["Invalid"]
    A -- yes --> B["2. Score all 77 intents, then sum scores by team"]
    B --> C{"3. Security sign?<br/>wording rule or security score"}
    C -- yes --> U["Urgent review"]
    C -- no --> D{"4. Known unsupported request<br/>or another language?"}
    D -- yes --> R1["Review"]
    D -- no --> E{"5. Team score below<br/>the routing threshold?"}
    E -- yes --> R2["Review"]
    E -- no --> Z["Auto-route eligible"]
```

The first check that applies sets the status and the reason.

**Why scores are summed by team.** Suppose `pending_transfer` scores 0.40 and `transfer_timing` scores 0.35. Neither is convincing alone, but both belong to Payments & Transfers, so the team score is 0.75. In an earlier comparison at a 1% wrong-team rate, summing raised coverage from 78.1% to 85.4% (*exploratory*, before the security check was added).

**Security check.** A message is urgent when either part fires:

- **Wording rule:** stolen, theft, fraud, hacked, compromised, unauthorised, a lost card or phone, "I didn't make this", "don't recognise", or a request to freeze or block a card.
- **Model:** the summed score of the six security intents reaches the security threshold.

Both parts are needed. The wording rule alone caught 55% of security messages. With a security threshold near 0.22, together they caught 96.9% and marked 8.9% of all messages urgent (*exploratory*, including the freeze and block wording).

**Why a score and not just the top intent.** Escalating only when the top intent is a security intent missed 33 of 798 security messages. The score threshold missed 25, at the cost of 33 more false urgent flags out of 9,947 messages. Missing a stolen card costs more than one extra review, so the score wins.

**Unsupported check.** A short list in config: loans, mortgages, credit score, credit limit, overdraft, interest rates, insurance and investments. It stays short on purpose; the threshold handles the rest.

**Expected behaviour on four example messages**

| Message | Status | Suggested team | Why |
| --- | --- | --- | --- |
| "Why is my transfer still pending?" | Auto-route eligible | Payments & Transfers | Team score 0.99 |
| "My card was stolen and I also want to change my address" | Urgent review | Account & Identity, likely corrected to Cards | The rule fires although the model focused on the address |
| "I want to freeze my card." | Urgent review | Cards | The wording rule fires; no dedicated intent exists, and the closest is `lost_or_stolen_card` |
| "What's the weather?" | Review | Cards, not reliable | Team score only 0.37 |

## Data and ML plan

Banking77 is the dataset: 10,003 training messages, 3,080 test messages, 77 intents, [CC-BY-4.0](https://github.com/PolyAI-LDN/task-specific-datasets).

**Data rules**

- Keep the official test set unchanged. It has exactly 40 messages per intent; training has 35 to 187.
- Remove from training the messages that also appear in the test set after normalising case and punctuation (25 test messages are affected).
- Report one sensitivity run with those training messages kept in.
- Read a sample for label errors. Never relabel the test set to improve a score.
- Use [CLINC150](https://github.com/clinc/oos-eval) only to test out-of-scope behaviour, never for training.

**Repeats inside training.** There are 29 pairs that differ only in case, punctuation or spacing. Keep one copy of the 28 pairs whose labels agree, and drop both copies of the one pair whose labels conflict. Keeping the repeats changes macro-F1 by only 0.0002, but a pair split across folds would leak into validation.

**Experiments.** Each question changes one choice from a common starting point: lowercase text, 1–2-gram TF-IDF, Logistic Regression.

| Question | Exploratory macro-F1 | Working choice |
| --- | --- | --- |
| Does removing stop words help? | Kept 0.883, removed 0.862 | Keep them; "not", "to" and "from" separate close intents |
| Stemming or lemmatization? | None 0.883, Porter 0.891, WordNet 0.891 | Porter: same score, simpler |
| Which n-grams? | 1-gram 0.886, 1–2 0.883, 1–3 0.866 | 1-gram: as good, smaller |
| Counts or TF-IDF? | Counts 0.863, TF-IDF 0.883 | TF-IDF |
| Which classifier? | Naive Bayes 0.836, Logistic Regression 0.883, Linear SVM 0.886 | Logistic Regression: near-equal, and gives scores that can be summed per team |

The combined choice (Porter, 1-gram, TF-IDF, Logistic Regression) reached 0.893 macro-F1 and 96.5% team accuracy, *exploratory*. Tune only the regularisation strength, over four values. Gaps as small as 0.003 are treated as ties and settled by simplicity.

**Course techniques.** Tokenization, lowercasing, punctuation and special-character removal, stop words, stemming and lemmatization are implemented or tested. Repeated characters and numbers are counted in the data audit and handled only if they affect more than 1% of messages. Sentence segmentation is explained but not used, because most messages are one short sentence.

## Evaluation and provisional expectations

Every choice is made on training data. The test set is used once, after the pipeline, mapping, rules and both thresholds are frozen.

**Choosing the two thresholds**

1. Produce out-of-fold predictions, so each training message is scored by a model that never saw it.
2. Security threshold: pick the highest value where the security check still catches at least 97% of security messages. Then set aside everything caught by the security or unsupported checks.
3. Routing threshold: pick the value with the highest coverage where at most 1% of auto-route eligible messages have the wrong team.
4. Check stability by choosing it on four folds and measuring on the fifth. *Exploratory:* routing thresholds stayed between 0.636 and 0.657 with 1.0% wrong-team, and security thresholds between 0.21 and 0.23.

The 1% and 97% targets are business assumptions, not scientific constants. Model Insights shows the full trade-off curve so a client could choose differently.

| Measure | Exploratory, training | Provisional expectation on test |
| --- | --: | --: |
| Intent macro-F1 | 0.893 | at least 0.87 |
| Team accuracy, before any review | 96.5% | at least 95% |
| Auto-route eligible share | 82.9% | at least 75% |
| Wrong team among auto-route eligible | 1.0% | at most 1.5% |
| Security messages marked Urgent | 96.9% | at least 93% |
| Security messages marked auto-route eligible | 0.8% | at most 2% |
| Out-of-scope messages marked auto-route eligible | 7% (200 CLINC150 messages) | at most 10% |

These are expectations written down in advance, not pass-or-fail gates. A missed one is reported and explained, with no retuning and no second test run. Report a 95% confidence interval beside each rate: with 240 security messages in the test set, a true rate near 95.5% could show as roughly 92% to 97.5%.

**Also report:** Dummy baseline, accuracy, per-intent precision and recall, a 6×6 team confusion matrix, the most-confused intent pairs, and one calibration plot. Weighted F1 is left out because it equals macro-F1 on a test set with equal class sizes.

**Disclosure.** Early exploration already produced some test-set results. The Model Card will say so, and the final test run will be described as a frozen check rather than a first look.

**Required tests:** the mapping covers all 77 intents exactly once; each policy branch; about 20 hand-written security messages; saved pipeline gives the same output after reload; CSV validation and export; the app opens without error.

## Screens and architecture

Three Streamlit screens sit on top of one small service that can later be reused by an API.

| Screen | For | What it shows |
| --- | --- | --- |
| Triage Inbox (opens first) | Support team lead | Counts by status and team; a table filtered by Urgent, Review or Ready; reason per message; editable final team; CSV upload and download |
| Try a Message | Visitors and demos | One text box and clickable examples, including the stolen-card case; team, status and reason first; intents and scores under "Technical details" |
| Model Insights | Technical reviewers | Model comparison, test results against expectations, team confusion matrix, threshold curve, failure examples, limitations |

The inbox opens with hand-written messages labelled "Sample data", so a first-time visitor never sees an empty screen.

```mermaid
flowchart TD
    subgraph offline["Offline training, run by command"]
        D["Data: load, audit, clean"] --> T["Training: compare, choose, fit"] --> V["Evaluation: thresholds, then test once"]
    end
    subgraph files["Files on disk"]
        C["Config: teams, rules, thresholds"]
        P["Saved pipeline"]
        S["Saved results"]
    end
    subgraph app["Running app, one Python process"]
        UI["Triage Inbox and Try a Message"] --> TS["TriageService"]
        TS --> PR["Predictor"]
        TS --> DP["DecisionPolicy"]
        MI["Model Insights"]
    end
    T --> P
    V --> S
    P --> PR
    C --> DP
    S --> MI
```

**Rules that keep the design simple**

- Preprocessing, TF-IDF and the classifier are saved together, so training and the app treat text identically.
- Teams, security wording, unsupported requests and both thresholds live in config (chosen thresholds are generated into `results/thresholds.json`). Changing a threshold needs no retraining.
- Model metadata records the version, training date, data fingerprint and scikit-learn version. The app refuses to start if the library version does not match.
- The app loads only its own saved model file, because loading an untrusted `joblib` file can run code.

**Stack:** Python, scikit-learn, NLTK, pandas, joblib, Streamlit and pytest.

## Limitations and risks

The main limit is the data: good results here do not show how the system would perform on a real bank's messages.

| Risk | Effect | Response |
| --- | --- | --- |
| Unclear data origin: the [paper](https://arxiv.org/pdf/2003.04807) and [dataset card](https://huggingface.co/datasets/PolyAI/banking77) do not appear to say whether messages came from real customers | Results may not transfer | Call it a public-benchmark prototype; require re-evaluation on a client's own messages |
| Possible label errors: [one study](https://aclanthology.org/2022.insights-1.19/) flagged about 14% of training labels | Some "errors" may be correct, and the reverse | Review a sample and discuss it in the error analysis |
| Equal class sizes in the test set | Review rate and coverage will differ on real traffic | State this beside every coverage number |
| Two problems in one message | The model picks one intent; only a security signal in the second problem is caught | Show the top three intents; list as a known failure |
| Security wording the rules and model both miss | 6 of 798 security messages were still auto-route eligible, *exploratory* | Report the rate openly; never call this fraud detection |
| Unsupported requests that look familiar | A wrong team with a high score | Unsupported list, threshold and CLINC150 check |
| Invented team structure | A real bank will organise differently | Teams and mapping live in config, not code |

## Milestones

A thin version runs end to end at milestone 2, before any tuning or design work. Dates follow once the submission deadline is known.

| # | Milestone | Done when |
| --: | --- | --- |
| 0 | Contract approved | The decisions below are settled and the mapping is frozen |
| 1 | Data audit | Shared with the Data Analysis Track. Every row change is logged, and one command rebuilds the prepared training set |
| 2 | Thin end-to-end version | A simple TF-IDF and Logistic Regression pipeline is saved, loaded by the app, and returns a team for one message |
| 3 | Experiments | The five questions are answered in one results table, and the final pipeline is chosen with reasons |
| 4 | Decision policy | Security check, unsupported check and routing threshold work, and every branch has a test |
| 5 | Full app | All three screens work with sample data and an uploaded CSV, including bad files |
| 6 | Frozen evaluation and release | One test run is reported beside the provisional expectations; README, cards and screenshots are complete; a fresh install works from the README |

The working order for both tracks, split into 11 Claude Code sessions, is in [Build Plan](05-build-plan.md).

Effort guide for the NLP track only: 40% ML and decision policy, 20% app and integration, 15% interface, 10% testing, 15% documentation and demo.

**If time runs short,** cut in this order: demo video, hosted demo, threshold slider, then the visual polish of Model Insights. Never cut the data audit, policy tests or frozen evaluation.

## Decisions to approve

- [ ] Banking77 is final.
- [x] The six teams and the nine ambiguous mappings are accepted or corrected.
- [x] The 1% wrong-team and 97% security targets are accepted as stated assumptions.
- [ ] The app has three screens, with batch work and review combined in the inbox.
- [ ] The instructor allows NLTK and scikit-learn, rather than requiring algorithms written from scratch.
- [ ] The submission deadline is confirmed.
