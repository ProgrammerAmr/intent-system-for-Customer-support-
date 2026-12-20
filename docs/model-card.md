# Model Card: Smart Support Triage

A text classifier plus a decision policy that suggests a support team for a short banking message and sends urgent or uncertain messages to a person. Results below come from one frozen run on the Banking77 test set; how it was measured is in [evaluation.md](evaluation.md), committed before the run.

## Intended use

- **For:** sorting short English support messages into six invented teams, as a public-benchmark prototype and a course project. A person reads every message marked Urgent review or Review, and can correct any team.
- **Not for:**
  - **Fraud detection.** The security check is a safety net that sends some messages to a person. It misses some security messages (below) and must not be the only control.
  - Deciding anything about a customer without a person: account changes, refunds or blocks.
  - Messages that are not short English banking requests, or traffic from a real bank, without re-evaluating on that bank's own messages.
  - Treating scores as probabilities. They are not.

## Data

- **Training:** the 9,948 prepared Banking77 training messages, 77 intents. Preparation removed 25 rows that match a test message, both copies of one pair with conflicting labels, and 28 repeats. Details: [Dataset Card](dataset-card.md).
- **Test:** the official Banking77 test set, unchanged: 3,080 messages, exactly 40 per intent.
- **Out-of-scope check:** the 1,000 `oos_test` messages of [CLINC150](../data/external/clinc150/SOURCE.md) (CC BY 3.0). Never used for training.
- The origin of the Banking77 messages is unclear: the paper and dataset card do not appear to say whether they came from real customers.

## The system

1. **Pipeline:** lowercase, Porter stemming, single words, TF-IDF, Logistic Regression (`alpha=0.1`, solver `lbfgs`). Chosen on training data by 5-fold cross-validation: [experiments.md](experiments.md).
2. **Team score:** the 77 intent scores are added up by team (`src/triage/teams.csv`, frozen in S9).
3. **Decision policy** ([decision-policy.md](decision-policy.md)), first match wins:
   - Invalid: empty, or over 1,000 characters.
   - Urgent review: a security wording rule fires, or the six security intents together score at least **0.18**.
   - Review: mostly non-Latin letters, a known unsupported request (loans, mortgages and so on), or no known word.
   - Review if the team score is below **0.652**, otherwise Auto-route eligible.
4. Both thresholds were chosen on out-of-fold training predictions for at least 97% of security messages caught and at most 1% wrong team among auto-route eligible. These targets are business assumptions, not scientific constants.

## Frozen test results

One run on 2026-12-20 at the commit tagged `s11-frozen` (`87a01ff`), with `python -m triage.evaluate`. The files are in [`results/test/`](../results/test/). Nothing was tuned after it. All seven expectations written in 01 before the run were met; they are expectations, not pass-or-fail gates.

| Measure | Expected | Training (ours) | Test | 95% interval | Met |
| --- | --- | --: | --: | --- | --- |
| Intent macro-F1 | at least 0.87 | 0.888 | **0.903** | 0.892 to 0.913 | yes |
| Team accuracy, before any review | at least 95% | 96.2% | **97.1%** | 96.5% to 97.7% | yes |
| Auto-route eligible share | at least 75% | 82.2% | **84.3%** | 83.0% to 85.5% | yes |
| Wrong team among auto-route eligible | at most 1.5% | 0.99% | **0.58%** | 0.35% to 0.95% | yes |
| Security messages marked Urgent | at least 93% | 97.2% | **97.9%** | 95.2% to 99.1% | yes |
| Security messages marked auto-route eligible | at most 2% | 0.88% | **1.25%** | 0.43% to 3.61% | yes |
| Out-of-scope (CLINC150) marked auto-route eligible | at most 10% | none | **5.3%** | 4.1% to 6.9% | yes |

Intervals: Wilson score intervals for shares, a percentile bootstrap (1,000 resamples within each intent, seed 42) for macro-F1. "Training (ours)" is 5-fold cross-validation on the training data; there is no training value for CLINC150.

| Other numbers | Test |
| --- | --- |
| Intent accuracy | 90.3% (89.2% to 91.3%) |
| Marked Urgent review, all messages | 8.9% (7.9% to 9.9%) |
| Status counts, test set | 273 Urgent review, 211 Review, 2,596 Auto-route eligible, 0 Invalid |
| Status counts, CLINC150 | 84 Urgent review, 863 Review, 53 Auto-route eligible, 0 Invalid |
| Baseline: always `card_payment_fee_charged` | accuracy 1.3%, macro-F1 0.000, team accuracy 9.1% |
| Sensitivity run: 25 overlap rows kept in (9,973 messages) | macro-F1 0.903, auto-route share 84.1%, wrong team 0.58%, security marked Urgent 97.9% |

**Equal class sizes.** The test set has exactly 40 messages per intent; real traffic would not. The auto-route share, the Urgent share and the review rate on a real queue will differ from these numbers.

**Why the test values are above training.** Every test value is a little better than its training value. Two reasons, neither a sign of tuning:

- The training numbers are 5-fold cross-validation: each comes from models fitted on about 80% of the 9,948 messages. The test model was fitted on all 9,948, so it has seen more examples of each intent.
- The test set has 40 messages for every intent, while training intents have 35 to 187. Equal weights change every share.

**The sensitivity run** keeps in the 25 training rows whose text matches a test message. It changes almost nothing (macro-F1 0.903 either way), so removing them did not decide the result. It is reported, never used to choose.

## Where it goes wrong

**Close intents.** The weakest intents are about states of a transfer or top-up: `balance_not_updated_after_bank_transfer` (F1 0.68), `top_up_failed` (0.77), `pending_transfer` (0.78), `card_not_working` (0.78). The most-confused pairs ([`confused_pairs.csv`](../results/test/confused_pairs.csv)) are `top_up_failed` with `top_up_reverted` (9 messages), and `balance_not_updated_after_bank_transfer` with `pending_transfer` or `transfer_not_received_by_recipient` (7 each). All ten of the most-confused pairs share a team, so the team is still right: team accuracy (97.1%) is well above intent accuracy (90.3%). Summing scores by team was meant for exactly this.

**Confident mistakes may be label questions.** The most confident wrong intents (rule `confident_wrong_intent`) include "My transfer is pending." labelled `balance_not_updated_after_bank_transfer` and predicted `pending_transfer` at 0.998, and "whats your exchange rate" labelled `exchange_charge` and predicted `exchange_rate`. The prediction reads as at least as fair as the label. Labels were never changed; 01 notes that one study flagged about 14% of Banking77 training labels.

**Calibration.** In [`calibration.csv`](../results/test/calibration.csv), accuracy is above the mean score in every one of the 10 bins: in the 0.5 to 0.6 bin, the top intent is right 79% of the time. The scores understate how often the model is right. They are not probabilities, and the routing threshold was chosen on them as they are.

**Out-of-scope messages.** 5.3% of the CLINC150 messages were auto-route eligible, within the 10% expectation. 84 (8.4%) were marked Urgent review by the security score alone, with no security wording: a likely cause is that unfamiliar text spreads its scores, and some of that lands on the six security intents (on training data, a message with no known word already scored up to 0.091 on them; `empty_row_security_score` in `results/thresholds.json`). That is a cost of a careful security threshold: a person reads them.

### The three security messages that were auto-route eligible

These are all rows of rule `security_auto_routed` in [`failures.csv`](../results/test/failures.csv). Five of the 240 security messages were not marked Urgent: these three went to a queue, and two went to Review.

| Id | Message | Label | Predicted | Security score | Team |
| --- | --- | --- | --- | --: | --- |
| `test-00477` | "I cannot find my credit card." | `lost_or_stolen_card` | `topping_up_by_card` | 0.050 | Top-ups (wrong; Cards) |
| `test-01485` | "what is this charge on my account" | `direct_debit_payment_not_recognised` | `extra_charge_on_statement` | 0.083 | Fees & FX (wrong; Payments & Transfers) |
| `test-01486` | "...several charges that I think my x boyfriend made on my card..." | `direct_debit_payment_not_recognised` | `transfer_fee_charged` | 0.159 | Payments & Transfers (right) |

- **`test-00477`, a lost card in other words.** The wording rule knows "lost card" but not "cannot find". The model most likely took "credit card" as topping up by card (top score 0.78). This is the most serious of the three: a lost card waits in the Top-ups queue. It is the kind of gap 01 lists ("security wording the rules and model both miss").
- **`test-01485`, a security label on neutral wording.** Nothing in the message says the customer does not recognise the charge; it could be a question about a fee. The model's answer, `extra_charge_on_statement`, is a fair reading. Whether this is a missed security message or a label question cannot be told from the text, and the label stays as published.
- **`test-01486`, a clear case the system missed.** The customer says charges were made by someone else. The rule looks for words such as "didn't make", "unauthorised" or "fraud", and none is there. The security score, 0.159, was just below the 0.18 threshold, and the team score passed the routing threshold. The team was right, so it would reach a person in Payments & Transfers, but not as Urgent. A likely cause: a long message that tells a story spreads its score over many intents. Lowering the threshold to catch it would be tuning on the test set, so it was not done.

Within the 2% expectation, this is still three missed security messages out of 240, with an interval up to 3.6%. A real deployment would need its own security review on its own messages.

## Limitations

- **Public benchmark only.** Good results here do not show how the system works on a real bank's messages.
- **Equal test class sizes,** so coverage and review rates will differ on real traffic.
- **Label errors** may exist in both directions: some "errors" may be correct, and the reverse.
- **Two problems in one message:** the model picks one intent; only a security sign in the second problem is caught.
- **Security wording that both the rule and the model miss** gets through (three messages above). This is not fraud detection.
- **Unsupported requests that look familiar** can get a wrong team with a high score. The unsupported list matches words, not meaning.
- **Invented team structure.** A real bank organises differently; teams and the map live in config.
- **Early exploration, recorded in 01's "Disclosure", already produced some test-set results,** and 01's 7% out-of-scope figure came from an earlier look at 200 CLINC150 messages. This run is a frozen check, not a first look.
- **Scores are not probabilities,** and they understate how often the top intent is right.

## Reproduce

- **The app:** set up and train as in the [README](../README.md#run-it) (`python -m triage.train`, then `python -m streamlit run app/streamlit_app.py`). Model Insights shows these results from `results/test/`.
- **The test run:** the code that produced the numbers is the commit tagged `s11-frozen`. Its results are committed in [`results/test/`](../results/test/), with the library versions and data hashes in `metrics.json`. `python -m triage.evaluate` refuses to run again once those files exist. Do not rerun it to check a number: read the files and the code at the tag.
