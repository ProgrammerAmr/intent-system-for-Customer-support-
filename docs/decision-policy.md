# Decision policy

Every message gets a status and one plain reason. The design is in the [product contract](contract/01-product-contract.md); this page records what was built and what it measured, on training data only.

## The five steps

The first check that applies sets the status and the reason.

1. **Invalid:** empty after trimming, or over 1,000 characters.
2. **Score** all 77 intents and add the scores by team.
3. **Urgent review:** the wording rule fires, or the summed score of the six security intents reaches the security threshold.
4. **Review:** most letters are not Latin, or the message names an unsupported request, or the model knows none of its words.
5. **Review** if the team score is below the routing threshold, otherwise **Auto-route eligible**.

## Why is security checked before the score?

Because the two mistakes do not cost the same. A high team score only says the model is fairly sure which team should handle the message. It says nothing about risk. If the score were checked first, a confident "Cards" would send a stolen card into the normal queue, where it waits. With security first, the worst case is that a person reads a message that did not need it.

## Where the rules live

- [`src/triage/policy.toml`](../src/triage/policy.toml): the security wording (01's list plus the extras the owner approved), the unsupported requests, the language limit and the two targets. People edit this file.
- [`results/thresholds.json`](../results/thresholds.json): the two chosen thresholds. Only `python -m triage.thresholds` writes it.

After a change to the rules, targets, team map, model settings or training data, run the command again (about 10 seconds on 12 cores). The app refuses to start with out-of-date thresholds. The model is not retrained.

## How the thresholds were chosen

1. Each training message is scored by a model that never saw it: the final settings on the S8 folds (5, shuffled, stratified, seed 42).
2. **Security threshold:** the highest value (steps of 0.01) where the rule or the score still catches at least 97% of security messages.
3. Messages caught by step 3 or 4 are set aside.
4. **Routing threshold:** the value (steps of 0.001) that routes the most messages with at most 1% of them in the wrong team.

The full trade-off is in [`results/threshold_curve.csv`](../results/threshold_curve.csv).

## Results

| Measure (training, out-of-fold) | Ours | Contract, exploratory |
| --- | --: | --: |
| Security threshold | 0.18 | about 0.22 |
| Routing threshold | 0.652 | 0.636 to 0.657 |
| Auto-route eligible share | 82.2% | 82.9% |
| Wrong team among auto-route eligible | 0.99% | 1.0% |
| Security messages marked Urgent | 97.2% | 96.9% |
| All messages marked Urgent | 9.5% | 8.9% |
| Security messages marked auto-route eligible | 0.9% | 0.8% |

Of 9,948 messages: 941 are Urgent, 825 Review and 8,182 Auto-route eligible. Review is mostly a low team score (811), then unsupported words (14). No training message is non-Latin or has no known word.

**Stability.** Choosing on four folds and measuring on the fifth ([`results/threshold_stability.csv`](../results/threshold_stability.csv)) gave security thresholds 0.17 to 0.22 and routing thresholds 0.641 to 0.655. The targets are not met on every fold: wrong team ranged from 0.7% to 1.3%, and security caught from 94.9% to 98.8%.

**The gaps.** Our security threshold is lower than the contract's. The wording rule alone catches 49% of the 798 security messages (01 reports 55%), so the score has to catch more, and our target is at least 97% where 01 shows 96.9%. More Urgent messages then leave slightly fewer to route. The exploratory code is not in the repository, so the cause is not proven. No rule or threshold was changed to close a gap.

## Where the wording rule fires

The rule fires on 426 training messages: 391 with a security intent and 35 with another one.

| Intent | Rule fired | Messages in intent | Security intent |
| --- | --: | --: | --- |
| `card_payment_not_recognised` | 88 | 168 | yes |
| `lost_or_stolen_phone` | 79 | 121 | yes |
| `direct_debit_payment_not_recognised` | 66 | 182 | yes |
| `lost_or_stolen_card` | 60 | 82 | yes |
| `cash_withdrawal_not_recognised` | 58 | 160 | yes |
| `compromised_card` | 40 | 85 | yes |
| `card_linking` | 12 | 139 | no |
| `extra_charge_on_statement` | 6 | 166 | no |
| `card_swallowed` | 3 | 61 | no |
| `card_arrival` | 2 | 153 | no |

## Limits

- This is not fraud detection. A security message with unusual wording and a low security score is missed.
- The unsupported check matches words, not meaning. Its 15 matches in training are 14 `failed_transfer` and 1 `top_up_failed` message.
- The word pairs ignore sentence ends: "I lost it. My card..." counts as a lost card.
- "I did not make a top-up" fires the rule.
- The language check looks at the alphabet only. French or Spanish passes it.
- Scores are not probabilities.
