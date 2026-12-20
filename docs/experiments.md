# Experiments: why this model was chosen

**Short answer.** The final pipeline is lowercase text, Porter stemming, single words (1-grams), TF-IDF weights and Logistic Regression with `alpha=0.1`. It scored a macro-F1 of 0.888 and a team accuracy of 96.2% in 5-fold cross-validation on the training data. The contract's exploratory run found the same combination, at 0.893 and 96.5%. Each choice won its own comparison, or tied and was the simpler option. Logistic Regression also gives a score for every intent, and the app adds those scores up by team.

All numbers come from `python -m triage.experiments`, saved in [results/experiments.csv](../results/experiments.csv). The test set was not read.

## How the comparison was run

- **Data:** the 9,948 prepared training messages (`text_raw`, `intent`), and nothing else.
- **Folds:** the same 5 shuffled, stratified folds (seed 42) for every setting. The whole pipeline, tokenizer and TF-IDF included, is fitted inside each fold, so no setting learns from the messages it is scored on.
- **Score:** macro-F1, the mean F1 over the 77 intents, so small intents count as much as large ones. "Std" is the spread across the 5 folds.
- **Team accuracy:** for each held-out message, the team with the highest summed intent score is compared with the intent's team in the draft `src/triage/teams.csv`. The app chooses a team the same way.
- **Rule, committed before any run:** a gap of 0.003 or less is a tie, and a tie goes to the simpler option. The simpler options are stronger regularisation, keeping stop words, no stemming over Porter over WordNet, fewer n-grams, counts over TF-IDF, and Logistic Regression over the others. The fold spread is about 0.006, so gaps smaller than that are close to noise.
- **Order:**
  1. Tune the regularisation on the contract's starting point (lowercase, 1–2-gram TF-IDF, Logistic Regression).
  2. Change one choice at a time from that tuned point.
  3. Combine the winners and check the regularisation once more.

## Step 1: regularisation first

`alpha` is Logistic Regression's regularisation strength (scikit-learn 1.10 replaces `C` with it; `alpha = 1/C`). A bigger alpha keeps the weights smaller and the model simpler. Four values were fixed before the run.

| alpha | Macro-F1 | Std |
| --- | --: | --: |
| 1 (the S7 baseline) | 0.834 | 0.006 |
| **0.1** | **0.875** | 0.006 |
| 0.01 | 0.878 | 0.007 |
| 0.001 | 0.867 | 0.012 |

- 0.1 and 0.01 are a tie (gap 0.002), so the stronger regularisation, 0.1, wins.
- This explains most of the S7 gap: the default alpha=1 was under-fitting. The result for 0.1 was already known from a check in S7, and it is disclosed here.
- The alpha=1 row reproduces S7's 0.834 exactly. So the project's own tokenizer did not change the starting point.

## Step 2: the five questions (and digits)

Each row changes one choice from the step-1 point (0.875). "Contract" is 01's exploratory macro-F1. That run used a regularisation it does not state, so its values are not like for like with ours.

| Question | Options (ours) | Contract | Choice and reason |
| --- | --- | --- | --- |
| Remove stop words? | kept **0.875**, removed 0.828 | 0.883, 0.862 | **Keep.** Removing them costs 0.048. The list holds words such as "not", "to" and "from", which 01 expects to separate close intents |
| Stemming? | none 0.875, **Porter 0.884**, WordNet 0.881 | 0.883, 0.891, 0.891 | **Porter.** It beats no stemming by 0.008, and WordNet is lower |
| N-grams? | **1-gram 0.882**, 1–2 0.875, 1–3 0.861 | 0.886, 0.883, 0.866 | **1-gram.** It is the best and the smallest |
| Counts or TF-IDF? | counts 0.863, **TF-IDF 0.875** | 0.863, 0.883 | **TF-IDF**, by 0.012 |
| Classifier? | **Logistic Regression 0.875**, Naive Bayes 0.765, Linear SVM 0.877; dummy 0.000 | 0.883, 0.836, 0.886 | **Logistic Regression.** The SVM is only 0.002 higher, a tie, and it gives no per-intent scores to sum by team |
| Digits (extra check)? | **kept 0.875**, placeholder 0.877 | none | **Keep.** A tie (gap 0.002) |

Notes:

- **Naive Bayes and the SVM** run at scikit-learn's defaults, as planned. They are not tuned, because 01 tunes only Logistic Regression.
- **Naive Bayes** is 0.071 below the contract's value. Its default smoothing (`alpha=1.0`, which is a different alpha from Logistic Regression's) may be too strong for TF-IDF features. That is a likely cause, not a proven one. The contract's exploratory code is not in the repository.
- **The dummy** always predicts the largest intent. Its team accuracy is 10.0%. It shows what "no learning" scores.
- **Digits:** 01 asks for numbers to be handled if they affect more than 1% of messages, and 212 of 10,003 (2.1%) do. Replacing each number with one placeholder word made no real difference, so digits stay as they are.
- **If Naive Bayes had won,** step 3 would have skipped the alpha check, because its alpha is smoothing, not regularisation. It did not win.

## Step 3: the combination

Porter, 1-gram, TF-IDF and Logistic Regression, with the four alpha values checked again:

| alpha | Macro-F1 | Std | Team accuracy |
| --- | --: | --: | --: |
| 1 | 0.866 | 0.013 | 94.1% |
| **0.1** | **0.888** | 0.006 | **96.2%** |
| 0.01 | 0.880 | 0.010 | 95.8% |
| 0.001 | 0.875 | 0.006 | 95.3% |

0.1 wins clearly, by 0.008. Every Logistic Regression setting converged within 1,000 iterations.

## Ours beside the contract

| Measure | Ours (5-fold CV, training) | Contract (exploratory) |
| --- | --: | --: |
| Starting point, default regularisation | 0.834 | 0.883 at an unstated regularisation |
| Final macro-F1 | 0.888 | 0.893 |
| Final team accuracy | 96.2% | 96.5% |

The final choice is the same as the contract's. Our final score is 0.005 lower. Possible causes, none proven: a different regularisation or tokenizer, or different folds. The code was not changed to close the gap.

## Limits

- These are cross-validation scores on training data. The one test-set run is S11.
- The team map is a draft until S9. Team accuracy can change when the map is frozen.
- WordNet uses its default part of speech (noun), with no tagger. This may undersell it.
- Running the experiments takes about 7 minutes on 12 cores, and longer on a small laptop.
