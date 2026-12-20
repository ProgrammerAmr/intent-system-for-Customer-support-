"""Answer the contract's experiment questions and choose the final pipeline.

Only the prepared training data is read. Every setting is scored with the same
5 shuffled stratified folds (seed 42), and the whole pipeline, tokenizer and
vectorizer included, is fitted inside each fold. The decision rule below was
committed before any result, so no choice can be fitted to the numbers.

Run ``python -m triage.experiments``. It needs the WordNet data once:
``python -c "import nltk; nltk.download('wordnet')"``.
"""

import csv
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from banking_data.prepare import PREPARED_DIR, load_prepared
from triage.teams import load_team_map
from triage.text import wordnet_available
from triage.train import MAX_ITER, SEED, Settings, build_pipeline

RESULTS_PATH = Path(__file__).resolve().parents[2] / "results" / "experiments.csv"
FOLDS = 5

# Decision rule. Gaps of TIE or less are ties, and a tie goes to the simpler
# option. Options are always listed simplest first.
TIE = 0.003
# Chosen before any result: four decades. 1.0 is the S7 baseline; 0.1 equals
# the C=10 check S7 already ran. Bigger alpha means stronger regularisation,
# so the list runs from the simplest model to the most flexible.
ALPHAS = (1.0, 0.1, 0.01, 0.001)
# Classifiers that may become the final model. The linear SVM gives no score
# per intent, and the app sums those scores by team, so it is only compared.
FINAL_CLASSIFIERS = ("logreg", "naive_bayes")

COLUMNS = [
    "step",
    "question",
    "option",
    "macro_f1_mean",
    "macro_f1_std",
    "team_accuracy",
    "contract_macro_f1",
    "converged",
    "chosen",
    "note",
    "settings",
]


@dataclass(frozen=True)
class Option:
    """One answer to a question: a label, what it changes, and 01's value."""

    label: str
    changes: dict
    contract: float | None = None
    eligible: bool = True


@dataclass(frozen=True)
class Score:
    """The five fold results of one setting, summarised."""

    mean: float
    std: float
    team_accuracy: float | None
    converged: bool | None


def choose(scores: list[float], eligible: list[bool] | None = None) -> int:
    """Index of the simplest eligible option within TIE of the best one.

    ``scores`` is ordered simplest first. The gap is rounded to 6 decimals so
    a gap of exactly 0.003 is a tie on every computer, whatever float noise.
    """
    eligible = eligible or [True] * len(scores)
    best = max(score for score, ok in zip(scores, eligible) if ok)
    for index, (score, ok) in enumerate(zip(scores, eligible)):
        if ok and round(best - score, 6) <= TIE:
            return index
    raise AssertionError("the best option always qualifies")


def questions(start: Settings) -> dict[str, list[Option]]:
    """The contract's five questions plus the digits check, simplest first.

    Each option changes one choice from ``start``. Contract values are 01's
    exploratory macro-F1, made at a regularisation it does not state.
    """
    return {
        "stop words": [
            Option("kept", {}, 0.883),
            Option("removed", {"drop_stop_words": True}, 0.862),
        ],
        "stemming": [
            Option("none", {}, 0.883),
            Option("porter", {"stemmer": "porter"}, 0.891),
            Option("wordnet", {"stemmer": "wordnet"}, 0.891),
        ],
        "n-grams": [
            Option("1-gram", {"ngram_max": 1}, 0.886),
            Option("1-2-gram", {"ngram_max": 2}, 0.883),
            Option("1-3-gram", {"ngram_max": 3}, 0.866),
        ],
        "weighting": [
            Option("counts", {"weighting": "counts"}, 0.863),
            Option("tf-idf", {"weighting": "tfidf"}, 0.883),
        ],
        "classifier": [
            Option("logistic regression", {"classifier": "logreg"}, 0.883),
            Option("naive bayes", {"classifier": "naive_bayes"}, 0.836),
            Option("linear svm", {"classifier": "linear_svm"}, 0.886, False),
            # A reference point only: it predicts the largest intent every time.
            Option("dummy", {"classifier": "dummy"}, None, False),
        ],
        "digits": [
            Option("kept", {}),
            Option("placeholder", {"number_placeholder": True}),
        ],
    }


def team_matrix(classes: np.ndarray, team_of: dict[str, str]) -> tuple:
    """A 0/1 matrix from intents to teams, so summing scores is one product."""
    teams = sorted(set(team_of.values()))
    matrix = np.zeros((len(classes), len(teams)))
    for row, intent in enumerate(classes):
        matrix[row, teams.index(team_of[intent])] = 1
    return np.array(teams), matrix


def score_fold(settings, texts, intents, train, valid, team_of) -> dict:
    """Fit on four folds and score the fifth. Runs in a worker process."""
    pipeline = build_pipeline(settings).fit(texts[train], intents[train])
    predicted = pipeline.predict(texts[valid])
    result = {"macro_f1": f1_score(intents[valid], predicted, average="macro")}

    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "predict_proba"):
        # The team with the highest summed score, the way the app chooses.
        teams, matrix = team_matrix(pipeline.classes_, team_of)
        team_scores = pipeline.predict_proba(texts[valid]) @ matrix
        true_teams = np.array([team_of[intent] for intent in intents[valid]])
        result["team_accuracy"] = float(
            np.mean(teams[team_scores.argmax(axis=1)] == true_teams)
        )
    if hasattr(classifier, "n_iter_"):
        result["converged"] = bool(np.all(classifier.n_iter_ < MAX_ITER))
    return result


class Scorer:
    """Scores settings on fixed folds and remembers each one, so a setting
    shared by several questions (the starting point) is fitted only once."""

    def __init__(self, data: pd.DataFrame) -> None:
        self.texts = data["text_raw"].to_numpy()
        self.intents = data["intent"].to_numpy()
        splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
        self.folds = list(splitter.split(self.texts, self.intents))
        self.team_of = {intent: row.team for intent, row in load_team_map().items()}
        self.cache: dict[Settings, Score] = {}

    def score(self, settings_list: list[Settings]) -> None:
        """Fit every new (setting, fold) pair in parallel, on all cores."""
        new = list(dict.fromkeys(s for s in settings_list if s not in self.cache))
        jobs = [(s, train, valid) for s in new for train, valid in self.folds]
        results = Parallel(n_jobs=-1)(
            delayed(score_fold)(s, self.texts, self.intents, tr, va, self.team_of)
            for s, tr, va in jobs
        )
        for position, settings in enumerate(new):
            folds = results[position * FOLDS : (position + 1) * FOLDS]
            f1 = [fold["macro_f1"] for fold in folds]
            team = [fold["team_accuracy"] for fold in folds if "team_accuracy" in fold]
            converged = [fold["converged"] for fold in folds if "converged" in fold]
            self.cache[settings] = Score(
                mean=statistics.mean(f1),
                std=statistics.stdev(f1),
                team_accuracy=statistics.mean(team) if team else None,
                converged=all(converged) if converged else None,
            )


def answer(scorer, step, question, start, options, rows, note="") -> Settings:
    """Score the options of one question, record them, and return the winner."""
    candidates = [replace(start, **option.changes) for option in options]
    scorer.score(candidates)
    scores = [scorer.cache[c].mean for c in candidates]
    winner = choose(scores, [option.eligible for option in options])
    for index, (option, settings) in enumerate(zip(options, candidates)):
        score = scorer.cache[settings]
        rows.append(
            {
                "step": step,
                "question": question,
                "option": option.label,
                "macro_f1_mean": round(score.mean, 6),
                "macro_f1_std": round(score.std, 6),
                "team_accuracy": _round(score.team_accuracy),
                "contract_macro_f1": option.contract,
                "converged": score.converged,
                "chosen": index == winner,
                "note": note if option.eligible else "compared only, cannot be chosen",
                "settings": json.dumps(asdict(settings), sort_keys=True),
            }
        )
    return candidates[winner]


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def alpha_options() -> list[Option]:
    """The four alpha values, simplest (strongest regularisation) first."""
    return [Option(f"alpha={alpha:g}", {"alpha": alpha}) for alpha in ALPHAS]


def run(data: pd.DataFrame) -> tuple[list[dict], Settings]:
    """Steps 1-3 of the plan. Returns the table rows and the final settings."""
    scorer, rows = Scorer(data), []
    start = Settings()

    # 1. Regularisation first, so no question is judged on an under-fitted model.
    start = answer(scorer, 1, "regularisation", start, alpha_options(), rows)

    # 2. Each question changes one choice from the tuned starting point.
    all_questions = questions(start)
    scorer.score(
        [replace(start, **o.changes) for opts in all_questions.values() for o in opts]
    )
    combined = start
    for question, options in all_questions.items():
        winner = answer(scorer, 2, question, start, options, rows)
        changed = {k: v for k, v in asdict(winner).items() if v != getattr(start, k)}
        combined = replace(combined, **changed)

    if combined.stemmer == "wordnet":
        raise WordNetWon(rows)

    # 3. The winners together, with the regularisation checked once more.
    if combined.classifier == "logreg":
        final = answer(scorer, 3, "final", combined, alpha_options(), rows)
    else:
        # Naive Bayes has its own "alpha", which is smoothing, not
        # regularisation, and it is not tuned: there is nothing to re-check.
        final = answer(
            scorer,
            3,
            "final",
            combined,
            [Option("combined", {})],
            rows,
            note="alpha re-check does not apply to Naive Bayes",
        )
    return rows, final


class WordNetWon(Exception):
    """WordNet beat Porter by more than the tie: the owner decides what next,
    because the final pipeline would then need a data download."""

    def __init__(self, rows: list[dict]) -> None:
        super().__init__("WordNet won the stemming question")
        self.rows = rows


def write_results(rows: list[dict], path: Path = RESULTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_wordnet() -> None:
    """Stop early, with the fix, rather than fail after minutes of fitting."""
    if not wordnet_available():
        sys.exit(
            "WordNet data is missing. Download it once with:\n"
            "  <python> -c \"import nltk; nltk.download('wordnet')\""
        )


def main() -> None:
    check_wordnet()
    began = time.perf_counter()
    data = load_prepared(PREPARED_DIR / "train_prepared.csv")
    try:
        rows, final = run(data)
    except WordNetWon as stop:
        write_results(stop.rows)
        sys.exit(
            "WordNet won the stemming question by more than 0.003. Stopped: ask the owner."
        )
    write_results(rows)

    table = pd.DataFrame(rows).drop(columns="settings")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nfinal settings: {asdict(final)}")
    print(f"saved to {RESULTS_PATH}")
    print(f"took {(time.perf_counter() - began) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
