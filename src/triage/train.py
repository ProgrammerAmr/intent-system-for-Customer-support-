"""Train the chosen pipeline and save it with its metadata.

Everything that changes the text is inside the pipeline, so training and the
app cannot treat a message differently. Only the prepared training data is read.
The settings were chosen by ``python -m triage.experiments`` (S8); a test keeps
``FINAL_SETTINGS`` equal to the choice saved in ``results/experiments.csv``.

Run ``python -m triage.train``.
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import joblib
import nltk
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from banking_data.prepare import PREPARED_DIR, load_prepared
from triage.text import PORTER_MODE, tokens

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
PIPELINE_FILE = "triage_pipeline.joblib"
METADATA_FILE = "model_metadata.json"
MODEL_VERSION = "s8-final"
SEED = 42
MAX_ITER = 1000


@dataclass(frozen=True)
class Settings:
    """Every choice the experiments compare. The defaults are the contract's
    common starting point: lowercase, 1-2-gram TF-IDF, Logistic Regression.

    ``alpha`` is Logistic Regression's regularisation strength (scikit-learn
    1.10 replaces ``C`` with it; ``alpha = 1 / C``). Bigger means simpler.
    """

    alpha: float = 1.0
    ngram_max: int = 2
    weighting: str = "tfidf"  # or "counts"
    drop_stop_words: bool = False
    stemmer: str = "none"  # or "porter", "wordnet"
    number_placeholder: bool = False
    classifier: str = "logreg"  # or "naive_bayes", "linear_svm", "dummy"


# Chosen in S8 by the rule in triage.experiments; see docs/experiments.md.
FINAL_SETTINGS = Settings(alpha=0.1, ngram_max=1, stemmer="porter")


def build_pipeline(settings: Settings = FINAL_SETTINGS) -> Pipeline:
    """One pipeline from text to intent, for any setting the experiments try."""
    vectorizer_class = {"tfidf": TfidfVectorizer, "counts": CountVectorizer}[
        settings.weighting
    ]
    vectorizer = vectorizer_class(
        # Our own tokenizer does the lowercasing, so the built-in steps are off.
        tokenizer=partial(
            tokens,
            stemmer=settings.stemmer,
            drop_stop_words=settings.drop_stop_words,
            number_placeholder=settings.number_placeholder,
        ),
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, settings.ngram_max),
    )
    classifiers = {
        # The solver is named because the default, "auto", may choose another
        # one in a later scikit-learn. More iterations only let it finish.
        "logreg": lambda: LogisticRegression(
            solver="lbfgs", max_iter=MAX_ITER, alpha=settings.alpha
        ),
        # Naive Bayes and the SVM use their defaults: the contract tunes only
        # Logistic Regression.
        "naive_bayes": MultinomialNB,
        "linear_svm": LinearSVC,
        "dummy": lambda: DummyClassifier(strategy="most_frequent"),
    }
    return Pipeline(
        [("vectorizer", vectorizer), ("classifier", classifiers[settings.classifier]())]
    )


def cross_validated_macro_f1(data: pd.DataFrame, folds: int = 5) -> float:
    """Score the whole pipeline, so the vectorizer never sees the held-out fold."""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    scores = cross_val_score(
        build_pipeline(),
        data["text_raw"],
        data["intent"],
        cv=splitter,
        scoring="f1_macro",
        n_jobs=-1,
    )
    return float(scores.mean())


def file_sha256(path: Path) -> str:
    """Fingerprint a file, to tell whether it is the one that was recorded."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_and_save(
    data: pd.DataFrame, out_dir: Path, data_path: Path, folds: int = 5
) -> dict:
    """Train on every row of ``data`` and write the model and its metadata.

    ``data_path`` is the file ``data`` came from; its hash is recorded.
    """
    cv_macro_f1 = cross_validated_macro_f1(data, folds)
    pipeline = build_pipeline().fit(data["text_raw"], data["intent"])

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_dir / PIPELINE_FILE)
    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).date().isoformat(),
        "data_sha256": file_sha256(data_path),
        "pipeline_sha256": file_sha256(out_dir / PIPELINE_FILE),
        "sklearn_version": sklearn.__version__,
        "nltk_version": nltk.__version__,
        "settings": asdict(FINAL_SETTINGS) | {"porter_mode": PORTER_MODE},
        "n_messages": len(data),
        "n_intents": int(data["intent"].nunique()),
        "cv_macro_f1": cv_macro_f1,
        "cv_folds": folds,
    }
    (out_dir / METADATA_FILE).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    """Train on the prepared training set and print the sanity number."""
    data_path = PREPARED_DIR / "train_prepared.csv"
    metadata = train_and_save(load_prepared(data_path), MODEL_DIR, data_path)
    print(f"messages: {metadata['n_messages']}, intents: {metadata['n_intents']}")
    print(f"5-fold macro-F1 (training data): {metadata['cv_macro_f1']:.3f}")
    print(f"saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()
