"""Train the baseline pipeline and save it with its metadata.

Everything that changes the text is inside the pipeline, so training and the
app cannot treat a message differently. Only the prepared training data is read.

Run ``python -m triage.train``.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from banking_data.prepare import PREPARED_DIR, load_prepared

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
PIPELINE_FILE = "triage_pipeline.joblib"
METADATA_FILE = "model_metadata.json"
MODEL_VERSION = "s7-baseline"
SEED = 42


def build_pipeline() -> Pipeline:
    """The contract's common starting point, not tuned (experiments are S8)."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2))),
            # The solver is named because the default, "auto", may choose another
            # one in a later scikit-learn. More iterations only let it finish.
            ("classifier", LogisticRegression(solver="lbfgs", max_iter=1000)),
        ]
    )


def cross_validated_macro_f1(data: pd.DataFrame, folds: int = 5) -> float:
    """Score the whole pipeline, so TF-IDF never sees the held-out fold."""
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    scores = cross_val_score(
        build_pipeline(),
        data["text_raw"],
        data["intent"],
        cv=splitter,
        scoring="f1_macro",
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
