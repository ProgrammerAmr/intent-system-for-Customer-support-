"""Rebuild every sample file from the prepared training data.

Run ``python -m analysis.build``. It prints counts only, then how far the
owner's labelling is and, when a sample is fully labelled, its score. It exits
with code 1 if a label file cannot be trusted.
"""

from pathlib import Path

import pandas as pd

from analysis.categories import load_categories
from analysis.labels import (
    LabelError,
    mapping_changes,
    read_labels,
    read_mapping_labels,
    score_mapping,
    score_time,
)
from analysis.samples import (
    MAPPING_FILE,
    ROOT,
    SAMPLES_DIR,
    TIME_FILE,
    write_samples,
)
from banking_data.prepare import load_prepared

LABELS_DIR = ROOT / "analysis" / "labels"


def mapping_report(
    path: Path, prepared: pd.DataFrame, categories: pd.DataFrame
) -> list[str]:
    """Score the mapping labels and list what was changed since."""
    labelled, progress = read_mapping_labels(path, prepared)
    lines = [f"mapping review: {progress}"]
    if progress.complete:
        scores = score_mapping(labelled)
        low = scores[scores["below_target"]]
        lines.append(f"  intents below 70%: {len(low)}")
        lines.extend(
            f"  {row.intent} ({row.category}): {row.fits} of {row.read}"
            for row in low.itertuples()
        )
    if progress.done:
        changes = mapping_changes(labelled, categories)
        if changes:
            lines.append(f"  changed since you labelled: {len(changes)}")
            lines.extend(f"    {change}" for change in changes)
    return lines


def time_report(path: Path, sample: pd.DataFrame) -> list[str]:
    """Score the time labels, which must match the current rules."""
    labelled, progress = read_labels(path, sample, "kinds")
    lines = [f"time rules: {progress}"]
    if progress.complete:
        score = score_time(labelled)
        verdict = "accept" if score.accepted else "do not accept"
        lines.append(
            f"  correct matches: {score.correct} of {score.matched} "
            f"({score.share:.0%}), {verdict} (target 90%)"
        )
        lines.extend(
            f"  {kind}: {correct} of {total}"
            for kind, (correct, total) in score.per_kind.items()
        )
        lines.append(f"  missed: {len(score.missed)} of {score.unmatched} unmatched")
        lines.extend(
            f"    {row.message_id}: {row.note}" for row in score.missed.itertuples()
        )
    return lines


def label_report(
    samples: dict,
    prepared: pd.DataFrame,
    categories: pd.DataFrame,
    labels_dir: Path = LABELS_DIR,
) -> tuple[list[str], bool]:
    """Describe both label files; False means at least one cannot be trusted.

    Each file is reported on its own, so an error in one never hides the other.
    """
    reports = {
        "mapping review": lambda: mapping_report(
            labels_dir / MAPPING_FILE, prepared, categories
        ),
        "time rules": lambda: time_report(labels_dir / TIME_FILE, samples[TIME_FILE]),
    }
    lines, trusted = [], True
    for title, report in reports.items():
        try:
            lines.extend(report())
        except LabelError as error:
            lines.append(f"{title}: ERROR: {error}")
            trusted = False
    return lines, trusted


def main(labels_dir: Path = LABELS_DIR, samples_dir: Path = SAMPLES_DIR) -> None:
    prepared, categories = load_prepared(), load_categories()
    samples = write_samples(prepared, categories, samples_dir)
    for name, frame in samples.items():
        print(f"analysis/samples/{name}: {len(frame)} rows")
    lines, trusted = label_report(samples, prepared, categories, labels_dir)
    print("\n".join(lines))
    if not trusted:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
