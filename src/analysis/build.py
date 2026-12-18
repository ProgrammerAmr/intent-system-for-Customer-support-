"""Rebuild every sample file from the prepared training data.

Run ``python -m analysis.build``. It prints counts only, then how far the
owner's labelling is and, when a sample is fully labelled, its score.
"""

from pathlib import Path

from analysis.categories import load_categories
from analysis.labels import read_labels, score_mapping, score_time
from analysis.samples import MAPPING_FILE, ROOT, TIME_FILE, write_samples
from banking_data.prepare import load_prepared

LABELS_DIR = ROOT / "analysis" / "labels"


def label_report(samples: dict, labels_dir: Path = LABELS_DIR) -> list[str]:
    """Describe the state of both label files, one line at a time."""
    mapping, progress = read_labels(
        labels_dir / MAPPING_FILE, samples[MAPPING_FILE], "category"
    )
    lines = [f"mapping review: {progress}"]
    if progress.complete:
        scores = score_mapping(mapping)
        low = scores[scores["below_target"]]
        lines.append(f"  intents below 70%: {len(low)}")
        lines.extend(
            f"  {row.intent}: {row.fits} of {row.read}" for row in low.itertuples()
        )

    time, progress = read_labels(labels_dir / TIME_FILE, samples[TIME_FILE], "kinds")
    lines.append(f"time rules: {progress}")
    if progress.complete:
        score = score_time(time)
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


def main() -> None:
    samples = write_samples(load_prepared(), load_categories())
    for name, frame in samples.items():
        print(f"analysis/samples/{name}: {len(frame)} rows")
    print("\n".join(label_report(samples)))


if __name__ == "__main__":
    main()
