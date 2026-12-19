"""Rebuild every sample, output file and Tableau table from the prepared training data.

Run ``python -m analysis.build``. It prints counts only, then how far the
owner's labelling is and, when a sample is fully labelled, its score. It exits
with code 1 if a label file cannot be trusted.
"""

from pathlib import Path

import pandas as pd

from analysis.categories import load_categories
from analysis.exploration import explore
from analysis.labels import (
    LabelError,
    mapping_changes,
    read_labels,
    read_mapping_labels,
    score_mapping,
    score_rule,
    score_time,
)
from analysis.log_odds import compare_settings, intent_terms, settings_intents
from analysis.samples import (
    MAPPING_FILE,
    PAIRS_FILE,
    ROOT,
    RULE_FILES,
    SAMPLES_DIR,
    TIME_FILE,
    pair_sample,
    write_samples,
)
from analysis.similarity import SETTINGS, closest_table, different_intent_counts
from analysis.tableau import TABLEAU_DIR, write_tableau
from banking_data.prepare import load_prepared, write_csv

LABELS_DIR = ROOT / "analysis" / "labels"
OUTPUTS_DIR = ROOT / "analysis" / "outputs"


def write_outputs(
    prepared: pd.DataFrame,
    categories: pd.DataFrame,
    outputs_dir: Path = OUTPUTS_DIR,
    samples_dir: Path = SAMPLES_DIR,
    labels_dir: Path = LABELS_DIR,
) -> dict[Path, pd.DataFrame]:
    """Write the log-odds, similarity and question files; return them by path."""
    closest = {name: closest_table(prepared, name) for name in SETTINGS}
    combined = pd.concat(
        [table.assign(setting=name) for name, table in closest.items()],
        ignore_index=True,
    )
    terms = intent_terms(prepared)
    tables = {
        "intent_terms.csv": terms,
        "log_odds_settings.csv": compare_settings(
            prepared, settings_intents(prepared, categories)
        ),
        "closest_messages.csv": combined[["setting", *closest["words"].columns]],
        "similarity_counts.csv": different_intent_counts(closest),
        **explore(prepared, categories, closest, terms, labels_dir),
    }
    files = {outputs_dir / name: table for name, table in tables.items()}
    files[samples_dir / PAIRS_FILE] = pair_sample(prepared, closest)

    outputs_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    for path, table in files.items():
        # A file a person opens in Excel needs the byte order mark.
        write_csv(table, path, "utf-8-sig" if path.parent == samples_dir else "utf-8")
    return files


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


def rule_report(path: Path, sample: pd.DataFrame, name: str) -> list[str]:
    """Score one skim sample, whose labels must match the current rule."""
    labelled, progress = read_labels(path, sample, "found")
    lines = [f"{name} rule: {progress}"]
    if progress.complete:
        score = score_rule(labelled)
        verdict = "accept" if score.accepted else "do not accept"
        lines.append(
            f"  correct matches: {score.correct} of {score.total} "
            f"({score.share:.0%}), {verdict} (target 90%)"
        )
        lines.extend(
            f"    {row.message_id}: {row.note}" for row in score.wrong.itertuples()
        )
    return lines


def label_report(
    samples: dict,
    prepared: pd.DataFrame,
    categories: pd.DataFrame,
    labels_dir: Path = LABELS_DIR,
) -> tuple[list[str], bool]:
    """Describe the label files; False means at least one cannot be trusted.

    Each file is reported on its own, so an error in one never hides another.
    A skim sample is reported only if it is given: notebook 02 passes none.
    """
    reports = {
        "mapping review": lambda: mapping_report(
            labels_dir / MAPPING_FILE, prepared, categories
        ),
        "time rules": lambda: time_report(labels_dir / TIME_FILE, samples[TIME_FILE]),
    }
    for file, name in RULE_FILES.items():
        if file not in samples:
            continue
        reports[f"{name} rule"] = lambda file=file, name=name: rule_report(
            labels_dir / file, samples[file], name
        )
    lines, trusted = [], True
    for title, report in reports.items():
        try:
            lines.extend(report())
        except LabelError as error:
            lines.append(f"{title}: ERROR: {error}")
            trusted = False
    return lines, trusted


def main(
    labels_dir: Path = LABELS_DIR,
    samples_dir: Path = SAMPLES_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    tableau_dir: Path = TABLEAU_DIR,
) -> None:
    prepared, categories = load_prepared(), load_categories()
    samples = write_samples(prepared, categories, samples_dir)
    for name, frame in samples.items():
        print(f"analysis/samples/{name}: {len(frame)} rows")
    files = write_outputs(
        prepared, categories, outputs_dir, samples_dir, labels_dir
    )
    for path, table in files.items():
        print(f"analysis/{path.parent.name}/{path.name}: {len(table)} rows")
    # Reuse the two slow results instead of computing them again.
    closest = files[outputs_dir / "closest_messages.csv"]
    tables = write_tableau(
        prepared,
        categories,
        closest[closest["setting"] == "words"],
        files[outputs_dir / "intent_terms.csv"],
        tableau_dir,
    )
    for path, table in tables.items():
        print(f"analysis/{path.parent.name}/{path.name}: {len(table)} rows")
    lines, trusted = label_report(samples, prepared, categories, labels_dir)
    print("\n".join(lines))
    if not trusted:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
