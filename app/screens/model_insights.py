"""Model Insights: what the saved training and frozen test results say. This
file only draws.

Each section reads its own files, so one broken file hides one section and not
the page.
"""

import altair as alt
import pandas as pd
import streamlit as st

from triage import insights
from triage.insights import InsightsError

MODEL_NAMES = {
    "logistic regression": "Logistic Regression",
    "naive bayes": "Naive Bayes",
    "linear svm": "Linear SVM",
    "dummy": "Baseline (always predicts the most common intent)",
}

LIMITATIONS = """
- This is a prototype on a public benchmark. It is unclear whether the messages
  came from real customers.
- The test set has equal class sizes, and the training sizes reflect how the
  dataset was built, not customer demand. Coverage and review rate on real
  traffic will differ.
- The dataset's labels may contain errors.
- With two problems in one message, the model picks one intent. Only a security
  sign in the second one is caught.
- This is not fraud detection. Some security messages are missed.
- The unsupported-request check matches words, not meaning.
- The six teams are our own invention. A real bank will organise differently.
"""


def score(value: float) -> str:
    return "" if pd.isna(value) else f"{value:.3f}"


def comparison_section() -> None:
    st.subheader("Model comparison")
    table = insights.model_comparison()
    start = insights.starting_point()
    stemmer = start["stemmer"]
    stemming = "no stemming" if stemmer == "none" else f"{stemmer} stemming"
    st.write(
        f"Starting point: lowercase, 1-{start['ngram_max']}-gram TF-IDF, {stemming}, "
        f"alpha {start['alpha']} (Logistic Regression; Naive Bayes and the SVM use "
        "their defaults). This is not the final pipeline."
    )
    compared = table[~table["final"]]
    st.table(
        [
            {
                "Model": MODEL_NAMES[row.model],
                "Macro-F1": score(row.macro_f1_mean),
                "Team accuracy": score(row.team_accuracy) or row.note,
            }
            for row in compared.itertuples()
        ]
    )
    final = table[table["final"]].iloc[0]
    st.write("Chosen pipeline:")
    left, right = st.columns(2)
    left.metric("Macro-F1", score(final["macro_f1_mean"]))
    right.metric("Team accuracy", score(final["team_accuracy"]))
    st.caption("Training data, 5-fold cross-validation.")


def curve_section() -> None:
    st.subheader("Routing curve")
    summary = insights.thresholds_summary()
    curve = insights.routing_curve()
    point = insights.chosen_point(curve, summary)

    x = alt.X(
        "wrong_team_rate:Q",
        title="Wrong team among auto-route eligible",
        axis=alt.Axis(format="%"),
    )
    y = alt.Y(
        "coverage:Q",
        title="Auto-route eligible share",
        axis=alt.Axis(format="%"),
    )
    tooltips = [
        alt.Tooltip("routing_threshold:Q", title="Routing threshold"),
        alt.Tooltip("wrong_team_rate:Q", title="Wrong team", format=".2%"),
        alt.Tooltip("coverage:Q", title="Share", format=".1%"),
    ]
    # order keeps the line following the threshold, since the wrong-team rate
    # does not fall steadily.
    line = (
        alt.Chart(curve)
        .mark_line()
        .encode(x=x, y=y, order="routing_threshold:Q", tooltip=tooltips)
    )
    target = (
        alt.Chart(pd.DataFrame({"wrong_team_rate": [summary["wrong_team_target"]]}))
        .mark_rule(strokeDash=[6, 4], color="gray")
        .encode(x=x)
    )
    chosen = (
        alt.Chart(point.to_frame().T.astype(float))
        .mark_point(size=120, filled=True, color="red")
        .encode(x=x, y=y, tooltip=tooltips)
    )
    st.altair_chart(line + target + chosen, width="stretch")
    st.caption(
        "Training data, out-of-fold. Each point is one routing threshold; the red "
        f"point is the chosen {summary['routing_threshold']:.3f} and the dashed "
        "line is the wrong-team target. Messages already marked Urgent (security "
        f"threshold {summary['security_threshold']:.2f}) or sent to Review by the "
        "checks before the team score are never routed. The share counts all "
        f"{summary['messages']:,} training messages."
    )


def thresholds_section() -> None:
    st.subheader("Thresholds and results")
    summary = insights.thresholds_summary()
    left, right = st.columns(2)
    left.metric("Security threshold", f"{summary['security_threshold']:.2f}")
    right.metric("Routing threshold", f"{summary['routing_threshold']:.3f}")
    caught, urgent, coverage, wrong = st.columns(4)
    caught.metric("Security caught", f"{summary['security_caught']:.1%}")
    caught.caption(f"Target: at least {summary['security_target']:.0%}")
    urgent.metric("Marked Urgent", f"{summary['urgent_share']:.1%}")
    coverage.metric("Auto-route eligible share", f"{summary['coverage']:.1%}")
    wrong.metric("Wrong team", f"{summary['wrong_team_rate']:.2%}")
    wrong.caption(f"Target: at most {summary['wrong_team_target']:.0%}")
    st.caption("Training data, out-of-fold.")


def stability_section() -> None:
    st.subheader("Stability")
    st.write(
        "Thresholds were chosen on four folds and measured on the fifth: the "
        "targets are not met on every fold."
    )
    st.dataframe(
        insights.stability(),
        hide_index=True,
        column_config={
            "fold": "Fold",
            "security_threshold": "Security threshold",
            "routing_threshold": "Routing threshold",
            "messages": "Messages",
            "coverage": st.column_config.NumberColumn(
                "Auto-route share", format="percent"
            ),
            "wrong_team_rate": st.column_config.NumberColumn(
                "Wrong team", format="percent"
            ),
            "security_caught": st.column_config.NumberColumn(
                "Security caught", format="percent"
            ),
            "urgent_share": st.column_config.NumberColumn(
                "Marked Urgent", format="percent"
            ),
            "security_auto_routed": st.column_config.NumberColumn(
                "Security auto-routed", format="percent"
            ),
        },
    )


MEASURES = {
    "macro_f1": "Intent macro-F1",
    "team_accuracy": "Team accuracy, before any review",
    "coverage": "Auto-route eligible share",
    "wrong_team_rate": "Wrong team among auto-route eligible",
    "security_caught": "Security messages marked Urgent",
    "security_auto_routed": "Security messages marked auto-route eligible",
    "oos_auto_routed": "Out-of-scope (CLINC150) marked auto-route eligible",
}

RULES = {
    "wrong_team_auto_routed": "Auto-route eligible with the wrong team "
    "(highest team score first, up to 10)",
    "security_auto_routed": "Security messages that were auto-route eligible (all)",
    "confident_wrong_intent": "Most confident wrong intents (up to 10)",
}

EQUAL_CLASSES = (
    "The test set has exactly 40 messages per intent, so shares on real traffic "
    "will differ."
)


def value(measure: str, number: float) -> str:
    """Macro-F1 is a score; every other measure is a share."""
    if pd.isna(number):
        return ""
    if measure == "macro_f1":
        return f"{number:.3f}"
    if measure in ("wrong_team_rate", "security_auto_routed"):
        return f"{number:.2%}"
    return f"{number:.1%}"


def bound(measure: str, number: float) -> str:
    """As 01 writes it: 0.87, 95%, 1.5%."""
    return f"{number:g}" if measure == "macro_f1" else f"{number * 100:g}%"


def expectations_section() -> None:
    st.header("Test results (frozen, run once)")
    metrics = insights.test_metrics()
    frozen = metrics["frozen"]
    st.write(
        f"One run on the official test set ({metrics['test']['messages']:,} "
        f"messages), on {frozen['run_date']}, at the commit tagged "
        f"`{frozen['tag']}` ({frozen['commit'][:7]}). Nothing was tuned after it. "
        "The expectations were written down before the run; they are not "
        "pass-or-fail gates."
    )
    table = insights.test_expectations()
    st.table(
        [
            {
                "Measure": MEASURES[row.measure],
                "Expected": f"{'at least' if row.direction == '>=' else 'at most'} "
                f"{bound(row.measure, row.bound)}",
                "Training (ours)": value(row.measure, row.training_ours) or "none",
                "Test": value(row.measure, row.test_value),
                "95% interval": f"{value(row.measure, row.ci_low)} to "
                f"{value(row.measure, row.ci_high)}",
                "Met": "yes" if row.met else "NOT MET",
            }
            for row in table.itertuples()
        ]
    )
    st.caption(
        "Training values are 5-fold cross-validation, from models fitted on about "
        "80% of the training data; the test model was fitted on all of it. "
        "Intervals: Wilson for shares, a bootstrap for macro-F1. " + EQUAL_CLASSES
    )
    test, dummy, other = metrics["test"], metrics["dummy"], metrics["sensitivity"]
    counts = test["status_counts"]
    st.write(
        f"Status counts: {counts['Urgent review']:,} Urgent review, "
        f"{counts['Review']:,} Review, {counts['Auto-route eligible']:,} "
        f"Auto-route eligible. Intent accuracy {test['accuracy']['value']:.1%}. "
        f"Baseline (always `{dummy['predicts']}`): accuracy "
        f"{dummy['accuracy']['value']:.1%}, team accuracy "
        f"{dummy['team_accuracy']['value']:.1%}. Sensitivity run (the 25 training "
        f"messages that match test messages kept in): macro-F1 "
        f"{other['macro_f1']['value']:.3f}, auto-route share "
        f"{other['coverage']['value']:.1%}."
    )


def team_section() -> None:
    st.subheader("Team confusion")
    table = insights.team_confusion().set_index("true_team")
    table.index.name = "True team"
    st.dataframe(table)
    st.caption(
        "Rows: the true team. Columns: the suggested team, before any review. "
        + EQUAL_CLASSES
    )


def calibration_section() -> None:
    st.subheader("Calibration")
    table = insights.calibration()
    diagonal = (
        alt.Chart(pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]}))
        .mark_line(strokeDash=[6, 4], color="gray")
        .encode(x="x:Q", y="y:Q")
    )
    points = (
        alt.Chart(table)
        .mark_line(point=True)
        .encode(
            x=alt.X(
                "mean_score:Q",
                title="Mean top-intent score in the bin",
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y(
                "accuracy:Q",
                title="Share whose top intent is right",
                axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 1]),
            ),
            tooltip=[
                alt.Tooltip("bin_low:Q", title="Bin from"),
                alt.Tooltip("bin_high:Q", title="Bin to"),
                alt.Tooltip("count:Q", title="Messages"),
                alt.Tooltip("accuracy:Q", title="Right", format=".1%"),
            ],
        )
    )
    st.altair_chart(diagonal + points, width="stretch")
    st.caption(
        "Test set, 10 equal-width bins of the top-intent score. Points above the "
        "dashed line mean the score understates how often the top intent is "
        "right. Scores are not probabilities."
    )


def failures_section() -> None:
    st.subheader("Failure examples")
    table = insights.failures()
    st.write("Chosen by rules fixed before the run, not picked by hand.")
    for rule, title in RULES.items():
        rows = table[table["rule"] == rule]
        with st.expander(f"{title}: {len(rows)}"):
            st.dataframe(
                rows.drop(columns="rule"),
                hide_index=True,
                column_config={
                    "message_id": "Id",
                    "text": "Message",
                    "true_intent": "True intent",
                    "predicted_intent": "Predicted intent",
                    "true_team": "True team",
                    "suggested_team": "Suggested team",
                    "top_intent_score": "Top intent score",
                    "team_score": "Team score",
                    "security_score": "Security score",
                    "status": "Status",
                    "reason": "Reason",
                },
            )


def oos_section() -> None:
    st.subheader("Out-of-scope messages (CLINC150)")
    oos = insights.test_metrics()["oos"]
    routed = oos["auto_routed"]
    st.write(
        f"{oos['messages']:,} requests that fit no Banking77 intent: "
        f"{routed['value']:.1%} were marked Auto-route eligible (95% interval "
        f"{routed['ci_low']:.1%} to {routed['ci_high']:.1%}; expected at most 10%)."
    )
    st.dataframe(
        insights.oos_reasons(),
        hide_index=True,
        column_config={"status": "Status", "reason": "Reason", "count": "Messages"},
    )
    st.caption("Used only for this check, never for training.")


st.title("Model Insights")

for section in (
    comparison_section,
    curve_section,
    thresholds_section,
    stability_section,
):
    try:
        section()
    except InsightsError as error:
        st.error(str(error))

for section in (
    expectations_section,
    team_section,
    calibration_section,
    failures_section,
    oos_section,
):
    try:
        section()
    except InsightsError as error:
        st.error(str(error))

st.subheader("Limitations")
st.markdown(LIMITATIONS)
