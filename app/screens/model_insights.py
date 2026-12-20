"""Model Insights: what the saved training results say. This file only draws.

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

st.subheader("Limitations")
st.markdown(LIMITATIONS)

st.subheader("Test results")
st.info(
    "Test results against expectations, the 6x6 team confusion matrix and failure "
    "examples: added after the frozen test run in S11."
)
