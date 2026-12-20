"""The decision policy: each branch, the order of the checks, the security
wording and the contract's four examples. Test messages are never read."""

import json

import pytest

from banking_data.prepare import load_prepared
from triage import policy, train
from triage.predictor import Predictor
from triage.service import TriageService
from triage.teams import load_team_map

# Written before the rules were ever run. If one fails, tell the owner; do not
# change a message or a rule to make it pass.
SECURITY_MESSAGES = [
    "My card was stolen yesterday.",
    "I think there was a theft from my account.",
    "This looks like fraud.",
    "My account has been hacked.",
    "I think my card is compromised.",
    "There is an unauthorised payment on my account.",
    "There is an unauthorized charge on my statement.",
    "I lost my card.",
    "I've lost my bank card.",
    "I’ve lost my phone.",
    "My phone was lost on the train.",
    "My card has been lost.",
    "I didn't make this payment.",
    "I didn’t make this transaction.",
    "I did not make this purchase.",
    "I don't recognise this payment.",
    "I don’t recognize this charge.",
    "I do not recognise a transfer on my statement.",
    "Please freeze my card.",
    "Can you block my debit card?",
    "FREEZE MY CARD NOW",
    "Someone stole my card",
    "A thief took my wallet",
    "This charge is fraudulent",
    "I lost my mobile",
    "I didn't authorise this payment",
    "I was mugged last night",
]

NEAR_MISSES = [
    "I lost my receipt.",
    "How do I change my PIN?",
    "Can I block a transfer?",
    "Why is my card blocked?",
    "My PIN is blocked.",
    "I want to change my phone number.",
    "How do I order a new card?",
    "Can I freeze my account for a month?",
    "I recognised the payment, thanks.",
    "I made this payment yesterday but it is still pending.",
    "I lost track of my top-up.",
]

SECURITY = 0.22
ROUTING = 0.64


@pytest.fixture(scope="module")
def rules():
    return policy.load_rules()


@pytest.fixture(scope="module")
def made_up(rules):
    """A policy with fixed thresholds: no model and no saved file."""
    return policy.DecisionPolicy(rules, frozenset({"lost", "hack"}), SECURITY, ROUTING)


def decide(made_up, message="Where is it?", security=0.0, team=0.9, known=3):
    scores = {"lost": security / 2, "hack": security / 2}
    return made_up.decide(message, scores, team, known)


@pytest.mark.parametrize("message", SECURITY_MESSAGES)
def test_security_wording_is_urgent(made_up, message):
    assert decide(made_up, message).status == policy.URGENT


@pytest.mark.parametrize("message", NEAR_MISSES)
def test_near_miss_is_not_caught_by_the_rule(rules, message):
    assert rules.security_reason(message) is None


@pytest.mark.parametrize("message", ["", "   ", "a" * 1001])
def test_invalid_input(message):
    assert policy.invalid_reason(message)


def test_valid_input_at_the_limit():
    assert policy.invalid_reason("  " + "a" * 1000 + "  ") is None


def test_urgent_by_rule(made_up):
    result = decide(made_up, "My card was stolen")
    assert result == policy.Decision(policy.URGENT, "Mentions something stolen.")


def test_urgent_by_score(made_up):
    result = decide(made_up, security=0.22)
    assert result.status == policy.URGENT
    assert result.reason == "Security score 0.22 reaches the security threshold 0.22."
    assert decide(made_up, security=0.2199).status == policy.AUTO_ROUTE


@pytest.mark.parametrize(
    "message, known, reason",
    [
        ("Can I get a loan?", 3, "Asks about loans, which no team here handles."),
        ("Где моя карта?", 0, policy.LANGUAGE_REASON),
        ("qwzx vbnq", 0, policy.UNKNOWN_REASON),
        ("1234 ??", 0, policy.UNKNOWN_REASON),
    ],
)
def test_review_branches(made_up, message, known, reason):
    result = decide(made_up, message, known=known)
    assert result == policy.Decision(policy.REVIEW, reason)


def test_routing_threshold(made_up):
    low = decide(made_up, team=0.6399)
    assert low == policy.Decision(
        policy.REVIEW, "Team score 0.639 is below the routing threshold 0.640."
    )
    assert decide(made_up, team=0.64).status == policy.AUTO_ROUTE


def test_security_wins_over_everything(made_up):
    message = "My card was stolen, can I get a loan?"
    assert decide(made_up, message, team=0.99).status == policy.URGENT
    assert decide(made_up, "Да, fraud", team=0.99).status == policy.URGENT


def test_unsupported_wins_over_a_high_team_score(made_up):
    assert decide(made_up, "What is my credit limit?", team=0.99).status == (
        policy.REVIEW
    )


def test_a_score_is_cut_not_rounded():
    assert policy.shown(0.639999, 3) == "0.639"
    assert policy.shown(0.29, 2) == "0.29"


# The saved thresholds.


def test_thresholds_match_what_they_were_computed_from():
    saved = json.loads(policy.THRESHOLDS_PATH.read_text(encoding="utf-8"))
    assert saved["computed_from"] == policy.fingerprint()
    assert policy.load_decision_policy()


def test_every_team_row_is_final():
    assert {row.status for row in load_team_map().values()} == {"Final"}


def test_out_of_date_thresholds_are_refused(tmp_path, monkeypatch):
    saved = json.loads(policy.THRESHOLDS_PATH.read_text(encoding="utf-8"))
    saved["computed_from"]["teams_csv_sha256"] = "0" * 64
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(policy, "THRESHOLDS_PATH", path)
    with pytest.raises(policy.PolicyError, match="out of date"):
        policy.load_decision_policy()


def test_line_endings_do_not_change_a_fingerprint(tmp_path):
    (tmp_path / "lf").write_bytes(b"a\nb\n")
    (tmp_path / "crlf").write_bytes(b"a\r\nb\r\n")
    assert policy.text_sha256(tmp_path / "lf") == policy.text_sha256(tmp_path / "crlf")


# The real model: one fit on all training data, shared by the tests below.


@pytest.fixture(scope="module")
def service():
    data = load_prepared(policy.DATA_PATH)
    pipeline = train.build_pipeline().fit(data["text_raw"], data["intent"])
    predictor = Predictor(pipeline, "test", load_team_map())
    return TriageService(predictor, policy.load_decision_policy())


@pytest.mark.parametrize(
    "message, status",
    [
        ("Why is my transfer still pending?", policy.AUTO_ROUTE),
        ("My card was stolen and I also want to change my address", policy.URGENT),
        ("I want to freeze my card.", policy.URGENT),
        ("What's the weather?", policy.REVIEW),
    ],
)
def test_contract_examples(service, message, status):
    assert service.triage(message).status == status


def test_every_output_field(service):
    result = service.triage("Why is my transfer still pending?")
    assert result.predicted_intent == result.top_3_intents[0][0]
    assert len(result.top_3_intents) == 3
    assert result.final_team == result.suggested_team
    assert 0 < result.team_score <= 1
    assert result.reason and result.model_version == "test"


def test_invalid_message_is_a_result_not_an_error(service):
    result = service.triage("   ")
    assert (result.status, result.reason) == (policy.INVALID, "The message is empty.")
    assert result.suggested_team is None and result.final_team is None
