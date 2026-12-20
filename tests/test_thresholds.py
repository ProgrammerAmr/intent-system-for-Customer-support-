"""How the two thresholds are chosen, on small made-up arrays. The full run is
never part of the tests."""

import numpy as np
import pytest

from triage import thresholds
from triage.thresholds import Scored


def scored(security=(), team=(), wrong=(), is_security=(), rule=(), size=None):
    """Arrays of one length; anything not given is zero or False."""
    size = size or max(len(security), len(team))

    def array(values, kind):
        return np.array(values, dtype=kind) if len(values) else np.zeros(size, kind)

    return Scored(
        fold=np.zeros(size, int),
        security_score=array(security, float),
        team_score=array(team, float),
        wrong_team=array(wrong, bool),
        is_security=array(is_security, bool),
        rule_fired=array(rule, bool),
        review_reason=np.full(size, ""),
    )


def test_security_takes_the_highest_value_that_catches_enough():
    # 4 security messages; 75% must be caught, so the third highest score decides.
    data = scored(security=[0.9, 0.5, 0.305, 0.1, 0.8], is_security=[1, 1, 1, 1, 0])
    assert thresholds.choose_security_threshold(data, 0.75) == 0.30


def test_the_wording_rule_counts_even_with_a_low_score():
    data = scored(security=[0.9, 0.0], is_security=[1, 1], rule=[0, 1])
    assert thresholds.choose_security_threshold(data, 1.0) == 0.90


def test_routing_takes_the_most_coverage_within_the_limit():
    data = scored(team=[0.9, 0.8, 0.7, 0.6], wrong=[0, 0, 0, 1])
    # Above 0.600 the wrong message is out; 0.700 is the highest equal choice.
    assert thresholds.choose_routing_threshold(data, 0.5, 0.01) == 0.700


def test_routing_looks_past_a_bad_stretch():
    # The rate is 100% at the top and falls again as correct messages join.
    data = scored(team=[0.9] + [0.5] * 9, wrong=[1] + [0] * 9)
    assert thresholds.choose_routing_threshold(data, 0.5, 0.1) == 0.500


def test_urgent_messages_are_set_aside_before_routing():
    data = scored(team=[0.9, 0.6], wrong=[1, 0], rule=[1, 0])
    assert thresholds.choose_routing_threshold(data, 0.5, 0.01) == 0.600


def test_no_value_that_meets_the_target_is_an_error():
    data = scored(team=[1.0], wrong=[1])
    with pytest.raises(ValueError, match="routing"):
        thresholds.choose_routing_threshold(data, 0.5, 0.01)


def test_measures():
    data = scored(
        security=[0.9, 0.0, 0.0, 0.0],
        team=[0.9, 0.9, 0.9, 0.1],
        wrong=[0, 0, 1, 0],
        is_security=[1, 1, 0, 0],
    )
    assert thresholds.measure(data, 0.5, 0.5) == {
        "messages": 4,
        "coverage": 0.5,
        "wrong_team_rate": 0.5,
        "security_caught": 0.5,
        "urgent_share": 0.25,
        "security_auto_routed": 0.5,
    }
