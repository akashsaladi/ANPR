"""Synthetic tests for standalone anpr.review mock-review simulation."""

from __future__ import annotations

import subprocess
import sys

import pytest

from anpr.review import (
    MockReviewCase,
    PlateCandidate,
    SignalObservation,
    TrackObservation,
    assess_simulated_crossing,
    format_demo,
    run_demo,
)


def _valid_track() -> tuple[TrackObservation, ...]:
    return (
        TrackObservation(time_s=10.0, track_id="SIM-T1", signed_distance_m=-2.0, association="known"),
        TrackObservation(time_s=11.0, track_id="SIM-T1", signed_distance_m=1.5, association="known"),
    )


def _valid_signals() -> tuple[SignalObservation, ...]:
    return (
        SignalObservation(time_s=10.0, state="red"),
        SignalObservation(time_s=11.0, state="red"),
    )


def _valid_plate() -> PlateCandidate:
    return PlateCandidate(text="SIM00AA0001", readable=True, source="manual_review")


def test_valid_red_light_crossing_qualifies_for_mock_review():
    result = assess_simulated_crossing(_valid_track(), _valid_signals(), _valid_plate())
    assert result.status == "eligible_for_mock_review"
    assert result.reasons == ()
    assert result.simulation_only is True
    assert result.track_id == "SIM-T1"
    assert result.plate_text == "SIM00AA0001"
    assert result.before_distance_m == -2.0
    assert result.after_distance_m == 1.5


def test_overlapping_vehicles_with_uncertain_association_fail_closed():
    track = (
        TrackObservation(
            time_s=10.0,
            track_id="SIM-T1",
            signed_distance_m=-2.0,
            association="uncertain",
            overlapping_tracks=("SIM-T2",),
        ),
        TrackObservation(
            time_s=11.0,
            track_id="SIM-T1",
            signed_distance_m=1.5,
            association="uncertain",
            overlapping_tracks=("SIM-T2",),
        ),
    )
    result = assess_simulated_crossing(track, _valid_signals(), _valid_plate())
    assert result.status == "rejected"
    assert "uncertain_track_association" in result.reasons


def test_inconsistent_track_id_fails_closed():
    track = (
        TrackObservation(time_s=10.0, track_id="SIM-T1", signed_distance_m=-2.0),
        TrackObservation(time_s=11.0, track_id="SIM-T2", signed_distance_m=1.5),
    )
    result = assess_simulated_crossing(track, _valid_signals(), _valid_plate())
    assert result.status == "rejected"
    assert "inconsistent_track_association" in result.reasons


def test_green_and_unknown_signals_fail_closed():
    green = (
        SignalObservation(time_s=10.0, state="green"),
        SignalObservation(time_s=11.0, state="green"),
    )
    res_green = assess_simulated_crossing(_valid_track(), green, _valid_plate())
    assert res_green.status == "rejected"
    assert "signal_not_red" in res_green.reasons

    unknown = (
        SignalObservation(time_s=10.0, state="unknown"),
        SignalObservation(time_s=11.0, state="unknown"),
    )
    res_unknown = assess_simulated_crossing(_valid_track(), unknown, _valid_plate())
    assert res_unknown.status == "rejected"
    assert "signal_unknown" in res_unknown.reasons


def test_no_crossing_and_contradictory_crossing_fail_closed():
    stay_before = (
        TrackObservation(time_s=10.0, track_id="SIM-T1", signed_distance_m=-3.0),
        TrackObservation(time_s=11.0, track_id="SIM-T1", signed_distance_m=-0.2),
    )
    res_before = assess_simulated_crossing(stay_before, _valid_signals(), _valid_plate())
    assert res_before.status == "rejected"
    assert "no_crossing" in res_before.reasons

    back_and_forth = (
        TrackObservation(time_s=10.0, track_id="SIM-T1", signed_distance_m=-1.5),
        TrackObservation(time_s=10.5, track_id="SIM-T1", signed_distance_m=1.2),
        TrackObservation(time_s=11.0, track_id="SIM-T1", signed_distance_m=-0.5),
    )
    res_back = assess_simulated_crossing(back_and_forth, _valid_signals(), _valid_plate())
    assert res_back.status == "rejected"
    assert "contradictory_track_crossing" in res_back.reasons


def test_missing_late_and_contradictory_observations_fail_closed():
    assert assess_simulated_crossing(_valid_track(), (), _valid_plate()).status == "rejected"
    assert assess_simulated_crossing((), _valid_signals(), _valid_plate()).status == "rejected"

    late = (
        SignalObservation(time_s=10.0, state="red"),
        SignalObservation(time_s=13.0, state="red"),
    )
    res_late = assess_simulated_crossing(_valid_track(), late, _valid_plate(), max_signal_lag_s=0.5)
    assert res_late.status == "rejected"
    assert "late_or_missing_signal_observation" in res_late.reasons

    contradictory = (
        SignalObservation(time_s=10.0, state="red"),
        SignalObservation(time_s=10.5, state="green"),
        SignalObservation(time_s=11.0, state="red"),
    )
    res_contra = assess_simulated_crossing(_valid_track(), contradictory, _valid_plate())
    assert res_contra.status == "rejected"
    assert "contradictory_signal_observations" in res_contra.reasons

    duplicate_conflict = (
        SignalObservation(time_s=10.0, state="red"),
        SignalObservation(time_s=10.0, state="amber"),
        SignalObservation(time_s=11.0, state="red"),
    )
    res_dup = assess_simulated_crossing(_valid_track(), duplicate_conflict, _valid_plate())
    assert res_dup.status == "rejected"
    assert "contradictory_signal_observations" in res_dup.reasons


def test_plate_must_be_readable_and_from_manual_review():
    unreadable = PlateCandidate(text="SIM00AA0001", readable=False, source="manual_review")
    assert assess_simulated_crossing(_valid_track(), _valid_signals(), unreadable).status == "rejected"

    auto_only = PlateCandidate(text="SIM00AA0001", readable=True, source="auto_ocr")
    assert assess_simulated_crossing(_valid_track(), _valid_signals(), auto_only).status == "rejected"

    assert assess_simulated_crossing(_valid_track(), _valid_signals(), None).status == "rejected"


def test_same_reviewer_cannot_decide_appeal():
    case = MockReviewCase("SIM-CASE-1", assess_simulated_crossing(_valid_track(), _valid_signals(), _valid_plate()))
    case.approve_for_mock_review("reviewer-1")
    case.challenge("citizen-1", "wrong vehicle")

    with pytest.raises(ValueError, match="same reviewer"):
        case.decide_appeal("reviewer-1", "dismissed")
    assert case.status == "challenged"

    case.decide_appeal("reviewer-2", "dismissed")
    assert case.status == "dismissed"


def test_duplicate_challenge_and_invalid_case_transitions():
    rejected = assess_simulated_crossing(_valid_track(), (), _valid_plate())
    rejected_case = MockReviewCase("SIM-CASE-REJ", rejected)
    assert rejected_case.status == "rejected"
    with pytest.raises(ValueError):
        rejected_case.approve_for_mock_review("reviewer-1")

    case = MockReviewCase("SIM-CASE-2", assess_simulated_crossing(_valid_track(), _valid_signals(), _valid_plate()))
    with pytest.raises(ValueError):
        case.challenge("citizen-1", "too early")
    with pytest.raises(ValueError):
        case.decide_appeal("reviewer-2", "dismissed")

    case.approve_for_mock_review("reviewer-1")
    with pytest.raises(ValueError):
        case.approve_for_mock_review("reviewer-1")

    case.challenge("citizen-1", "wrong vehicle")
    with pytest.raises(ValueError, match="duplicate challenge"):
        case.challenge("citizen-1", "wrong vehicle again")

    case.decide_appeal("reviewer-2", "dismissed")
    with pytest.raises(ValueError):
        case.decide_appeal("reviewer-3", "upheld_mock_review")
    with pytest.raises(ValueError):
        case.challenge("citizen-1", "after dismissal")


def test_demo_is_deterministic_and_clearly_marked_simulation():
    case1 = run_demo()
    case2 = run_demo()
    out1 = format_demo(case1)
    out2 = format_demo(case2)
    assert out1 == out2
    assert case1.status == "dismissed"
    assert "SIMULATION" in out1
    assert "no real fine" in out1.lower()
    assert "wrong vehicle" in out1.lower()

    proc = subprocess.run(
        [sys.executable, "-m", "anpr.review"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == out1
