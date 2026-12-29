"""Standalone synthetic red-light mock-review simulation.

SIMULATION ONLY: This module is intentionally independent from ``anpr.video``,
``anpr.plates``, OCR models, network calls, payments, and real challans/fines.
No real traffic-signal state or multi-vehicle association data exists in the
video pipeline, so every decision here consumes explicit simulated inputs and
fails closed when evidence is missing, ambiguous, late, or contradictory.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from typing import Literal

SIMULATION_NOTICE = (
    "SIMULATION ONLY: synthetic mock-review demo; independent of real video; "
    "no real fines, no payments, no network, no files written."
)

SignalState = Literal["red", "amber", "green", "unknown"]
AssociationState = Literal["known", "uncertain"]
AssessmentStatus = Literal["eligible_for_mock_review", "rejected"]
CaseStatus = Literal[
    "rejected",
    "eligible_for_mock_review",
    "approved_mock_review",
    "challenged",
    "dismissed",
    "upheld_mock_review",
]
AppealDecision = Literal["dismissed", "upheld_mock_review"]

VALID_SIGNAL_STATES = frozenset({"red", "amber", "green", "unknown"})
VALID_ASSOCIATION_STATES = frozenset({"known", "uncertain"})


def _is_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _require_text(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class SignalObservation:
    """Explicit simulated traffic-signal observation at one timestamp."""

    time_s: float
    state: SignalState


@dataclass(frozen=True)
class TrackObservation:
    """Explicit simulated stop-line observation for a single vehicle track.

    Convention: ``signed_distance_m < 0`` is before (approaching) the stop line
    and ``signed_distance_m > 0`` is past the stop line.
    """

    time_s: float
    track_id: str
    signed_distance_m: float
    association: AssociationState = "known"
    overlapping_tracks: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlateCandidate:
    """Manual-review plate reading supplied to the simulation."""

    text: str
    readable: bool
    source: str = "manual_review"


@dataclass(frozen=True)
class CrossingAssessment:
    """Fail-closed outcome of evaluating simulated crossing evidence."""

    status: AssessmentStatus
    reasons: tuple[str, ...]
    track_id: str | None = None
    plate_text: str | None = None
    before_distance_m: float | None = None
    after_distance_m: float | None = None
    simulation_only: bool = True


@dataclass(frozen=True)
class CaseEvent:
    """In-memory audit entry for a simulated mock-review case."""

    action: str
    actor: str
    status: CaseStatus
    note: str


@dataclass
class MockReviewCase:
    """In-memory state machine for a simulated mock-review case."""

    case_id: str
    assessment: CrossingAssessment
    status: CaseStatus = field(init=False)
    initial_reviewer: str | None = field(default=None, init=False)
    appeal_reviewer: str | None = field(default=None, init=False)
    challenge_reason: str | None = field(default=None, init=False)
    events: list[CaseEvent] = field(default_factory=list, init=False)
    simulation_only: bool = True
    notice: str = SIMULATION_NOTICE

    def __post_init__(self) -> None:
        self.case_id = _require_text(self.case_id, "case_id")
        if self.assessment.status == "eligible_for_mock_review":
            self.status = "eligible_for_mock_review"
            self.events.append(
                CaseEvent(
                    action="assessed",
                    actor="simulation",
                    status=self.status,
                    note=f"SIMULATION: track={self.assessment.track_id} plate={self.assessment.plate_text}",
                )
            )
        else:
            self.status = "rejected"
            self.events.append(
                CaseEvent(
                    action="rejected",
                    actor="simulation",
                    status=self.status,
                    note="; ".join(self.assessment.reasons) or "rejected",
                )
            )

    def approve_for_mock_review(self, reviewer_id: str, note: str = "") -> None:
        """Reviewer 1 approves the case for mock review only (never a real fine)."""
        reviewer = _require_text(reviewer_id, "reviewer_id")
        if self.status != "eligible_for_mock_review":
            raise ValueError(f"cannot approve case in status {self.status!r}")
        self.initial_reviewer = reviewer
        self.status = "approved_mock_review"
        detail = note.strip() or "mock review only; no real fine issued"
        self.events.append(
            CaseEvent("approved_mock_review", reviewer, self.status, detail)
        )

    def challenge(self, challenger_id: str, reason: str) -> None:
        """File a single challenge (e.g., wrong vehicle) on an approved mock case."""
        challenger = _require_text(challenger_id, "challenger_id")
        clean_reason = _require_text(reason, "reason")
        if self.status == "challenged":
            raise ValueError("duplicate challenge: case is already challenged")
        if self.status != "approved_mock_review":
            raise ValueError(f"cannot challenge case in status {self.status!r}")
        self.challenge_reason = clean_reason
        self.status = "challenged"
        self.events.append(
            CaseEvent("challenged", challenger, self.status, clean_reason)
        )

    def decide_appeal(
        self,
        reviewer_id: str,
        decision: AppealDecision,
        note: str = "",
    ) -> None:
        """Independent second reviewer decides a challenged mock-review case."""
        reviewer = _require_text(reviewer_id, "reviewer_id")
        if decision not in ("dismissed", "upheld_mock_review"):
            raise ValueError(f"invalid appeal decision: {decision!r}")
        if self.status != "challenged":
            raise ValueError(f"cannot decide appeal in status {self.status!r}")
        if self.initial_reviewer is not None and reviewer == self.initial_reviewer:
            raise ValueError("same reviewer cannot decide appeal")
        self.appeal_reviewer = reviewer
        self.status = decision
        detail = note.strip() or f"appeal {decision} (simulation only)"
        self.events.append(
            CaseEvent(f"appeal_{decision}", reviewer, self.status, detail)
        )


def _reject(*reasons: str, track_id: str | None = None) -> CrossingAssessment:
    return CrossingAssessment(status="rejected", reasons=tuple(reasons), track_id=track_id)


def assess_simulated_crossing(
    track_observations: Sequence[TrackObservation],
    signal_observations: Sequence[SignalObservation],
    plate_candidate: PlateCandidate | None,
    *,
    max_signal_lag_s: float = 0.5,
) -> CrossingAssessment:
    """Decide whether synthetic observations qualify for mock review only.

    Fails closed unless all conditions hold:
    - At least two valid, strictly time-ordered track observations for one
      consistent track ID with known association (no uncertain overlaps).
    - Signed distances cross strictly from before (< 0) to past (> 0) the stop
      line without moving back across it.
    - At least two valid, time-ordered signal observations cover the before and
      after crossing observations within ``max_signal_lag_s`` with stable ``red``
      and no unknown, late, missing, or contradictory states in the crossing window.
    - A readable plate candidate came from ``manual_review``.
    """
    if not _is_finite_number(max_signal_lag_s) or float(max_signal_lag_s) < 0.0:
        raise ValueError("max_signal_lag_s must be finite and non-negative")
    lag_limit = float(max_signal_lag_s)

    if len(track_observations) < 2:
        return _reject("missing_track_observations")

    track_ids: set[str] = set()
    prev_t: float | None = None
    for obs in track_observations:
        if not _is_finite_number(obs.time_s) or not _is_finite_number(obs.signed_distance_m):
            return _reject("invalid_track_observation")
        if not isinstance(obs.track_id, str) or not obs.track_id.strip():
            return _reject("missing_track_id")
        if obs.association not in VALID_ASSOCIATION_STATES:
            return _reject("invalid_association_state", track_id=obs.track_id)
        if obs.association != "known":
            return _reject("uncertain_track_association", track_id=obs.track_id)
        t = float(obs.time_s)
        if prev_t is not None and t <= prev_t:
            return _reject("contradictory_track_timeline", track_id=obs.track_id)
        prev_t = t
        track_ids.add(obs.track_id.strip())

    if len(track_ids) != 1:
        return _reject("inconsistent_track_association")
    track_id = next(iter(track_ids))

    # Require a single monotonic crossing from negative (< 0) to positive (> 0).
    first_positive_idx: int | None = None
    last_negative_before_idx: int | None = None
    for idx, obs in enumerate(track_observations):
        dist = float(obs.signed_distance_m)
        if dist < 0.0 and first_positive_idx is None:
            last_negative_before_idx = idx
        elif dist > 0.0 and first_positive_idx is None:
            if last_negative_before_idx is None:
                return _reject("no_crossing", track_id=track_id)
            first_positive_idx = idx
        elif first_positive_idx is not None and dist <= 0.0:
            return _reject("contradictory_track_crossing", track_id=track_id)

    if last_negative_before_idx is None or first_positive_idx is None:
        return _reject("no_crossing", track_id=track_id)

    before = track_observations[last_negative_before_idx]
    after = track_observations[first_positive_idx]

    if len(signal_observations) < 2:
        return _reject("missing_signal_observations", track_id=track_id)

    prev_sig_t: float | None = None
    seen_state_by_t: dict[float, str] = {}
    for sig in signal_observations:
        if not _is_finite_number(sig.time_s):
            return _reject("invalid_signal_observation", track_id=track_id)
        if sig.state not in VALID_SIGNAL_STATES:
            return _reject("invalid_signal_state", track_id=track_id)
        st = float(sig.time_s)
        if prev_sig_t is not None and st < prev_sig_t:
            return _reject("contradictory_signal_timeline", track_id=track_id)
        if st in seen_state_by_t and seen_state_by_t[st] != sig.state:
            return _reject("contradictory_signal_observations", track_id=track_id)
        seen_state_by_t[st] = sig.state
        prev_sig_t = st

    before_t = float(before.time_s)
    after_t = float(after.time_s)
    before_matches = [s for s in signal_observations if abs(float(s.time_s) - before_t) <= lag_limit]
    after_matches = [s for s in signal_observations if abs(float(s.time_s) - after_t) <= lag_limit]
    if not before_matches or not after_matches:
        return _reject("late_or_missing_signal_observation", track_id=track_id)

    # Ensure two distinct observation timestamps support before and after.
    if not any(float(sb.time_s) < float(sa.time_s) for sb in before_matches for sa in after_matches):
        return _reject("missing_distinct_signal_observations", track_id=track_id)

    window_signals = [
        s
        for s in signal_observations
        if before_t - lag_limit <= float(s.time_s) <= after_t + lag_limit
    ]
    states = {s.state for s in window_signals}
    if "unknown" in states:
        return _reject("signal_unknown", track_id=track_id)
    if len(states) != 1:
        return _reject("contradictory_signal_observations", track_id=track_id)
    if next(iter(states)) != "red":
        return _reject("signal_not_red", track_id=track_id)

    if plate_candidate is None:
        return _reject("missing_plate_candidate", track_id=track_id)
    if plate_candidate.source != "manual_review":
        return _reject("plate_not_from_manual_review", track_id=track_id)
    if (
        not plate_candidate.readable
        or not isinstance(plate_candidate.text, str)
        or not plate_candidate.text.strip()
        or any(ord(ch) < 32 or ord(ch) > 126 for ch in plate_candidate.text)
    ):
        return _reject("plate_unreadable", track_id=track_id)

    return CrossingAssessment(
        status="eligible_for_mock_review",
        reasons=(),
        track_id=track_id,
        plate_text=plate_candidate.text.strip(),
        before_distance_m=float(before.signed_distance_m),
        after_distance_m=float(after.signed_distance_m),
        simulation_only=True,
    )


def run_demo() -> MockReviewCase:
    """Run a deterministic synthetic mock-review lifecycle demo in memory."""
    track = (
        TrackObservation(time_s=10.0, track_id="SIM-T1", signed_distance_m=-2.5, association="known"),
        TrackObservation(time_s=11.0, track_id="SIM-T1", signed_distance_m=1.8, association="known"),
    )
    signals = (
        SignalObservation(time_s=10.0, state="red"),
        SignalObservation(time_s=11.0, state="red"),
    )
    plate = PlateCandidate(text="SIM00AA0001", readable=True, source="manual_review")
    assessment = assess_simulated_crossing(track, signals, plate)
    case = MockReviewCase(case_id="SIM-CASE-001", assessment=assessment)
    case.approve_for_mock_review("reviewer-1", note="mock review approval only")
    case.challenge("citizen-sim", reason="wrong vehicle claimed in simulation")
    case.decide_appeal("reviewer-2", "dismissed", note="second reviewer dismissed mock case")
    return case


def format_demo(case: MockReviewCase) -> str:
    """Format the synthetic demo as concise, clearly marked simulation output."""
    lines = [
        "[SIMULATION] Mock Red-Light Review Demo",
        f"[SIMULATION] Notice: {case.notice}",
        f"[SIMULATION] Case {case.case_id} | Track {case.assessment.track_id} | Plate {case.assessment.plate_text}",
        (
            f"[SIMULATION] Crossing: {case.assessment.before_distance_m:+.1f}m -> "
            f"{case.assessment.after_distance_m:+.1f}m on stable red"
        ),
    ]
    for step, event in enumerate(case.events, start=1):
        lines.append(
            f"[SIMULATION] {step}. {event.action} by {event.actor} -> {event.status} ({event.note})"
        )
    lines.append(f"[SIMULATION] Final status: {case.status} (mock only; no real fine)")
    return "\n".join(lines)


def main() -> None:
    print(format_demo(run_demo()))


if __name__ == "__main__":
    main()
