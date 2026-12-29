"""Choose the confidence needed before a plate is trusted without a second look.

A raw model score (including `plates.Candidate.probability`, which is only a
truncated relative beam share) is not a calibrated promise. Given held-out
labelled **independent evaluation tracks** (one entry per vehicle track, not
correlated frame readings of the same vehicle), `choose_threshold` evaluates a
predeclared, data-independent grid of fixed thresholds using simultaneous
one-sided Clopper-Pearson upper bounds with Bonferroni correction across the
grid, and selects the passing threshold with the highest coverage. If no
threshold qualifies, `threshold` is `None` and every plate goes to a person.

Key assumptions:
- Evaluation examples are independent, held-out vehicle tracks (not training
  data and not repeated frames from the same vehicle).
- Evaluation tracks are exchangeable / i.i.d. with deployment traffic; domain
  or covariate shift (new camera, lighting, weather, city) breaks the bound.
- Candidate thresholds are fixed before inspecting the calibration labels and
  scores (never chosen as sample quantiles of the calibration scores).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.stats import beta


def _validate_open_unit_interval(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not np.isfinite(value)
        or not (0.0 < value < 1.0)
    ):
        raise ValueError(f"{name} must be finite and strictly between 0 and 1")
    return float(value)


def _validate_scores_and_correct(scores, correct) -> tuple[np.ndarray, np.ndarray]:
    scores_arr = np.asarray(scores, dtype=float)
    correct_raw = np.asarray(correct)
    if scores_arr.ndim != 1 or correct_raw.ndim != 1 or scores_arr.shape != correct_raw.shape:
        raise ValueError("scores and correct must be 1-D and the same length")
    if not np.all(np.isfinite(scores_arr)):
        raise ValueError("scores must be finite")
    if correct_raw.size > 0 and correct_raw.dtype != np.bool_:
        raise ValueError("correct must be boolean")
    return scores_arr, correct_raw.astype(bool, copy=False)


def upper_bound(errors: int, n: int, delta: float) -> float:
    """One-sided Clopper-Pearson upper limit for an error rate at confidence 1 - delta."""
    if isinstance(errors, bool) or not isinstance(errors, (int, np.integer)):
        raise ValueError("errors must be an integer")
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ValueError("n must be an integer")
    errors = int(errors)
    n = int(n)
    if n < 0 or errors < 0 or errors > n:
        raise ValueError("must satisfy 0 <= errors <= n")
    delta = _validate_open_unit_interval(delta, "delta")
    if n == 0 or errors == n:
        return 1.0
    # beta.isf avoids precision loss in 1 - delta for very small delta.
    return float(beta.isf(delta, errors + 1, n - errors))


@dataclass(frozen=True)
class Gate:
    threshold: float | None
    target_error: float
    delta: float
    n_calibration: int
    n_trusted: int
    errors_trusted: int
    error_upper_bound: float

    @property
    def coverage(self) -> float:
        return self.n_trusted / self.n_calibration if self.n_calibration else 0.0

    def trusts(self, score: float) -> bool:
        return self.threshold is not None and bool(np.isfinite(score)) and score >= self.threshold

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "Gate":
        return Gate(**json.loads(Path(path).read_text(encoding="utf-8")))


CLOSED = Gate(None, 0.0, 0.0, 0, 0, 0, 1.0)


def choose_threshold(
    scores,
    correct,
    target_error: float = 0.01,
    delta: float = 0.05,
    grid_size: int = 20,
    thresholds=None,
) -> Gate:
    """Highest-coverage predeclared threshold whose error bound is <= `target_error`.

    Assumes `scores` and `correct` come from independent, held-out evaluation
    tracks representative of deployment. Rather than building a data-dependent
    quantile grid, this evaluates either the caller-supplied `thresholds` or a
    fixed linear grid on `[0, 1]` of length `grid_size`. Each threshold is
    checked with a one-sided Clopper-Pearson upper bound at Bonferroni level
    `delta / m` (where `m` is the number of unique fixed thresholds), giving
    simultaneous confidence `1 - delta` across the entire grid even when
    trusted sets overlap.

    Among passing thresholds, the one with the largest `n_trusted` (highest
    coverage) is returned, breaking ties in favor of the higher (more
    conservative) threshold.
    """
    target_error = _validate_open_unit_interval(target_error, "target_error")
    delta = _validate_open_unit_interval(delta, "delta")
    if thresholds is None:
        if isinstance(grid_size, bool) or not isinstance(grid_size, (int, np.integer)) or grid_size < 1:
            raise ValueError("grid_size must be a positive integer")
        grid = np.linspace(0.0, 1.0, int(grid_size))
    else:
        grid = np.asarray(thresholds, dtype=float)
        if grid.ndim != 1 or len(grid) == 0:
            raise ValueError("thresholds must be a non-empty 1-D sequence")
        if not np.all(np.isfinite(grid)):
            raise ValueError("thresholds must be finite")
        grid = np.unique(grid)

    scores_arr, correct_arr = _validate_scores_and_correct(scores, correct)
    n = len(scores_arr)
    best = Gate(None, target_error, delta, n, 0, 0, 1.0)
    if n == 0:
        return best

    per_test_delta = delta / len(grid)
    # Test from strictest to loosest without early stopping so a passing lower
    # threshold with more samples is still found; strict > breaks coverage ties
    # in favor of the higher (more conservative) threshold.
    for t in grid[::-1]:
        keep = scores_arr >= t
        kept = int(keep.sum())
        if kept == 0:
            continue
        errors = int((~correct_arr[keep]).sum())
        bound = upper_bound(errors, kept, per_test_delta)
        if bound <= target_error and kept > best.n_trusted:
            best = Gate(float(t), target_error, delta, n, kept, errors, bound)
    return best


def risk_coverage(scores, correct) -> list[tuple[float, float]]:
    """(share of plates trusted, wrong share among them) from strict to loose.

    Tied scores are grouped together because a threshold gate `score >= t`
    must either trust all plates at a given score or none of them.
    """
    scores_arr, correct_arr = _validate_scores_and_correct(scores, correct)
    n = len(scores_arr)
    if n == 0:
        return []
    order = np.argsort(-scores_arr, kind="stable")
    sorted_scores = scores_arr[order]
    wrong = ~correct_arr[order]
    group_ends = np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:])
    ends = np.append(group_ends, n - 1)
    cum_wrong = np.cumsum(wrong)[ends]
    counts = ends + 1
    return list(zip((counts / n).tolist(), (cum_wrong / counts).tolist()))
