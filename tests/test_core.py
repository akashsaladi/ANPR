"""Synthetic tests for anpr.plates, anpr.fuse, and anpr.calibrate."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import beta

from anpr.calibrate import CLOSED, Gate, choose_threshold, risk_coverage, upper_bound
from anpr.fuse import FLOOR, PlateVote, Reading
from anpr.plates import (
    ALPHABET,
    FORMATS,
    INDEX,
    PAD,
    SERIES_LETTERS,
    SLOTS,
    STATE_CODES,
    clean,
    decode,
    greedy,
    is_valid,
    parse,
    pretty,
)


def _log_probs_for(text: str, *, peak: float = 0.0, other: float = -8.0) -> np.ndarray:
    """Create deterministic (SLOTS, len(ALPHABET)) log-scores peaking at `text`."""
    padded = text.ljust(SLOTS, PAD)
    assert len(padded) == SLOTS
    lp = np.full((SLOTS, len(ALPHABET)), other, dtype=float)
    for slot, ch in enumerate(padded):
        lp[slot, INDEX[ch]] = peak
    return lp


# ---------------------------------------------------------------------------
# plates.py
# ---------------------------------------------------------------------------


def test_alphabet_and_format_lengths_agree_with_slots():
    assert SLOTS == 10
    assert len(ALPHABET) == 37
    assert "I" not in SERIES_LETTERS and "O" not in SERIES_LETTERS
    assert all(len(f.slots) <= SLOTS for f in FORMATS)
    # Every standard length (7..10) and bharat length (9..10) produced by FORMATS parses.
    sample_by_format = [
        "DL11234",     # standard 2+1+0+4 = 7
        "DL1C1234",    # standard 2+1+1+4 = 8
        "MH121234",    # standard 2+2+0+4 = 8
        "MH12A1234",   # standard 2+2+1+4 = 9
        "DL1CA1234",   # standard 2+1+2+4 = 9
        "MH12AB1234",  # standard 2+2+2+4 = 10
        "DL1CAB1234",  # standard 2+1+3+4 = 10
        "22BH1234A",   # bharat   2+2+4+1 = 9
        "22BH1234AB",  # bharat   2+2+4+2 = 10
    ]
    for plate in sample_by_format:
        assert is_valid(plate), plate
        decoded = decode(_log_probs_for(plate), k=3)
        assert decoded and decoded[0].text == plate

    # Lengths > SLOTS must be rejected by parse so it matches the decoder.
    assert parse("MH12ABC1234") is None
    assert not is_valid("MH12ABC1234")
    assert parse("22BH1234ABC") is None


def test_parse_rejects_invalid_codes_letters_newlines_and_unicode():
    assert parse("XX12AB1234") is None
    assert parse("MH12IA1234") is None
    assert parse("MH12OA1234") is None
    assert parse("22BH1234I") is None
    assert parse("22BH1234O") is None
    assert parse("22BH1234") is None
    assert parse("AP39TV1234\n") is None
    assert parse("AP\u0663\u0669TV\u0661\u0662\u0663\u0664") is None
    for code in STATE_CODES:
        assert parse(f"{code}01AB1234") is not None


def test_clean_and_pretty():
    assert clean("ap-39 tv 1234") == "AP39TV1234"
    assert clean("IND AP39TV1234") == "AP39TV1234"
    assert clean("ind-22-bh-1234-ab") == "22BH1234AB"
    assert clean("IND") == "IND"
    # Remainder exceeds SLOTS, so IND prefix must not be stripped.
    assert clean("INDMH12ABC1234") == "INDMH12ABC1234"
    assert pretty("AP39TV1234") == "AP 39 TV 1234"
    assert pretty("MH121234") == "MH 12 1234"
    assert pretty("22BH1234AB") == "22 BH 1234 AB"
    assert pretty("NOTVALID") == "NOTVALID"


def test_decode_corrects_digit_letter_confusions():
    # Greedy reads O instead of 0 and I instead of 1 in digit slots.
    lp = _log_probs_for("AP39TV1234", peak=-0.2, other=-10.0)
    lp[2, INDEX["O"]] = -0.1  # beats '3' in greedy
    lp[6, INDEX["I"]] = -0.1  # beats '1' in greedy
    assert greedy(lp) != "AP39TV1234"
    cands = decode(lp, k=3)
    assert cands[0].text == "AP39TV1234"
    assert is_valid(cands[0].text)


def test_decode_candidate_probability_is_truncated_beam_share():
    # Make many digits almost tied in slot 9 so k=1 ignores competing valid plates
    # within the same format, proving `probability` depends on k.
    lp = _log_probs_for("MH12AB1234", peak=0.0, other=-20.0)
    for d in "0123456789":
        lp[9, INDEX[d]] = 0.0
    p1 = decode(lp, k=1)[0].probability
    p5 = decode(lp, k=5)[0].probability
    assert p1 > p5
    assert np.isclose(p5, 0.2, atol=1e-2) or p5 < 0.5


def test_decode_all_impossible_returns_empty_and_bad_inputs_raise():
    all_neg_inf = np.full((SLOTS, len(ALPHABET)), -np.inf)
    assert decode(all_neg_inf) == []

    # Impossible required slot (last digit slot).
    bad_slot = _log_probs_for("MH12AB1234")
    bad_slot[9, :] = -np.inf
    assert decode(bad_slot) == []

    # Impossible state pairs AND impossible BH marker.
    no_prefix = _log_probs_for("MH12AB1234")
    no_prefix[0, :] = -np.inf
    no_prefix[1, :] = -np.inf
    no_prefix[2, INDEX["B"]] = -np.inf
    assert decode(no_prefix) == []

    # Invalid inputs raise ValueError cleanly.
    with_nan = _log_probs_for("MH12AB1234")
    with_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        decode(with_nan)
    with pytest.raises(ValueError, match="NaN"):
        greedy(with_nan)

    with_posinf = _log_probs_for("MH12AB1234")
    with_posinf[0, 0] = np.inf
    with pytest.raises(ValueError, match="\\+inf"):
        decode(with_posinf)
    with pytest.raises(ValueError, match="\\+inf"):
        greedy(with_posinf)

    with pytest.raises(ValueError):
        decode(np.zeros((SLOTS - 1, len(ALPHABET))))
    with pytest.raises(ValueError):
        greedy(np.zeros((SLOTS, len(ALPHABET) - 1)))
    with pytest.raises(ValueError):
        decode(_log_probs_for("MH12AB1234"), k=0)
    with pytest.raises(ValueError):
        decode(_log_probs_for("MH12AB1234"), k=True)


# ---------------------------------------------------------------------------
# fuse.py
# ---------------------------------------------------------------------------


def test_fuse_clear_frames_outvote_bad_reading_and_floor_prevents_veto():
    vote = PlateVote(effective_views=4.0)
    good = _log_probs_for("AP39TV1234", peak=0.0, other=-5.0)
    # Confident mistake with -inf on the true char gets floored to FLOOR.
    bad = _log_probs_for("AP39TV9999", peak=0.0, other=-np.inf)
    vote.add(0, good, quality=1.0)
    vote.add(1, good, quality=1.0)
    vote.add(2, good, quality=1.0)
    vote.add(3, bad, quality=0.5)

    res = vote.result(k=3)
    assert res[0].text == "AP39TV1234"
    assert np.isfinite(vote.fused()).all()
    assert vote.agreement("AP39TV1234") == pytest.approx(0.75)
    assert vote.agreement("AP39TV9999") == pytest.approx(0.25)


def test_fuse_weight_cap_and_empty_behavior():
    vote = PlateVote(effective_views=2.5)
    assert vote.fused() is None
    assert vote.result() == []
    assert vote.agreement("AP39TV1234") == 0.0

    ones = np.full((SLOTS, len(ALPHABET)), -1.0)
    for frame in range(5):
        vote.add(frame, ones, quality=0.8)
    # Every entry is -1.0, so weighted sum equals -min(effective_views, n) = -2.5.
    assert np.allclose(vote.fused(), -2.5)


def test_fuse_rejects_duplicate_frames_including_pruned():
    vote = PlateVote(max_readings=2)
    lp = _log_probs_for("MH12AB1234")
    vote.add(1, lp, quality=0.2)
    with pytest.raises(ValueError, match="duplicate frame"):
        vote.add(1, lp, quality=0.9)

    vote.add(2, lp, quality=0.8)
    vote.add(3, lp, quality=0.9)  # prunes frame 1
    assert [r.frame for r in vote.readings] == [2, 3]
    with pytest.raises(ValueError, match="duplicate frame"):
        vote.add(1, lp, quality=1.0)


def test_fuse_pruning_avoids_array_equality_bug_and_keeps_best_quality():
    vote = PlateVote(max_readings=3)
    # Put lowest quality in the middle and last positions, and also verify a
    # pre-populated reading list with different arrays can be pruned cleanly.
    lp_a = _log_probs_for("MH12AB1234")
    lp_b = _log_probs_for("AP39TV1234")
    lp_c = _log_probs_for("DL1CAB1234")
    lp_d = _log_probs_for("KA01MN4321")
    vote.add(10, lp_a, quality=0.9)
    vote.add(11, lp_b, quality=0.1)  # middle minimum
    vote.add(12, lp_c, quality=0.8)
    vote.add(13, lp_d, quality=0.7)
    assert [r.frame for r in vote.readings] == [10, 12, 13]

    # Newly added lowest-quality reading (last position) is pruned immediately.
    vote.add(14, lp_b, quality=0.05)
    assert [r.frame for r in vote.readings] == [10, 12, 13]

    # Caller mutation after add must not alter stored log_probs.
    lp_mut = _log_probs_for("MH12AB1234")
    v2 = PlateVote()
    v2.add(0, lp_mut, quality=1.0)
    lp_mut[:] = -100.0
    assert np.all(v2.readings[0].log_probs >= FLOOR)


def test_fuse_invalid_inputs_and_agreement_on_impossible_reading():
    with pytest.raises(ValueError):
        PlateVote(max_readings=0)
    with pytest.raises(ValueError):
        PlateVote(max_readings=True)
    with pytest.raises(ValueError):
        PlateVote(effective_views=0.0)
    with pytest.raises(ValueError):
        PlateVote(effective_views=np.nan)
    with pytest.raises(ValueError):
        PlateVote(readings=[Reading(1, _log_probs_for("MH12AB1234")), Reading(1, _log_probs_for("AP39TV1234"))])

    vote = PlateVote()
    lp = _log_probs_for("MH12AB1234")
    with pytest.raises(ValueError):
        vote.add(-1, lp)
    with pytest.raises(ValueError):
        vote.add(True, lp)
    with pytest.raises(ValueError):
        vote.add(0, np.zeros((SLOTS, 3)))
    bad_nan = lp.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        vote.add(0, bad_nan)
    bad_posinf = lp.copy()
    bad_posinf[0, 0] = np.inf
    with pytest.raises(ValueError):
        vote.add(0, bad_posinf)
    for bad_q in (-0.1, np.nan, np.inf, -np.inf, True):
        with pytest.raises(ValueError):
            vote.add(0, lp, quality=bad_q)
    assert vote.readings == []

    # 0.0 clips to 0.05; >1.0 clips to 1.0.
    vote.add(0, lp, quality=0.0)
    vote.add(1, lp, quality=5.0)
    assert vote.readings[0].quality == pytest.approx(0.05)
    assert vote.readings[1].quality == pytest.approx(1.0)

    with pytest.raises(ValueError):
        vote.result(k=0)

    # All-impossible injected Reading does not crash agreement().
    v_imp = PlateVote(readings=[Reading(0, np.full((SLOTS, len(ALPHABET)), -np.inf))])
    assert v_imp.agreement("MH12AB1234") == 0.0


# ---------------------------------------------------------------------------
# calibrate.py
# ---------------------------------------------------------------------------


def test_upper_bound_exact_and_validation():
    assert upper_bound(0, 0, 0.05) == 1.0
    assert upper_bound(5, 5, 0.05) == 1.0
    assert upper_bound(0, 300, 0.05) == pytest.approx(float(beta.ppf(0.95, 1, 300)))
    assert upper_bound(2, 500, 0.05) == pytest.approx(float(beta.ppf(0.95, 3, 498)))
    # Tiny delta remains strictly inside (0, 1).
    tiny = upper_bound(0, 1000, 1e-12)
    assert 0.0 < tiny < 1.0

    for args in [(-1, 10, 0.05), (11, 10, 0.05), (0, -1, 0.05), (0, 10, 0.0), (0, 10, 1.0), (0, 10, np.nan), (True, 10, 0.05)]:
        with pytest.raises(ValueError):
            upper_bound(*args)


def test_choose_threshold_uses_bonferroni_fixed_grid_and_max_coverage():
    # Construct n such that 0 errors passes unadjusted delta=0.05 for target_error=0.01
    # (need=299) but FAILS Bonferroni delta/4=0.0125 (need=437).
    n = 350
    scores = np.full(n, 0.9)
    correct = np.ones(n, dtype=bool)
    thresholds = [0.5, 0.7, 0.9, 0.99]

    assert upper_bound(0, n, 0.05) <= 0.01
    assert upper_bound(0, n, 0.05 / len(thresholds)) > 0.01
    gate_fail = choose_threshold(scores, correct, target_error=0.01, delta=0.05, thresholds=thresholds)
    assert gate_fail.threshold is None
    assert gate_fail.coverage == 0.0

    # Duplicate thresholds are deduplicated before Bonferroni division.
    g_dedup = choose_threshold(np.full(500, 0.9), np.ones(500, dtype=bool), target_error=0.01, delta=0.05, thresholds=[0.5, 0.9, 0.9, 0.9])
    assert g_dedup.threshold == pytest.approx(0.9)  # tie on coverage picks higher threshold
    assert g_dedup.error_upper_bound == pytest.approx(upper_bound(0, 500, 0.05 / 2))

    # Sparse high threshold fails due to small kept count, but looser threshold passes.
    s = np.concatenate([np.full(20, 0.98), np.full(600, 0.85), np.full(100, 0.2)])
    c = np.concatenate([np.ones(20, dtype=bool), np.ones(600, dtype=bool), np.zeros(100, dtype=bool)])
    gate = choose_threshold(s, c, target_error=0.01, delta=0.05, thresholds=[0.5, 0.8, 0.95])
    assert gate.threshold == pytest.approx(0.8)
    assert gate.n_trusted == 620
    assert gate.errors_trusted == 0
    assert gate.error_upper_bound == pytest.approx(upper_bound(0, 620, 0.05 / 3))
    assert gate.error_upper_bound <= 0.01
    assert gate.trusts(0.8) and not gate.trusts(0.79)
    assert not gate.trusts(np.nan) and not gate.trusts(np.inf) and not gate.trusts(-np.inf)


def test_choose_threshold_monte_carlo_simultaneous_guarantee():
    rng = np.random.default_rng(42)
    thresholds = np.array([0.2, 0.5, 0.8])
    true_err = np.array([0.08, 0.08, 0.08])  # all exceed target_error = 0.05
    target_error = 0.05
    delta = 0.05
    false_certifications = 0
    trials = 250
    for _ in range(trials):
        s = rng.choice(thresholds, size=180)
        # Error probability is 0.08 regardless of score, so ANY certified threshold is a false promise.
        c = rng.random(180) >= true_err[0]
        g = choose_threshold(s, c, target_error=target_error, delta=delta, thresholds=thresholds)
        if g.threshold is not None:
            false_certifications += 1
    assert false_certifications / trials <= delta + 0.02


def test_choose_threshold_save_load_api_and_validation(tmp_path):
    assert CLOSED.threshold is None and not CLOSED.trusts(1.0)
    empty = choose_threshold([], [], target_error=0.01, delta=0.05)
    assert empty.threshold is None and empty.n_calibration == 0 and empty.error_upper_bound == 1.0

    # Positional 5-arg API preserved.
    g = choose_threshold(np.full(600, 1.0), np.ones(600, dtype=bool), 0.02, 0.05, 5)
    assert g.threshold == pytest.approx(1.0)
    path = tmp_path / "gate.json"
    g.save(path)
    assert Gate.load(path) == g

    # Validation still runs even on empty arrays.
    with pytest.raises(ValueError):
        choose_threshold([], [], target_error=0.0)
    with pytest.raises(ValueError):
        choose_threshold([], [], delta=1.0)
    with pytest.raises(ValueError):
        choose_threshold([], [], grid_size=0)
    with pytest.raises(ValueError):
        choose_threshold([], [], thresholds=[])
    with pytest.raises(ValueError):
        choose_threshold([0.5], [True], thresholds=[0.5, np.nan])
    with pytest.raises(ValueError):
        choose_threshold([0.5, 0.6], [True])
    with pytest.raises(ValueError):
        choose_threshold([[0.5]], [[True]])
    with pytest.raises(ValueError):
        choose_threshold([np.nan], [True])
    with pytest.raises(ValueError):
        choose_threshold([0.5, 0.6], [1, 0])  # non-boolean


def test_risk_coverage_groups_ties_and_validates():
    assert risk_coverage([], []) == []
    # Permutation of tied scores must yield identical curve.
    rc1 = risk_coverage([0.5, 0.9, 0.9, 0.7], [False, True, False, False])
    rc2 = risk_coverage([0.9, 0.7, 0.9, 0.5], [False, False, True, False])
    expected = [(0.5, 0.5), (0.75, 2 / 3), (1.0, 0.75)]
    assert rc1 == rc2
    for (c_act, r_act), (c_exp, r_exp) in zip(rc1, expected):
        assert c_act == pytest.approx(c_exp)
        assert r_act == pytest.approx(r_exp)

    with pytest.raises(ValueError):
        risk_coverage([0.5], [1])
    with pytest.raises(ValueError):
        risk_coverage([np.inf], [True])
    with pytest.raises(ValueError):
        risk_coverage([0.5, 0.6], [True])
