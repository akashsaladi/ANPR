"""Indian number plate formats: cleaning, checking and format-aware decoding.

The reader gives, for every character slot, a log-score for each character.
Instead of taking the most likely character in every slot and then patching
O/0 or I/1 mix-ups by hand, `decode` scores only strings that fit a real plate
format and returns the best ones with their truncated relative beam share.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

DIGITS = "0123456789"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PAD = "_"
ALPHABET = DIGITS + LETTERS + PAD
INDEX = {c: i for i, c in enumerate(ALPHABET)}
SLOTS = 10

# Codes seen on the road, including retired ones that are still valid on
# vehicles registered before the change (OR -> OD, UA -> UK, TS -> TG).
STATE_CODES = frozenset(
    "AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ "
    "NL OD OR PB PY RJ SK TG TN TR TS UA UK UP WB".split()
)

# I and O are not used in the series letters because they look like 1 and 0.
SERIES_LETTERS = "".join(c for c in LETTERS if c not in "IO")


@dataclass(frozen=True)
class Format:
    name: str
    # one string of allowed characters per slot
    slots: tuple[str, ...]


def _standard_formats() -> list[Format]:
    out = []
    for rto in (2, 1):
        for series in (2, 1, 3, 0):
            n = 2 + rto + series + 4
            if n > SLOTS:
                continue
            slots = (LETTERS, LETTERS) + (DIGITS,) * rto + (SERIES_LETTERS,) * series + (DIGITS,) * 4
            out.append(Format("standard", slots))
    return out


FORMATS: tuple[Format, ...] = tuple(
    _standard_formats()
    + [
        Format("bharat", (DIGITS, DIGITS, "B", "H") + (DIGITS,) * 4 + (SERIES_LETTERS,)),
        Format("bharat", (DIGITS, DIGITS, "B", "H") + (DIGITS,) * 4 + (SERIES_LETTERS,) * 2),
    ]
)

_STANDARD = re.compile(r"^([A-Z]{2})(\d{1,2})([A-HJ-NP-Z]{0,3})(\d{4})\Z", re.ASCII)
_BHARAT = re.compile(r"^(\d{2})BH(\d{4})([A-HJ-NP-Z]{1,2})\Z", re.ASCII)


def clean(text: str) -> str:
    """Upper-case and drop everything that is not a letter or digit."""
    text = re.sub(r"[^A-Z0-9]", "", text.upper())
    # The hologram strip on high-security plates reads "IND" and is often
    # picked up as part of the number.
    if text.startswith("IND") and parse(text[3:]):
        text = text[3:]
    return text


def parse(text: str) -> dict | None:
    """Split a clean plate into its parts, or return None if it fits no format.

    Only plates of length <= SLOTS (matching the decoder's slot count) are accepted.
    """
    if len(text) > SLOTS:
        return None
    m = _STANDARD.match(text)
    if m and m.group(1) in STATE_CODES:
        return {"format": "standard", "state": m.group(1), "rto": m.group(2), "series": m.group(3), "number": m.group(4)}
    m = _BHARAT.match(text)
    if m:
        return {"format": "bharat", "year": m.group(1), "number": m.group(2), "series": m.group(3)}
    return None


def is_valid(text: str) -> bool:
    return parse(text) is not None


def pretty(text: str) -> str:
    """AP39TV1234 -> AP 39 TV 1234"""
    p = parse(text)
    if not p:
        return text
    if p["format"] == "bharat":
        return f"{p['year']} BH {p['number']} {p['series']}"
    return " ".join(x for x in (p["state"], p["rto"], p["series"], p["number"]) if x)


@dataclass(frozen=True)
class Candidate:
    """A decoded plate candidate.

    `probability` is only the truncated relative beam share among the
    per-format top-k candidates that were scored; it depends on `k` and is
    NOT a calibrated probability of correctness or an exact posterior over all
    format-valid plates. Use `calibrate.choose_threshold` on independent
    evaluation tracks before trusting scores.
    """

    text: str
    probability: float
    log_score: float


def _validate_log_probs(log_probs: np.ndarray) -> np.ndarray:
    lp = np.asarray(log_probs, dtype=float)
    if lp.shape != (SLOTS, len(ALPHABET)):
        raise ValueError(f"expected {(SLOTS, len(ALPHABET))}, got {lp.shape}")
    if np.isnan(lp).any() or np.isposinf(lp).any():
        raise ValueError("log_probs must not contain NaN or +inf")
    return lp


def _mask(allowed: str) -> np.ndarray:
    m = np.full(len(ALPHABET), -np.inf)
    m[[INDEX[c] for c in allowed]] = 0.0
    return m


_FORMAT_MASKS = [
    (f, np.stack([_mask(s) for s in f.slots] + [_mask(PAD)] * (SLOTS - len(f.slots)))) for f in FORMATS
]
_STATE_PAIRS = np.array([(INDEX[s[0]], INDEX[s[1]]) for s in sorted(STATE_CODES)])


def _best_paths(logp: np.ndarray, masks: np.ndarray, pairs: np.ndarray | None, k: int) -> list[tuple[float, str]]:
    """The k best finite-score strings for one format.

    Slots are independent, so a beam of width k over the slots is exact within
    that format. The two state letters are scored as a pair.
    """
    scored = logp + masks
    if pairs is not None:
        s = scored[0, pairs[:, 0]] + scored[1, pairs[:, 1]]
        valid = np.flatnonzero(np.isfinite(s))
        if len(valid) == 0:
            return []
        order = valid[np.argsort(-s[valid], kind="stable")[:k]]
        beam = [(float(s[i]), ALPHABET[pairs[i, 0]] + ALPHABET[pairs[i, 1]]) for i in order]
        start = 2
    else:
        beam, start = [(0.0, "")], 0
    for slot in range(start, SLOTS):
        row = scored[slot]
        valid = np.flatnonzero(np.isfinite(row))
        if len(valid) == 0:
            return []
        top = valid[np.argsort(-row[valid], kind="stable")[:k]]
        next_beam = []
        for b, t in beam:
            for c in top:
                total = b + float(row[c])
                if np.isfinite(total):
                    next_beam.append((total, t + ALPHABET[c]))
        if not next_beam:
            return []
        next_beam.sort(key=lambda x: (-x[0], x[1]))
        beam = next_beam[:k]
    return beam


def decode(log_probs: np.ndarray, k: int = 5) -> list[Candidate]:
    """Best plates that fit an Indian format, most likely first.

    `log_probs` has shape (SLOTS, len(ALPHABET)). It can be one reading or the
    sum of several (see `fuse.py`). Returns `[]` if no format-valid string has
    a finite score.

    Note: each returned `Candidate.probability` is only its truncated relative
    share among the union of per-format top-k beams, not a calibrated score.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k must be a positive integer")
    k = int(k)
    lp = _validate_log_probs(log_probs)
    found: dict[str, float] = {}
    for fmt, masks in _FORMAT_MASKS:
        pairs = _STATE_PAIRS if fmt.name == "standard" else None
        for score, text in _best_paths(lp, masks, pairs, k):
            text = text.rstrip(PAD)
            found[text] = max(score, found.get(text, -np.inf))
    if not found:
        return []
    ranked = sorted(found.items(), key=lambda x: (-x[1], x[0]))
    scores = np.array([s for _, s in ranked])
    share = np.exp(scores - scores.max())
    share /= share.sum()
    return [Candidate(t, float(p), float(s)) for (t, s), p in zip(ranked[:k], share[:k])]


def greedy(log_probs: np.ndarray) -> str:
    """Most likely character in each slot, with no format knowledge."""
    lp = _validate_log_probs(log_probs)
    return "".join(ALPHABET[i] for i in lp.argmax(1)).replace(PAD, "")
