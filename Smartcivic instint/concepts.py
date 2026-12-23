"""
Domain concepts for civic complaints.

Plain TF-IDF fails the case the problem statement is built on: "no water in my
street", "water supply has stopped" and "taps are dry since yesterday" share no
words at all, so their cosine similarity is near zero. A citizen and an officer
both know they are the same complaint; a bag of words does not.

This module supplies that missing knowledge as an explicit, auditable layer: a
small set of concepts, each a regular expression, mapped to a stable token. The
similarity in logic.py blends word overlap with concept overlap, so two
complaints that mean the same thing score high even when they share no wording.

It is deliberately not a black box. Every concept is visible here, every
mapping can be explained to an officer, and the whole layer is replaceable by
sentence embeddings without touching anything else.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.preprocessing import normalize

CONCEPTS = {
    "no_water": r"no water|water supply|water has stopped|water stopped|taps? .{0,14}dry|"
                r"dry taps|without water|water not (?:coming|there)|not getting water|"
                r"water shortage|water problem|no water supply|water is not coming",
    "water_leak": r"leak|pipe burst|pipeline burst|water main|wasting water|overflowing water",
    "pothole": r"pothole|hole in the road|crater|road .{0,16}(?:damaged|broken)|broken road|"
               r"damaged road|road surface|road is bad|road has broken",
    "garbage": r"garbage|waste|rubbish|trash|bin .{0,16}overflow|dumping|black spot|litter",
    "streetlight": r"street ?lights?|lamp ?post|no lighting|pitch dark|dark at night|"
                   r"lights? .{0,14}(?:not working|off|dead)",
    "drainage": r"drain|sewage|manhole|overflowing|choked|flood|sullage",
    "power": r"power cut|electricity|outage|no current|transformer|power failure|"
             r"power supply|power is off",
    "stray_animals": r"stray|cattle|monkey|dogs? .{0,14}(?:barking|attacking|pack)",
    "signal": r"signal|traffic light|junction",
    "tree_fall": r"tree .{0,12}(?:fallen|fell)|fallen tree|branch .{0,22}(?:broken|fell)",
    "footpath": r"footpath|pavement|sidewalk",
}

NAMES = list(CONCEPTS)
_PATTERNS = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in CONCEPTS.items()}


def tags(text: str) -> list[str]:
    """Which concepts a piece of text mentions."""
    return [name for name, pattern in _PATTERNS.items() if pattern.search(text)]


def matrix(texts) -> np.ndarray:
    """One row per complaint, one column per concept, L2-normalised."""
    rows = np.array([[1.0 if name in tags(t) else 0.0 for name in NAMES] for t in texts])
    empty = rows.sum(axis=1) == 0
    if empty.any():
        rows[empty, :] = 1.0 / np.sqrt(len(NAMES))  # neutral, not artificially similar
    return normalize(rows)


def describe(text: str) -> str:
    found = tags(text)
    return ", ".join(found) if found else "no concept matched"
