"""Virgil: Dante's exact pure-Python reference implementation.

Virgil evaluates coordinates straight from their definitions, in exact
rational arithmetic, and carries the combinatorial checks behind the paper's
theorems.  It is slow by design and is the oracle against which the C++
engine is tested.
"""
from .oracle import coordinate, coordinate_by_refinement, signature, path_signature_coordinate
from .algebra import shuffle, coproduct
from . import patterns, expansion, ownership

__all__ = [
    "coordinate",
    "coordinate_by_refinement",
    "signature",
    "path_signature_coordinate",
    "shuffle",
    "coproduct",
    "patterns",
    "expansion",
    "ownership",
]
