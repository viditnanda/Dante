"""Dante: iterated cubical integrals of grid data on cubes of every dimension.

``dante.ArrangementIntegral`` describes any arrangement integral (points with
owned directions, ties and channels) and expands it in the corner-face basis,
indexed by ``dante.CornerConfig``.
``dante.signature``, ``dante.coordinates`` and ``dante.Engine`` use the
compiled engine; ``dante.virgil`` is the exact pure-Python reference
implementation against which it is tested.
"""
from .config import CornerConfig, Config, configs, count
from .arrangement import ArrangementIntegral, expand_combination, evaluate_combination
from .grid import face_arrays, diagonal_concatenation, refine, from_density, as_exact
from . import virgil
from .engine import Engine, coordinate, coordinates, signature, explain, cost_exponent, plan_cache_info, clear_plan_cache, set_threads, get_threads

__version__ = "0.1.0.dev0"

__all__ = [
    "CornerConfig",
    "Config",
    "ArrangementIntegral",
    "expand_combination",
    "evaluate_combination",
    "configs",
    "count",
    "face_arrays",
    "diagonal_concatenation",
    "refine",
    "from_density",
    "as_exact",
    "virgil",
    "Engine",
    "coordinate",
    "coordinates",
    "signature",
    "explain",
    "cost_exponent",
    "plan_cache_info",
    "clear_plan_cache",
    "set_threads",
    "get_threads",
]
