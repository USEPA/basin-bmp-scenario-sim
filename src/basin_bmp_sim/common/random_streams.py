"""Stable keyed random streams shared by evaluation and scientific sampling."""
from __future__ import annotations
from hashlib import sha256
import json
import numpy as np
from basin_bmp_sim.common.validation import integer, text

SCOPES = frozenset({"ensemble", "parameter_set", "realization", "region", "parcel", "bmp"})


EXPERIMENT_SEED_POLICY = "sha256-keyed-experiment-v1"


def scoped_seed(root_seed: int, scope: str, *keys: str | int) -> int:
    """Derive an order-independent stream from a root, scope and stable IDs.

    Reusing an identical key deliberately reproduces a stream. Use different
    named process/parameter keys for distinct draws; include parent IDs where
    appropriate. A stream's scope does not assert scientific independence.

    Parameters
    ----------
    root_seed : int
        Unsigned 64-bit root seed shared at the intended scientific scope.
    scope : str
        Named sampling scope from SCOPES.
    *keys : str or int
        Stable nonblank names or nonnegative identifiers distinguishing the
        stream.

    Returns
    -------
    int
        Unsigned 64-bit seed deterministically derived from the ordered scope
        keys.
    """
    integer(root_seed, "root_seed", high=2**64-1)
    if not isinstance(scope, str) or scope not in SCOPES or not keys:
        raise ValueError("Unknown sampling scope or missing scope keys")
    for key in keys:
        if type(key) is int:
            integer(key, "scope key")
        else:
            text(key, "scope key")
    encoded = json.dumps([EXPERIMENT_SEED_POLICY, root_seed, scope, *keys],
                         ensure_ascii=True, separators=(",", ":")).encode("ascii")
    return int.from_bytes(sha256(encoded).digest()[:8], "little")


def scoped_rng(root_seed: int, scope: str, *keys: str | int) -> np.random.Generator:
    """Construct a reproducible RNG for a named scope (not a mutable RNG cache).

    Parameters
    ----------
    root_seed : int
        Unsigned 64-bit root seed shared at the intended scientific scope.
    scope : str
        Named sampling scope from SCOPES.
    *keys : str or int
        Stable nonblank names or nonnegative identifiers distinguishing the
        stream.

    Returns
    -------
    numpy.random.Generator
        New generator initialized for the requested keyed stream.
    """
    return np.random.default_rng(scoped_seed(root_seed, scope, *keys))


def experiment_evaluation_seed(base_seed: int, parameter_set_id: int,
                               inventory_id: int, replicate_id: int) -> int:
    """Derive the scientific seed for one crossed experimental cell and replicate.

    Parameters
    ----------
    base_seed : int
        Unsigned 64-bit base seed used to derive reproducible scientific
        streams.
    parameter_set_id : int
        Positive one-based outer scientific parameter-set identifier.
    inventory_id : int
        Positive one-based physical inventory identifier.
    replicate_id : int
        Positive one-based replicate within an inventory and parameter set.

    Returns
    -------
    int
        Unsigned 64-bit seed independent of evaluation order and inventory-
        generation streams.
    """
    for value in (parameter_set_id, inventory_id, replicate_id):
        integer(value, "experiment ID", 1)
    return scoped_seed(base_seed, "realization", "scientific_evaluation",
                       parameter_set_id, inventory_id, replicate_id)


EVALUATION_SEED_POLICY = "seedsequence-evaluation-domain-id-v1"


def evaluation_seed(base_seed: int, realization_id: int) -> int:
    """Domain-separated seed, independent of inventory generation and run order.

    Parameters
    ----------
    base_seed : int
        Unsigned 64-bit base seed used to derive reproducible scientific
        streams.
    realization_id : int
        Positive one-based physical inventory identifier.

    Returns
    -------
    int
        Unsigned 64-bit scientific seed for the specified physical inventory.
    """
    integer(base_seed, "evaluation_base_seed", high=2**64-1)
    integer(realization_id, "realization_id", 1)
    return int(np.random.SeedSequence([0x4556414C, base_seed, realization_id]).generate_state(1, dtype=np.uint64)[0])
