"""Independently addressed random streams for annual scientific processes."""
from contextlib import contextmanager

from basin_bmp_sim.common.random_streams import scoped_rng

POLICY = "annual-named-science-v1"

# Freeze only the untreated background. Separate AFO, failure and recovery
# streams retain the cell's scientific seed, including the replicate ID.
_BACKGROUND_PROCESSES = frozenset({
    "pollutant_generation", "environmental_parameters", "hydrology",
    "surface_concentrations", "groundwater_concentrations",
})


@contextmanager
def scientific_stream(ctx, process, *keys):
    """Temporarily select a process stream addressed by stable scientific identities.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    process : str
        Named scientific process used to resolve a method or derive its random
        stream.
    keys : tuple
        Additional stable keys used to address the named scientific random
        stream.

    Yields
    ------
    None
        The context body runs with the selected generator installed on ``ctx``.

    Notes
    -----
    The context must declare ``scientific_seed``. Its current generator is
    restored even if the process raises; physical generation and cost sampling
    do not participate in these scientific streams.
    """
    previous = ctx.rng
    seed = ctx.scientific_seed
    if process in _BACKGROUND_PROCESSES and getattr(ctx, "landscape_seed", None) is not None:
        seed = ctx.landscape_seed
    elif process == "bmp_efficiency" and getattr(ctx, "response_seed", None) is not None:
        seed = ctx.response_seed
    ctx.rng = scoped_rng(seed, "realization", POLICY, process, *keys)
    try:
        yield
    finally:
        ctx.rng = previous
