"""Independently addressed random streams for annual scientific processes."""
from contextlib import contextmanager

from basin_bmp_sim.common.random_streams import scoped_rng

POLICY = "annual-named-science-v1"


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
    ctx.rng = scoped_rng(ctx.scientific_seed, "realization", POLICY, process, *keys)
    try:
        yield
    finally:
        ctx.rng = previous
