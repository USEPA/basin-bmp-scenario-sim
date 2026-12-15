"""Scientific efficiency and failure draws for already selected BMPs.

This module does not choose a host, sample a physical design or realize cost.
"""
from __future__ import annotations

from typing import Any, Dict, Union

from basin_bmp_sim.config.keys import CFG_BMP_FAIL_RATE, CFG_BMP_FAIL_REDUCTION, DEFAULT_BMP_FAIL_REDUCTION
from basin_bmp_sim.science.bmp_response.pathway_efficiency import _active_pathways
from basin_bmp_sim.science.random_streams import scientific_stream


def _sample_efficiency_map(self: Any, cps: Union[int, str], pol_idx: int) -> Dict[str, float]:
    """Sample one BMP efficiency for every active pathway.

    Input validation guarantees complete coverage. In PLET/RUSLE mode this
    means surface is explicitly required and subsurface is either explicitly
    supplied or has already been inserted as a fixed zero distribution.
    Statistical mode requires explicit coverage for every active user-defined
    pathway.

    Parameters
    ----------
    self : AnnualScientificContext or object
        Scientific context supplying prepared practice/pollutant/pathway
        efficiency distributions, active pathway names, and the current
        efficiency sampler.
    cps : Union[int, str]
        Conservation Practice Standard (CPS) code or codes.
    pol_idx : int
        Zero-based index of the pollutant.

    Returns
    -------
    Dict[str, float]
        Sampled BMP efficiencies keyed by active pathway.

    Raises
    ------
    ValueError
        If BMP efficiency coverage is incomplete for the requested CPS, pollutant, or active pathway.
    """
    entry = self.inputs.bmp_efficiency_stats[int(cps)][pol_idx]
    pathways = _active_pathways(self)
    missing_paths = (
        list(pathways)
        if not isinstance(entry, dict)
        else [path for path in pathways if path not in entry or not isinstance(entry[path], dict)]
    )
    if missing_paths:
        raise ValueError(
            "Incomplete bmp_efficiency coverage for "
            f"cps={int(cps)}, pollutant={self.inputs.pollutants[pol_idx]}; "
            f"missing pathways: {missing_paths}"
        )
    return {
        path: float(self._sample_from_stats(entry[path], kind="efficiency"))
        for path in pathways
    }



def sample_bmp_response(ctx: Any, cps: int, *, identity=()) -> tuple[tuple[tuple[tuple[str, float], ...], ...], bool, float]:
    """Draw efficiency and failure without selecting or designing a BMP.

    Parameters
    ----------
    ctx : AnnualScientificContext or object
        Annual scientific context providing the full parcel/pollutant order,
        prepared model inputs, named random streams, and scientific
        configuration; realization loads are owned separately by the response
        state.
    cps : int
        Conservation practice code identifying the physical or response method.
    identity : tuple, optional
        Stable placement identity used to address response draws without
        depending on processing order.

    Returns
    -------
    tuple
        Immutable efficiency tuples in pollutant/pathway order, the Bernoulli
        failure flag, and the realized efficiency multiplier, respectively. No
        placement or design is drawn.
    """
    # A shared response represents uncertainty in the practice coefficient.
    # Failures below remain tied to individual installations and evaluations.
    coefficient_id = (("shared", int(cps)) if getattr(ctx, "response_seed", None) is not None
                      else identity)
    maps = []
    for pol_idx, pol in enumerate(ctx.inputs.pollutants):
        with scientific_stream(ctx, "bmp_efficiency", *coefficient_id, str(pol)):
            maps.append(ctx._sample_efficiency_map(cps, pol_idx))
    failed_flag = False
    scale = 1.0
    fr_cfg = ctx.cfg[CFG_BMP_FAIL_RATE]
    fail_rate = float(fr_cfg if fr_cfg is not None else 0.0)
    if fail_rate > 0.0:
        with scientific_stream(ctx, "bmp_failure", *identity):
            failed = int(ctx.rng.choice([0, 1], p=[1.0 - fail_rate, fail_rate]))
        if failed == 1:
            red_cfg = ctx.cfg[CFG_BMP_FAIL_REDUCTION]
            reduction = float(red_cfg if red_cfg is not None else DEFAULT_BMP_FAIL_REDUCTION)
            maps = [{k: float(v) * reduction for k, v in emap.items()} for emap in maps]
            scale = reduction
            failed_flag = True
            ctx.logger.verbose(
                f"BMP failure triggered for cps={cps}; scaling efficiencies by {reduction:.2f}"
            )
    return tuple(tuple((k, float(v)) for k, v in row.items()) for row in maps), failed_flag, scale
