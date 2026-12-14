"""Prepared-input access and isolated random sampling for one annual evaluation."""
from __future__ import annotations
from typing import Any, Dict
from basin_bmp_sim.common.sampling import (
    _piecewise_quantile_sample, _sample_from_stats, _trunc_normal,
)
from basin_bmp_sim.science.bmp_response.sampling import _sample_efficiency_map
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs


class AnnualScientificContext:
    """Scientific inputs and sampling operations used to initialize a realization.

    ``inputs`` refers to the shared prepared scientific snapshot. The context
    holds the caller's random generator and the seed for named process streams.
    Each model realization owns its baseline, evolving loads and AFO response
    state; prepared fields are never mirrored onto the context.
    """
    _sample_from_stats = _sample_from_stats
    _piecewise_quantile_sample = _piecewise_quantile_sample
    _trunc_normal = _trunc_normal
    _sample_efficiency_map = _sample_efficiency_map

    def __init__(self, cfg: Dict[str, Any], prepared: PreparedAnnualInputs, logger, rng,
                 *, scientific_seed: int) -> None:
        """Initialize an isolated annual scientific context from prepared inputs.

        Parameters
        ----------
        cfg : mapping
            Annual scientific configuration with resolved input paths and the
            scientific settings required by this loader or evaluator.
        prepared : PreparedAnnualInputs
            Read-only prepared scientific inputs shared across independently
            initialized realizations.
        logger : logging.Logger
            Logger receiving validation, preparation, or realization diagnostics;
            framework loggers also support the verbose level.
        rng : numpy.random.Generator
            Caller-supplied random generator for the evaluation. Constructing
            this context neither creates another generator nor consumes a draw.
        scientific_seed : int
            Unsigned 64-bit seed used to address the realization's named
            scientific process streams independently of their call order.
        """
        if not isinstance(prepared, PreparedAnnualInputs):
            raise TypeError("AnnualScientificContext requires PreparedAnnualInputs")
        self.cfg = cfg
        self.inputs = prepared
        self.logger = logger
        self.rng = rng
        self.scientific_seed = scientific_seed
