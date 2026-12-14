"""Check statistical background pathways against the bundled East Fork inputs."""
from dataclasses import replace
import logging
from pathlib import Path

import numpy as np
import pytest

from basin_bmp_sim.common.io import read_config
from basin_bmp_sim.config.annual.inputs import load_and_validate_all
from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths
from basin_bmp_sim.science.annual.context import AnnualScientificContext
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
from basin_bmp_sim.science.annual.realization import AnnualModelRealization


@pytest.mark.parametrize("mode", ["deterministic", "stochastic"])
def test_background_partition_preserves_nutrients_and_total_sediment(mode):
    """Compare aggregate draws and transport assignments on matched parcels.

    Parameters
    ----------
    mode : str
        Fixed or sampled East Fork statistical parameterization.
    """
    root = Path(__file__).resolve().parents[1] / "examples/east_fork/statistical"
    path = root / mode / "formulation.yaml"
    cfg = normalize_config(read_config(path))
    resolve_config_paths(cfg, path)
    log = logging.getLogger(__name__)
    data = load_and_validate_all(cfg, log)
    prepared = PreparedAnnualInputs.from_loaded(cfg, data, log)
    assert len(prepared.parcel_ids) == 2563
    assert prepared.pollutant_load_rate_is_aggregate
    # Isolate the statistical background. Direct and manure loads have separate pathways.
    prepared = replace(prepared, afo_inputs=None, feedlot_bmp_cps=())
    shared = {"surface": .3, "shallow subsurface": .4, "deep subsurface": .3}
    assert prepared.pollutant_load_rate_pathway_fractions == {
        "TN": shared, "TP": shared, "TSS": dict.fromkeys(shared, 0.) | {"surface": 1.},
    }
    previous = replace(prepared, pollutant_load_rate_pathway_fractions=shared)
    rates = []
    for inputs in (previous, prepared):
        ctx = AnnualScientificContext(cfg, inputs, log, np.random.default_rng(42), scientific_seed=42)
        state = AnnualModelRealization.initialize(ctx, log).response_state
        rates.append(state.pathway_load_rates)
    old, new = rates
    for pollutant in ("TN", "TP"):
        i = prepared.pollutants.index(pollutant)
        np.testing.assert_array_equal(old[:, i, :], new[:, i, :])
    tss = prepared.pollutants.index("TSS")
    surface = prepared.pathway_names.index("surface")
    np.testing.assert_allclose(new[:, tss, surface], old[:, tss, :].sum(axis=1), rtol=1e-14, atol=0.)
    assert not np.any(np.delete(new[:, tss, :], surface, axis=1))
    if mode == "deterministic":
        np.testing.assert_array_equal(new[:, tss, surface], 250.)
    else:
        assert np.ptp(new[:, tss, surface]) > 0.
