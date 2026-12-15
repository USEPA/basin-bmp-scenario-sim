"""Sensitivity of statistical background rates to partial within-group sharing."""
import logging

import numpy as np
import pytest

from annual_case_fixtures import _case
from annual_input_fixtures import science_inputs
from basin_bmp_sim.config.annual.settings import normalize_config, validate_config
from basin_bmp_sim.science.annual.context import AnnualScientificContext
from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.formulations.statistical import initialize_statistical_baseline
from basin_bmp_sim.science.formulations.pathway_uncertainty import validate_pathway_uncertainty
from basin_bmp_sim.science.annual.parameters import PATHWAY_VALUES


def test_group_draw_sensitivity_preserves_marginals_and_map_identity():
    """Verify endpoint identities, partial dependence and ungrouped controls."""
    payload, cfg, _ = _case("statistical_multi")
    group = dict(min=0., max=1., sample_group="catchment")
    local = dict(min=0., max=1.)
    payload.update(parcel_ids=["a", "b", "c"], pollutants=["TN"],
                   pollutant_load_rate_stats=[[group], [group], [local]])
    inputs = science_inputs(payload)
    logger = logging.getLogger(__name__)

    def sample(seed, probability=None, evaluation_seed=11):
        """Generate one map from a catchment and a separate parcel.

        Parameters
        ----------
        seed, evaluation_seed : int
            Map seed and independent evaluation seed.
        probability : float, optional
            Probability of using the catchment draw.

        Returns
        -------
        numpy.ndarray
            Three source rates in parcel order.
        """
        options = dict(cfg, landscape_seed=seed)
        if probability is not None:
            options["load_group_probability"] = probability
        ctx = AnnualScientificContext(options, inputs, logger, None, scientific_seed=evaluation_seed)
        rates, *_ = initialize_statistical_baseline(ctx, 1, logger, response_state=AnnualResponseState())
        return rates[:, 0]

    first = sample(0)
    assert first[0] == first[1]
    assert np.array_equal(first, sample(0, 1.))
    assert len(set(sample(0, 0.))) == 3
    assert np.array_equal(sample(0, .7), sample(0, .7, 120))
    assert sample(0, .7)[2] == first[2] == sample(0, 0.)[2]
    data = np.array([sample(i, .7) for i in range(1500)])
    assert data.mean(axis=0) == pytest.approx([.5] * 3, abs=.03)
    assert data.var(axis=0) == pytest.approx([1 / 12] * 3, abs=.01)
    assert np.corrcoef(data.T)[0] == pytest.approx([1., .49, 0.], abs=.08)


def test_invalid_sharing_or_unrepresentable_shapes():
    """Reject an incompatible mode, invalid probability or zero beta shape."""
    for p in (True, -1., 1.01, None, float("nan")):
        with pytest.raises(ValueError, match="load_group_probability"):
            validate_config(normalize_config({"load_group_probability": p}))
    with pytest.raises(ValueError, match="load_group_probability"):
        validate_config(normalize_config({"load_generation": {"mode": "plet_rusle"}, "load_group_probability": .5}))
    payload, cfg, _ = _case("statistical_multi")
    payload.update(pathway_names=PATHWAY_VALUES, pollutant_load_rate_pathway_fractions=dict(
        zip(PATHWAY_VALUES, (.3, .4, .3))))
    cfg.update(pathway_uncertainty={"TN": {"surface_concentration": 5e-324}})
    with pytest.raises(ValueError, match="positive beta shapes"):
        validate_pathway_uncertainty(cfg, science_inputs(payload))
