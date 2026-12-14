"""Annual method resolution and isolated scientific state regressions."""
import logging

import numpy as np
import pytest

from basin_bmp_sim.science.annual.realization import AnnualModelRealization
from basin_bmp_sim.science.annual.context import AnnualScientificContext
from basin_bmp_sim.science.formulations.builder import build_method_plan
from basin_bmp_sim.science.bmp_response.registry import RESPONSE_IMPLEMENTATIONS
from annual_input_fixtures import science_inputs
from annual_case_fixtures import _case


def test_resolved_bmp_methods_stable_for_realization(monkeypatch):
    """Verify resolved BMP methods stable for realization.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    plan = build_method_plan({}, 'statistical')
    method = plan.bmp_response(340)
    monkeypatch.delitem(RESPONSE_IMPLEMENTATIONS['infield'], method.identifier)
    assert plan.bmp_response(340) is method
    with pytest.raises(ValueError, match='Unregistered BMP response'):
        build_method_plan({}, 'statistical')


def test_plet_state_has_single_pathway_array_and_no_legacy_groundwater(tmp_path):
    """Verify PLET state has single pathway array and no legacy groundwater.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    shared, cfg, seed = _case('mixed_plet')
    ctx = AnnualScientificContext(cfg, science_inputs(shared), logging.getLogger('phase35.state'), np.random.default_rng(seed), scientific_seed=seed)
    realization = AnnualModelRealization.initialize(ctx, ctx.logger)
    state = realization.load_state
    assert realization.response_state.pathway_load_rates is state.pathway_load_rates
    assert not hasattr(ctx, "current_pathway_load_rates")
    assert not np.shares_memory(state.baseline_pathway_load_rates, state.pathway_load_rates)
    assert not hasattr(state, 'untreated_groundwater_load_rates')
    assert not hasattr(ctx, 'current_untreated_groundwater_load_rates')
    np.testing.assert_array_equal(realization.baseline_load_rates, state.pathway_load_rates.sum(axis=2))
