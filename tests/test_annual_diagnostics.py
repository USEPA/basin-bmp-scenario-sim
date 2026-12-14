"""Annual evaluator diagnostics retain scientific state without a separate runner."""
from copy import deepcopy
import json
import logging

import numpy as np
import pandas as pd
import pytest

from annual_case_fixtures import _case
from annual_input_fixtures import evaluate_loaded, fixed_inventory, science_inputs
from basin_bmp_sim.science.annual.evaluator import evaluate_annual_inventory
from basin_bmp_sim.science.annual.realization import AnnualModelRealization
from model_test_cases import make_plet_rusle_case, make_statistical_case


@pytest.mark.parametrize('case', ['mixed_plet', 'statistical_multi', 'afo_recovery'])
def test_diagnostics_use_one_realization_and_preserve_scientific_results(case, tmp_path, monkeypatch):
    """Diagnostic requests reuse the same draws and return the same scientific result.

    Parameters
    ----------
    case : str
        Annual scientific formulation and source-interaction case.
    tmp_path : pathlib.Path
        Isolated temporary test directory.
    monkeypatch : pytest.MonkeyPatch
        Fixture observing model initialization.
    """
    payload, cfg, seed = _case(case)
    cfg['bmp_fail_rate'] = .4
    inventory = fixed_inventory(payload, codes=payload['bmp_cps'])
    original = deepcopy(inventory)
    prepared = science_inputs(payload)
    codes = list(payload.get('feedlot_bmp_cps', []))
    logger = logging.getLogger(__name__)
    arguments = dict(feedlot_practice_codes=codes)
    plain = evaluate_annual_inventory(cfg, prepared, inventory, np.random.default_rng(seed), logger, **arguments)
    attributed = evaluate_annual_inventory(cfg, prepared, inventory, np.random.default_rng(seed), logger,
                                           attributed_impacts=True, **arguments)
    initialize = AnnualModelRealization.initialize.__func__
    initialized = []

    def observe(cls, ctx, logger):
        """Record each model initialization before applying the real initializer.

        Parameters
        ----------
        cls : type
            Scientific realization class.
        ctx : AnnualScientificContext
            Scientific context for this evaluation.
        logger : logging.Logger
            Diagnostic logger.

        Returns
        -------
        AnnualModelRealization
            Freshly initialized scientific realization.
        """
        initialized.append(ctx)
        return initialize(cls, ctx, logger)

    monkeypatch.setattr(AnnualModelRealization, 'initialize', classmethod(observe))
    values, impacts, diagnostics = evaluate_annual_inventory(
        cfg, prepared, inventory, np.random.default_rng(seed), logger, diagnostics=True, **arguments,
    )
    assert len(initialized) == 1
    assert values == plain == attributed[0]
    assert impacts == attributed[1]
    assert inventory == original
    assert json.loads(json.dumps(diagnostics, allow_nan=False)) == diagnostics
    assert diagnostics['model'] == 'annual' and diagnostics['schema_version'] == 1
    assert [row['placement_id'] for row in diagnostics['tables']['bmps']] == list(range(1, len(impacts) + 1))
    assert all(row['cost_usd'] == 50. for row in diagnostics['tables']['bmps'])
    for metric, locations in values.items():
        for location, value in locations.items():
            previous = value['baseline']
            for point, impact in zip(diagnostics['sequence'], impacts):
                current = point['scenario'][metric][location]
                assert current - previous == pytest.approx(impact['changes'][metric][location], abs=1e-9)
                previous = current
            assert previous == value['scenario']


@pytest.mark.parametrize('case', ['mixed_plet', 'statistical_multi'])
def test_actual_sequence_matches_independent_original_order_prefixes(case, tmp_path):
    """Named scientific streams reproduce each original-order inventory prefix.

    Parameters
    ----------
    case : str
        Annual scientific formulation used by the fixture.
    tmp_path : pathlib.Path
        Isolated temporary test directory.
    """
    payload, cfg, seed = _case(case)
    inventory = fixed_inventory(payload, codes=payload['bmp_cps'])
    prepared = science_inputs(payload)
    logger = logging.getLogger(__name__)
    _, _, diagnostics = evaluate_annual_inventory(
        cfg, prepared, inventory, np.random.default_rng(seed), logger, diagnostics=True,
    )
    for count, point in enumerate(diagnostics['sequence'], 1):
        prefix = deepcopy(inventory)
        prefix.update(placements=prefix['placements'][:count], bmp_count=count, total_cost_usd=count * 50.)
        values = evaluate_annual_inventory(cfg, prepared, prefix, np.random.default_rng(seed), logger)
        assert point['scenario'] == {
            metric: {location: value['scenario'] for location, value in locations.items()}
            for metric, locations in values.items()
        }


def test_diagnostics_include_references_but_never_change_model_values(tmp_path):
    """Observed reference means normalize reports without becoming modeled baselines.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary test directory.
    """
    payload, cfg, seed = _case('statistical_multi')
    inventory = fixed_inventory(payload, cost=None)
    logger = logging.getLogger(__name__)
    first = evaluate_annual_inventory(cfg, science_inputs(payload), inventory, np.random.default_rng(seed), logger,
                                      diagnostics=True)
    payload['outlet_mean_map'] = {('O1', 'TN'): 1000., ('O1', 'TP'): 0.}
    second = evaluate_annual_inventory(cfg, science_inputs(payload), inventory, np.random.default_rng(seed), logger,
                                       diagnostics=True)
    assert first[:2] == second[:2]
    assert second[2]['reference_values'] == {'TN_export': {'O1': {'outlet_mean': 1000.}}}
    assert second[2]['tables']['bmps'][0]['cost_usd'] is None
    assert second[2]['tables']['bmp_summary'][0].get('total_cost_usd') is None


def test_empty_inventory_diagnostics_are_complete(tmp_path):
    """An empty inventory retains its baseline and has no fabricated placement state.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary test directory.
    """
    payload, cfg, seed = _case('statistical_multi')
    inventory = fixed_inventory(payload, codes=[])
    values, impacts, diagnostics = evaluate_annual_inventory(
        cfg, science_inputs(payload), inventory, np.random.default_rng(seed), logging.getLogger(__name__), diagnostics=True,
    )
    assert not impacts and not diagnostics['sequence'] and not diagnostics['tables']['bmps']
    assert diagnostics['tables']['bmp_summary'][0]['bmp_count'] == 0
    assert all(value['baseline'] == value['scenario']
               for locations in values.values() for value in locations.values())


def test_scientific_tables_follow_supplied_hydrology_and_efficiency():
    """The evaluator carries supplied PLET hydrology and pathway efficiencies through diagnostics."""
    cfg, data = make_plet_rusle_case()
    data['cps'] = [340]
    data['bmp_eff'] = data['bmp_eff'][data['bmp_eff']['cps'] == 340].reset_index(drop=True)
    _, _, diagnostics = evaluate_loaded(cfg, data)
    params = pd.DataFrame(diagnostics['tables']['load_parameters'])
    assert params['initial_cn'].tolist() == pytest.approx([73., 73., 73.])
    assert params['initial_infiltration_fraction'].tolist() == pytest.approx([.37, .37, .37])
    assert (params['initial_subsurface_tn_load_rate_kg_ha_yr'] == params['final_subsurface_tn_load_rate_kg_ha_yr']).all()
    assert (params['final_subsurface_tp_load_rate_kg_ha_yr'] <= params['initial_subsurface_tp_load_rate_kg_ha_yr']).all()


def test_statistical_scientific_tables_include_complete_domain():
    """A single eligible placement still reports loads from all modeled parcels."""
    cfg, data = make_statistical_case()
    values, impacts, diagnostics = evaluate_loaded(cfg, data)
    assert values and impacts
    assert len(diagnostics['tables']['parcels']) == 3
    assert len(diagnostics['tables']['bmps']) == 1
    assert 'load_parameters' not in diagnostics['tables']
