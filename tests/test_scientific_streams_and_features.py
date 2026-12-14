"""Independent scientific stream identities and physical feature integration."""
from copy import deepcopy
import logging

import numpy as np
import pytest

from basin_bmp_sim.analysis.decision_support import implementation_summary
from basin_bmp_sim.domain.inventory import validate_inventory
from basin_bmp_sim.science.annual import evaluator as adapter
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.science.afo.sampling import animal_rows
from basin_bmp_sim.science.random_streams import scientific_stream
from annual_input_fixtures import science_inputs
from test_annual_inventory_evaluator import _inventory
from annual_case_fixtures import _case
from test_independent_afo_evaluation import _payload
from test_plet_end_to_end_regression import _config

LOGGER = logging.getLogger(__name__)


def _strategy():
    """Build a strategy containing both parcel and feature practices.

    Returns
    -------
    dict
        Fixture mapping containing ``schema_version``, ``base_seed``,
        ``n_realizations``, ``max_placements``, ``practices``, ``parcels``,
        ``features``.
    """
    return {
        'schema_version': 1, 'base_seed': 4, 'n_realizations': 2, 'max_placements': 5,
        'practices': [
            {'cps': 340, 'weight': 1, 'design_family': 'infield'},
            {'cps': 313, 'weight': 1, 'design_family': 'feature', 'cost_components': [
                {'unit': 'usd/ha', 'statistics': {'value': 100}},
                {'unit': 'usd/m', 'statistics': {'value': 2}},
                {'unit': 'usd/project', 'statistics': {'value': 10}},
            ]},
        ],
        'parcels': [{'pid': 'P1', 'area_ha': 10., 'perim_m': 100., 'weight': 1,
                     'eligible_cps': [340]}],
        'features': [
            {'feature_id': 'facility-A', 'pid': 'P1', 'area_ha': .5, 'length_m': 20.,
             'weight': 1, 'eligible_cps': [313]},
            {'feature_id': 'facility-B', 'pid': 'P1', 'area_ha': 1., 'length_m': 30.,
             'weight': 1, 'eligible_cps': [313]},
        ],
    }


def test_independent_features_cost_and_summary():
    """Verify independent features cost and summary."""
    cfg = _strategy()
    strategy = BMPStrategy(cfg)
    inv = strategy.generate(1, 4)
    assert inv == strategy.generate(1, 4)
    assert inv['bmp_count'] == 3
    assert inv['stop_reason'] == 'eligibility_exhausted'
    features = {p['feature_id']: p for p in inv['placements'] if 'feature_id' in p}
    assert set(features) == {'facility-A', 'facility-B'}
    assert features['facility-A']['cost_usd'] == pytest.approx(100.)
    assert features['facility-B']['cost_usd'] == pytest.approx(170.)
    assert features['facility-A']['design']['cost_quantity_ha'] == .5
    assert all(not p['design']['treated'] for p in features.values())
    assert inv['total_cost_usd'] is None  # field cost is not known
    report = implementation_summary([inv], cfg['parcels'], cfg['practices'], cfg['features'])
    assert all(p['fraction'] == 1 for p in report['features'])
    assert all(p['fraction'] == 1 for p in report['eligible_pairs'])
    assert report['parcels'][0]['host_count'] == 1
    assert report['practices'][0]['placement_count']['mean'] == 2


@pytest.mark.parametrize('problem', ['duplicate', 'host', 'area', 'length', 'eligibility', 'parcel_feature'])
def test_feature_strategy_rejects_invalid_dimensions_and_eligibility(problem):
    """Verify feature strategy rejects invalid dimensions and eligibility.

    Parameters
    ----------
    problem : str
        Invalid-input variant exercised by the regression.
    """
    cfg = _strategy()
    if problem == 'duplicate':
        cfg['features'][1]['feature_id'] = cfg['features'][0]['feature_id']
    elif problem == 'host':
        cfg['features'][0]['pid'] = 'unknown'
    elif problem == 'area':
        cfg['features'][0]['area_ha'] = 11.
    elif problem == 'length':
        cfg['features'][0].pop('length_m')
    elif problem == 'eligibility':
        cfg['features'][0]['eligible_cps'] = [340]
    else:
        cfg['parcels'][0]['eligible_cps'].append(313)
    with pytest.raises(ValueError):
        BMPStrategy(cfg)


def test_feature_inventory_does_not_claim_field_treatment():
    """Verify feature inventory does not claim field treatment."""
    inv = BMPStrategy(_strategy()).generate(1, 4)
    p = next(p for p in inv['placements'] if 'feature_id' in p)
    p['design']['treated'] = [{'pid': 'P1', 'fraction': 1.}]
    with pytest.raises(ValueError, match='must not imply parcel treatment'):
        validate_inventory(inv)


@pytest.mark.parametrize('mode', ['statistical', 'plet_rusle', 'concentration'])
def test_native_feature_targets_configured_feedlot(mode, tmp_path):
    """Verify native feature targets configured feedlot.

    Parameters
    ----------
    mode : str
        Scientific or execution mode selected for this test case.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    shared = _payload(mode)
    cfg = _config()
    strategy = _strategy()
    strategy['practices'] = [{'cps': 340, 'weight': 1, 'design_family': 'feature',
                              'cost_components': [{'unit': 'usd/ha', 'statistics': {'value': 1000}}]}]
    strategy['parcels'][0].update(area_ha=1., eligible_cps=[])
    strategy['features'] = [{'feature_id': 'demo', 'pid': 'P1', 'weight': 1,
                             'area_ha': .2, 'eligible_cps': [340]}]
    inventory = BMPStrategy(strategy).generate(1, 4)
    before = deepcopy(inventory)
    result = adapter.evaluate_annual_inventory(cfg, science_inputs(shared), inventory, np.random.default_rng(99), LOGGER,
                                               feedlot_practice_codes=[340])
    assert inventory == before
    assert inventory['total_cost_usd'] == 200.
    assert result['TN_export']['O1']['baseline'] > result['TN_export']['O1']['scenario']
    for field, value, error in [('feature_id', 'wrong', 'AFO ID'), ('area_ha', .3, 'feedlot area')]:
        bad = deepcopy(inventory)
        p = bad['placements'][0]
        if field == 'feature_id':
            p[field] = value
        else:
            p['design']['metadata'][field] = value
            p['design']['cost_quantity_ha'] = value
        with pytest.raises(ValueError, match=error):
            adapter.evaluate_annual_inventory(cfg, science_inputs(shared), bad, np.random.default_rng(99), LOGGER,
                                               feedlot_practice_codes=[340])
    ambiguous = deepcopy(shared)
    other = dict(ambiguous['afo_inputs']['operations'][0], afo_id='other')
    ambiguous['afo_inputs']['operations'].append(other)
    with pytest.raises(ValueError, match='exactly one AFO'):
        adapter.evaluate_annual_inventory(cfg, science_inputs(ambiguous), inventory, np.random.default_rng(99), LOGGER,
                                           feedlot_practice_codes=[340])


def test_per_bmp_draws_stable_when_inventory_order_changes(tmp_path, monkeypatch):
    """Verify per BMP draws stable when inventory order changes.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    shared, cfg, _ = _case('statistical_multi')
    # Use stochastic efficiency and failure, rather than a fixed fixture.
    for code in [340, 412]:
        for row in shared['bmp_efficiency_stats'][code]:
            for path in row:
                row[path] = {'min': .1, 'max': .9}
    cfg.update(bmp_fail_rate=.5, bmp_fail_reduction=.25)
    a = _inventory((340, 412))
    b = deepcopy(a)
    b['placements'].reverse()
    for i, p in enumerate(b['placements'], 1):
        p['placement_id'] = i
    c = deepcopy(a)
    c['placements'] = [next(p for p in c['placements'] if p['cps'] == 340)]
    c['placements'][0]['placement_id'] = 1
    c['bmp_count'] = 1
    seen = []
    original = adapter.sample_bmp_response
    def capture(ctx, cps, **kwargs):
        """Record produced scientific values for subsequent assertions.

        Parameters
        ----------
        ctx : object
            Ctx supplied by the fixture or patched caller.
        cps : int
            Conservation practice code selected for the test.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.

        Returns
        -------
        object
            Constructed or selected ``result`` fixture value.
        """
        result = original(ctx, cps, **kwargs)
        seen.append((cps, result))
        return result
    monkeypatch.setattr(adapter, 'sample_bmp_response', capture)
    snapshots = []
    for inv in (a, b, c):
        seen.clear()
        result = adapter.evaluate_annual_inventory(cfg, science_inputs(shared), inv, np.random.default_rng(55), LOGGER)
        snapshots.append((dict(seen), result['TN_export']['O1']['baseline']))
    assert snapshots[0] == snapshots[1]
    assert snapshots[0][0][340] == snapshots[2][0][340]
    assert snapshots[0][1] == snapshots[2][1]


def test_scoped_stream_restores_rng_and_distinct_cohorts():
    """Verify scoped stream restores RNG and distinct cohorts."""
    from types import SimpleNamespace
    rng = np.random.default_rng(1)
    ctx = SimpleNamespace(rng=rng, scientific_seed=20)
    rows = [{'afo_id': 'one', 'species': 'beef'}, {'afo_id': 'one', 'species': 'beef'}]
    vals = []
    for identity, _ in animal_rows(rows):
        with scientific_stream(ctx, 'animal_population', *identity):
            vals.append(ctx.rng.random())
    assert vals[0] != vals[1]
    assert ctx.rng is rng
    with scientific_stream(ctx, 'animal_population', 'one', 'beef', 0):
        assert ctx.rng.random() == vals[0]
    del ctx.scientific_seed
    with pytest.raises(AttributeError, match='scientific_seed'):
        with scientific_stream(ctx, 'unused'):
            pass


def test_feature_file_workflow(tmp_path):
    """Verify feature file workflow.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    import csv
    import json
    import yaml
    from basin_bmp_sim.execution.generate_inventory import generate_inventories
    cfg = _strategy()
    source = tmp_path / 'strategy.yaml'
    source.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    generate_inventories(source, tmp_path / 'inv', gis_tables=True)
    with (tmp_path / 'inv' / 'placements.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert {r['feature_id'] for r in rows} == {'', 'facility-A', 'facility-B'}
    inventories = [json.loads(path.read_text()) for path in sorted((tmp_path / 'inv').glob('inventory_*.json'))]
    physical = implementation_summary(inventories, cfg['parcels'], cfg['practices'], cfg['features'])
    assert all(row['fraction'] == 1 for row in physical['features'])
    assert all(row['count'] == 2 for row in physical['eligible_pairs'])
