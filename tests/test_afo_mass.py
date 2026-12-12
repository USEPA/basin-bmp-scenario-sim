"""Annual TN/TP export fractions, optional runoff adjustment and mass ledgers."""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from basin_bmp_sim.science.annual.state import AnnualResponseState
from basin_bmp_sim.science.afo.excretion import animal_production
from basin_bmp_sim.science.afo.mass_balance import manure_surface_export_kg, initialize_mass_balance
from basin_bmp_sim.config.annual.afo import load_afo_inputs, reference_excretion_factors
from test_afo import _parcels, _state, _ctx, _package


def _mass_package(tmp_path, *, weight=False):
    """Write a synthetic AFO package with mass-based manure management.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    weight : bool, optional
        Selection weight or weight-table option exercised by the test. Defaults to
        ``False``.

    Returns
    -------
    object
        Constructed or selected ``path`` fixture value.
    """
    path = _package(tmp_path / 'afo.gpkg')
    with sqlite3.connect(path) as con:
        pd.DataFrame([dict(afo_id='A1',
                           tn_surface_export_fraction=0.2,
                           tp_surface_export_fraction=0.04,
                           collection_fraction=0.8, export_fraction=0.1,
                           n_retention_fraction=0.7, p_retention_fraction=0.9)]).to_sql('afo_manure_management', con, index=False)
        if weight:
            con.execute("ALTER TABLE afo_manure_fields ADD COLUMN weight REAL")
            con.execute("UPDATE afo_manure_fields SET weight=2 WHERE pid=1")
            con.execute("UPDATE afo_manure_fields SET weight=1 WHERE pid=3")
        pd.DataFrame([dict(pid=1, eligible=1), dict(pid=3, eligible=1)]).to_sql('afo_field_eligibility', con, index=False)
        pd.DataFrame([dict(pid=None, annual_runoff_mm=200, annual_precip_mm=1000)]).to_sql('afo_hydrology', con, index=False)
    return path


def _load(path, mode='plet_rusle', **kwargs):
    """Load the synthetic AFO package with the requested manure method.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem location read or written by the helper.
    mode : str, optional
        Scientific or execution mode selected for this test case. Defaults to
        ``'plet_rusle'``.
    **kwargs : dict
        Keyword options used to configure the synthetic input or patched call.

    Returns
    -------
    object
        Result of the fixture call to ``load_afo_inputs``.
    """
    return load_afo_inputs(path, _parcels(), ['TN', 'TP'], method='mass_based', mode=mode,
                           pathways=['surface', 'subsurface'], surface_pathway='surface', **kwargs)


def test_default_annual_export_is_independent_of_runoff():
    """Verify default annual export is independent of runoff."""
    basic = dict(applied_n_kg=100, applied_p_kg=30,
                 tn_surface_export_fraction=0.2, tp_surface_export_fraction=0.04)
    assert manure_surface_export_kg(**basic) == pytest.approx({'TN': 20., 'TP': 1.2})
    assert manure_surface_export_kg(**basic, runoff_mm=0) == pytest.approx({'TN': 20., 'TP': 1.2})
    assert manure_surface_export_kg(**basic, runoff_mm=2000) == pytest.approx({'TN': 20., 'TP': 1.2})


def test_opt_in_runoff_adjustment_and_mass_cap():
    """Verify opt in runoff adjustment and mass cap."""
    basic = dict(applied_n_kg=100, applied_p_kg=30,
                 tn_surface_export_fraction=0.2, tp_surface_export_fraction=0.04,
                 runoff_adjusted_export=True, reference_runoff_mm=200.)
    for runoff, n, p in ((0, 0, 0), (100, 10, .6), (200, 20, 1.2),
                         (400, 40, 2.4), (10000, 100, 30)):
        assert manure_surface_export_kg(**basic, runoff_mm=runoff) == pytest.approx(
            {'TN': n, 'TP': p})
    with pytest.raises(ValueError, match='reference_runoff_mm'):
        manure_surface_export_kg(**dict(basic, reference_runoff_mm=0), runoff_mm=5)
    with pytest.raises(ValueError, match='requires runoff'):
        manure_surface_export_kg(**dict(basic, reference_runoff_mm=None), runoff_mm=5)
    with pytest.raises(ValueError, match='tn_surface_export_fraction'):
        manure_surface_export_kg(**dict(basic, tn_surface_export_fraction=1.01), runoff_mm=5)


def test_production_factors_and_same_animal_count_for_feeding(tmp_path):
    """Verify production factors and same animal count for feeding.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    factors=reference_excretion_factors()
    assert factors['beef']['tn_kg_1000kg_day']['mean'] > 0
    ctx=_ctx({"excretion_factors": factors})
    row=dict(afo_id='A1',species='beef_steer',count=10,animal_days=180)
    result=animal_production(ctx,[row],'A1')
    assert result['TN']==pytest.approx(10*180*.36*factors['beef']['tn_kg_1000kg_day']['mean'])
    row['tn_kg_1000kg_day']={'value': .5}
    assert animal_production(ctx,[row],'A1')['TN']==pytest.approx(324)
    with pytest.raises(ValueError,match='animal_days'):
        animal_production(ctx,[dict(row,animal_days=400)],'A1')


def test_plet_mass_allocation_conserves_and_preserves_subsurface(tmp_path):
    """Verify PLET mass allocation conserves and preserves subsurface.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    inp=_load(_mass_package(tmp_path,weight=True))
    state=_state()
    ctx=_ctx(inp)
    response = AnnualResponseState(state.pathway_load_rates)
    ctx.inputs.parcel_ids = state.parcel_ids
    assignments,ledger=initialize_mass_balance(ctx, response_state=response, state=state)
    assert len(assignments)==2 and len(ledger)==2
    assert ledger[0]['tn_applied_kg']/ledger[1]['tn_applied_kg']==pytest.approx(2)
    factors=reference_excretion_factors()
    produced_n=10*365*.36*factors['beef']['tn_kg_1000kg_day']['mean']
    assert sum(r['tn_applied_kg'] for r in ledger)==pytest.approx(produced_n*.8*.9*.7)
    assert sum(r['tp_applied_kg'] for r in ledger)==pytest.approx(10*365*.36*factors['beef']['tp_kg_1000kg_day']['mean']*.8*.9*.9)
    assert sum(r['tn_exported_kg'] for r in ledger) <= sum(r['tn_applied_kg'] for r in ledger)
    assert sum(r['tp_exported_kg'] for r in ledger) <= sum(r['tp_applied_kg'] for r in ledger)
    assert state.pathway_load_rates[2,0,1]==pytest.approx(2.)  # no manure subsurface
    assert state.pathway_load_rates[0,0,1]==pytest.approx(1.6)  # feedlot footprint
    # The sampled background remains available independently of field export.
    assert state.concentrations[2]['TN'] == 2.
    assert response.afo.manure_pathway_rates[2, 0, 0] > 0
    assert response.afo.feedlot_pathway_rates[0,0,0]>0


def test_statistical_mode_loads_direct_feedlot_and_manure(tmp_path):
    """Verify statistical mode loads direct feedlot and manure.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    inp=_load(_mass_package(tmp_path),mode='statistical')
    ctx=_ctx(inp)
    ctx.inputs.parcel_ids=['1','2','3','4']
    response = AnnualResponseState(np.array([[[3.,2.],[1.,.5]]]*4))
    before=response.pathway_load_rates.copy()
    assignments,ledger=initialize_mass_balance(ctx, response_state=response)
    assert len(assignments)==2
    assert response.pathway_load_rates[0,0,1]==pytest.approx(before[0,0,1]*.8)
    assert response.pathway_load_rates[2,0,0]>before[2,0,0]
    assert response.afo.feedlot_pathway_rates[0,0,0]>0
    assert response.afo.feedlot_pathway_rates[0,0,1]==0
    assert response.afo.manure_pathway_rates[2,0,1]==0
    assert all(row['runoff_mm'] is None for row in ledger)  # no field runoff required in default mode


def test_invalid_missing_management_and_statistical_hydrology(tmp_path):
    """Verify invalid missing management and statistical hydrology.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path=_mass_package(tmp_path)
    with sqlite3.connect(path) as con:
        con.execute('DELETE FROM afo_manure_management')
    with pytest.raises(ValueError,match='one row'):
        _load(path)


def test_shared_selection_exact_nonnegative_and_reproducible(tmp_path):
    """Verify shared selection exact nonnegative and reproducible.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path=_mass_package(tmp_path)
    inp=_load(path,mode='statistical')
    a_ctx=_ctx(inp,seed=10)
    a_ctx.inputs.parcel_ids=['1','2','3','4']
    a_response = AnnualResponseState(np.ones((4,2,2)))
    b_ctx=_ctx(inp,seed=10)
    b_ctx.inputs.parcel_ids=a_ctx.inputs.parcel_ids
    b_response = AnnualResponseState(np.ones((4,2,2)))
    _,a=initialize_mass_balance(a_ctx, response_state=a_response)
    _,b=initialize_mass_balance(b_ctx, response_state=b_response)
    assert a==b


def test_distributed_management_fraction_and_count(tmp_path):
    """Verify distributed management fraction and count.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    package = _mass_package(tmp_path)
    with sqlite3.connect(package) as conn:
        conn.execute('ALTER TABLE afo_manure_management ADD COLUMN tn_surface_export_fraction_value REAL')
        conn.execute('UPDATE afo_manure_management SET tn_surface_export_fraction=NULL, tn_surface_export_fraction_value=0.35')
        conn.execute('ALTER TABLE afo_animals ADD COLUMN count_value REAL')
        conn.execute('UPDATE afo_animals SET count=NULL, count_value=12')
    inputs = _load(package, mode='statistical')
    ctx = _ctx(inputs)
    ctx.inputs.parcel_ids = ['1','2','3','4']
    response = AnnualResponseState(np.ones((4,2,2)))
    _, ledger = initialize_mass_balance(ctx, response_state=response)
    assert all(row['tn_surface_export_fraction'] == pytest.approx(.35) for row in ledger)
    assert all(row['animal_n_produced_kg'] == pytest.approx(12*365*.36*reference_excretion_factors()['beef']['tn_kg_1000kg_day']['mean']) for row in ledger)
    assert response.afo.feedlot_pathway_rates[0,0,0] > 0


@pytest.mark.parametrize("domain_default", [True, False])
@pytest.mark.parametrize("huc", ["05090000", "050900000001"])
def test_statistical_huc_hydrology_inheritance(tmp_path, domain_default, huc):
    """Verify statistical HUC hydrology inheritance.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    domain_default : bool
        Domain default selected by the parameterized test.
    huc : str
        Canonical HUC identifier at either eight- or twelve-digit resolution.
    """
    package = _mass_package(tmp_path)
    with sqlite3.connect(package) as conn:
        conn.execute('DROP TABLE afo_hydrology')
        pd.DataFrame([
            dict(pid=None, huc_id=None, annual_runoff_mm=100., annual_precip_mm=800.),
            dict(pid=None, huc_id=huc, annual_runoff_mm=250., annual_precip_mm=1100.),
            dict(pid=3, huc_id=None, annual_runoff_mm=400., annual_precip_mm=1200.),
        ]).to_sql('afo_hydrology', conn, index=False)
        if not domain_default:
            conn.execute("DELETE FROM afo_hydrology WHERE pid IS NULL AND huc_id IS NULL")
    parcel_package = tmp_path / 'parcels.gpkg'
    with sqlite3.connect(parcel_package) as conn:
        pd.DataFrame([dict(pid=1,huc_id=huc),dict(pid=2,huc_id=huc),
                      dict(pid=3,huc_id=huc),dict(pid=4,huc_id=huc[:-1] + '2')]
                    ).to_sql('parcel_huc',conn,index=False)
    # Parcel 2 inherits HUC hydrology even though it is ineligible. Parcel 4
    # has no HUC hydrology, so it appears only when a domain default exists.
    parcels = _parcels().iloc[[3, 1, 2, 0]]
    loaded = load_afo_inputs(package, parcels, ['TN', 'TP'], method='mass_based',
                             mode='statistical', pathways=['surface', 'subsurface'],
                             parcel_path=parcel_package)
    expected_order = ['4', '2', '3', '1'] if domain_default else ['2', '3', '1']
    assert list(loaded['hydrology']) == expected_order
    assert loaded['hydrology']['1']['annual_runoff_mm'] == 250.
    assert loaded['hydrology']['3']['annual_runoff_mm'] == 400.
    if domain_default:
        assert loaded['hydrology']['4']['annual_runoff_mm'] == 100.
    assert loaded['hydrology']['1'] is loaded['hydrology']['2']


def test_statistical_missing_precipitation_is_rejected(tmp_path):
    """Verify statistical missing precipitation is rejected.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    package = _mass_package(tmp_path)
    with sqlite3.connect(package) as conn:
        conn.execute('UPDATE afo_hydrology SET annual_precip_mm=NULL')
    with pytest.raises(ValueError, match='annual_precip_mm'):
        _load(package,mode='statistical')


@pytest.mark.parametrize('runoff,expected_factor', [(0.,0.),(100.,.5),(200.,1.),(400.,2.),(10000.,5.)])
def test_statistical_runoff_option_scales_and_caps(tmp_path, runoff, expected_factor):
    """Verify statistical runoff option scales and caps.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    runoff : float
        Runoff selected by the parameterized test.
    expected_factor : float
        Expected factor selected by the parameterized test.
    """
    path = _mass_package(tmp_path)
    with sqlite3.connect(path) as con:
        con.execute('UPDATE afo_hydrology SET annual_runoff_mm=?', (runoff,))
        # For this test the host feedlot runoff is independent of field runoff.
    inp = _load(path,mode='statistical', runoff_adjusted_export=True,reference_runoff_mm=200.)
    ctx=_ctx(inp)
    ctx.inputs.parcel_ids=['1','2','3','4']
    response = AnnualResponseState(np.ones((4,2,2)))
    _,ledger=initialize_mass_balance(ctx, response_state=response)
    assert all(row['runoff_mm'] == runoff for row in ledger)
    assert all(row['runoff_adjusted_export'] is True for row in ledger)
    assert all(row['tn_effective_export_fraction'] == pytest.approx(min(1., .2*runoff/200.)) for row in ledger)
    assert all(row['tp_effective_export_fraction'] == pytest.approx(min(1., .04*runoff/200.)) for row in ledger)


def test_default_statistical_requires_only_feedlot_hydrology(tmp_path):
    """Verify default statistical requires only feedlot hydrology.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path=_mass_package(tmp_path)
    with sqlite3.connect(path) as con:
        con.execute('UPDATE afo_hydrology SET annual_runoff_mm=NULL')
    inp=_load(path,mode='statistical')
    ctx=_ctx(inp)
    ctx.inputs.parcel_ids=['1','2','3','4']
    response = AnnualResponseState(np.ones((4,2,2)))
    _,ledger=initialize_mass_balance(ctx, response_state=response)
    assert all(row['runoff_mm'] is None for row in ledger)
    assert all(row['tn_effective_export_fraction']==pytest.approx(.2) for row in ledger)
    with pytest.raises(ValueError,match='annual_runoff_mm'):
        _load(path,mode='statistical',runoff_adjusted_export=True,reference_runoff_mm=200.)


@pytest.mark.parametrize('kwargs,error', [
    ({'runoff_adjusted_export': True},'reference_runoff_mm'),
    ({'runoff_adjusted_export': True,'reference_runoff_mm': -1},'reference_runoff_mm'),
    ({'reference_runoff_mm': 100},'requires runoff_adjusted_export'),
    ({'runoff_adjusted_export': 'true'},'must be boolean'),
])
def test_runoff_config_validation(tmp_path, kwargs, error):
    """Verify runoff config validation.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    kwargs : dict
        Kwargs selected by the parameterized test.
    error : str
        Exception or fault specification exercised by this regression.
    """
    with pytest.raises(ValueError,match=error):
        _load(_mass_package(tmp_path), **kwargs)


def test_legacy_aple_coefficients_cannot_silently_pass(tmp_path):
    """Verify legacy aple coefficients cannot silently pass.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = _mass_package(tmp_path)
    with sqlite3.connect(path) as con:
        con.execute('ALTER TABLE afo_manure_management ADD COLUMN wep_fraction REAL')
        con.execute('UPDATE afo_manure_management SET wep_fraction=.4')
    with pytest.raises(ValueError,match='obsolete APLE parameters'):
        _load(path)


def test_invalid_fraction_distribution_fails_early(tmp_path):
    """Verify invalid fraction distribution fails early.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = _mass_package(tmp_path)
    with sqlite3.connect(path) as con:
        con.execute('UPDATE afo_manure_management SET tp_surface_export_fraction=2')
    with pytest.raises(ValueError,match='tp_surface_export_fraction'):
        _load(path)


def test_no_manure_months_in_mass_based_allocation(tmp_path):
    """Verify no manure months in mass based allocation.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    inp = _load(_mass_package(tmp_path), mode='statistical')
    ctx=_ctx(inp)
    ctx.inputs.parcel_ids=['1','2','3','4']
    response = AnnualResponseState(np.ones((4,2,2)))
    assigns, ledger=initialize_mass_balance(ctx, response_state=response)
    assert all('manure_months' not in row for row in assigns + ledger)
    assert all('season' not in row and 'wep_fraction' not in row for row in ledger)
