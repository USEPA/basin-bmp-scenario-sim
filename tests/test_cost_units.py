"""Physical cost rates use declared dimensions and canonical unit conversions."""

import pytest

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.common.units import canonical_cost_unit, convert_cost_value


def _inventory(components, *, cps=340, area_ha=2.0, perim_m=1000.0):
    """Generate one deterministic design with the supplied additive costs.

    Parameters
    ----------
    components : list of dict
        Canonical unit and statistics mappings used to cost one placement.
    cps : int, optional
        Practice code selecting the physical design family.
    area_ha : float, optional
        Host area in hectares.
    perim_m : float, optional
        Host perimeter in metres.

    Returns
    -------
    dict
        One validated inventory with its realized physical dimensions and cost.
    """
    strategy = BMPStrategy({
        'schema_version': 1, 'base_seed': 42, 'n_realizations': 1,
        'max_placements': 1, 'deterministic_design': True,
        'practices': [{'cps': cps, 'weight': 1, 'cost_components': components}],
        'parcels': [{'pid': 'field', 'area_ha': area_ha, 'perim_m': perim_m,
                     'weight': 1, 'eligible_cps': [cps], 'downstream_pid': None}],
    })
    return strategy.generate(1, 42)


@pytest.mark.parametrize('unit,canonical,factor', [
    ('USD/ha', 'usd/ha', 1.0), ('USD per ha', 'usd/ha', 1.0),
    ('USD/ac', 'usd/ha', 1 / 0.40468564224),
    ('USD/m', 'usd/m', 1.0), ('USD/ft', 'usd/m', 1 / 0.3048),
    ('USD/project', 'usd/project', 1.0), ('USD per project', 'usd/project', 1.0),
])
def test_cost_rate_units_convert_without_changing_dimensions(unit, canonical, factor):
    """Normalize monetary rates while preserving the physical cost dimension.

    Parameters
    ----------
    unit : str
        Supplied cost-rate unit notation.
    canonical : str
        Expected hectare, metre or project rate unit.
    factor : float
        Multiplicative input-to-canonical conversion.
    """
    name, scale = canonical_cost_unit(unit)
    assert name == canonical
    assert scale == pytest.approx(factor)
    assert convert_cost_value(100, unit) == pytest.approx(100 * factor)


@pytest.mark.parametrize('unit,rate,expected', [
    ('usd/ha', 100, 200), ('usd/project', 750, 750),
])
def test_field_cost_scales_area_but_charges_projects_once(unit, rate, expected):
    """An infield project is not multiplied by the host's two hectares.

    Parameters
    ----------
    unit : str
        Canonical area or project rate unit.
    rate : float
        Fixed economic input rate.
    expected : float
        Expected cost of the complete placement in USD.
    """
    inventory = _inventory([{'unit': unit, 'statistics': {'value': rate}}])
    assert inventory['placements'][0]['cost_usd'] == expected
    assert inventory['total_cost_usd'] == expected


def test_grassed_cost_uses_realized_length_and_width():
    """Area and length components use the same realized waterway geometry."""
    inventory = _inventory([
        {'unit': 'usd/m', 'statistics': {'value': 10}},
        {'unit': 'usd/ha', 'statistics': {'value': 100}},
    ], cps=412)
    length_m = 0.25 * 1000
    area_ha = length_m * (35 * 0.3048) / 10000
    assert inventory['total_cost_usd'] == 2526.67
    assert inventory['placements'][0]['design']['cost_quantity_ha'] == pytest.approx(area_ha)


def test_wetland_cost_combines_installation_and_earthwork():
    """A fixed project charge is added to the actual wetland footprint cost."""
    inventory = _inventory([
        {'unit': 'usd/project', 'statistics': {'value': 1000}},
        {'unit': 'usd/ha', 'statistics': {'value': 20000}},
    ], cps=656, area_ha=2.5)
    assert inventory['placements'][0]['design']['cost_quantity_ha'] == 0.5
    assert inventory['total_cost_usd'] == 11000
