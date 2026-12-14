"""Independent nutrient checks from an EPA-format fixture to annual parcel loads."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from basin_bmp_sim.config.annual import plet_rusle
from basin_bmp_sim.science.formulations.plet_rusle.pathway_loads import (
    calculate_plet_pathway_load_rates,
)
from basin_bmp_sim.science.formulations.plet_rusle.sampling import _sample_concentrations
from test_create_plet_model_inputs import HUC_A, HUC_B, synthetic_inputs
from test_input_scopes import Ctx, Logger, inputs, resolve, write_tables
from utils.create_plet_model_inputs import workbook_tables
from utils.create_plet_vary_inputs import create_vary_inputs
from utils.download_wbd_huc12 import read_existing_parameter_tables, write_huc12_package
from utils.plet_nutrients import nutrient_tables


def test_workbook_chemistry_reaches_the_correct_parcel_and_pathway(inputs, synthetic_inputs):
    """Check independent Table 7 and 7a values through scope resolution and sampling.

    Parameters
    ----------
    inputs : tuple
        Temporary parcel, HUC and domain packages for five parcels.
    synthetic_inputs : tuple
        Two-watershed PLET workbook and geometry.
    """
    cfg, paths, parcels, hucs = inputs
    hucs["huc_id"] = [HUC_A, HUC_B]
    hucs.to_file(paths["huc_parameters"], layer="hucs", engine="pyogrio")
    tables, _ = workbook_tables(synthetic_inputs[0], set(hucs.huc_id))
    write_tables(paths["huc_parameters"],
                 input_surface_concentration=tables["surface_concentration"],
                 input_subsurface_concentration=tables["subsurface_concentration"])
    write_tables(
        paths["parcels"],
        input_land_cover=[{"pid": None, "value": "cropland"},
                          {"pid": 3, "value": "forest"}, {"pid": 4, "value": "pastureland"}],
        input_surface_concentration=[{"pid": 2, "pollutant": "TN", "value": 8.0, "units": "mg/L"}],
        input_subsurface_concentration=[
            {"pid": None, "pollutant": "TP", "value": 9.0, "units": "mg/L"},
            {"pid": 5, "pollutant": "TP", "value": 0.2, "units": "mg/L"},
        ],
    )
    logger = Logger()
    source = plet_rusle._assemble_plet_concentration_source(
        cfg, logger, input_tables=resolve(cfg, parcels),
    )
    nutrients = ["TN", "TP"]
    rows = plet_rusle._load_pollutant_concentrations(source, nutrients, logger, parcel_ids=parcels.pid)
    runoff, groundwater = plet_rusle._split_plet_concentrations(rows)
    ids = list(map(str, parcels.pid))
    surface = _sample_concentrations(Ctx(), runoff, ids)
    subsurface = _sample_concentrations(Ctx(), groundwater, ids, process="groundwater_concentrations")

    # Parcels 1-2 are low density, 3-5 high density. Overrides are pathway specific.
    assert surface == [
        {"TN": 1.90, "TP": 0.30}, {"TN": 8.0, "TP": 0.30}, {"TN": 2.42, "TP": 0.21},
        {"TN": 7.00, "TP": 0.60}, {"TN": 4.40, "TP": 0.50},
    ]
    assert subsurface == [
        {"TN": 1.44, "TP": 0.063}, {"TN": 1.44, "TP": 0.063}, {"TN": 0.11, "TP": 0.009},
        {"TN": 1.44, "TP": 0.063}, {"TN": 1.44, "TP": 0.2},
    ]

    # One 2-inch event, S = 2 inches, Ia = 0, Q = 2² / (2 + 2) = 1 inch.
    # Infiltration is also 1 inch. At 1 mg/L, 254,000 L/ha gives 0.254 kg/ha.
    parameters = dict(avg_rain_in=2, rain_days=1, runoff_day_fraction=1,
                      cn=1000 / 12, ia_ratio=0, infiltration_fraction=0.5)
    for changes, expected in [
        ({}, [[0.4826, 0.36576], [0.0762, 0.016002]]),
        ({"infiltration_fraction": 0}, [[0.4826, 0], [0.0762, 0]]),
        ({"cn": 50, "ia_ratio": 0.2}, [[0, 0.36576], [0, 0.016002]]),
    ]:
        rates = calculate_plet_pathway_load_rates(
            {**parameters, **changes}, surface[0], subsurface[0], nutrients,
        )
        np.testing.assert_allclose(rates, expected, rtol=1e-12, atol=1e-14)


@pytest.fixture
def nutrient_sheets(synthetic_inputs):
    """Read the two-HUC export into editable input frames.

    Parameters
    ----------
    synthetic_inputs : tuple
        Synthetic PLET workbook and geometry paths.

    Returns
    -------
    dict
        Named input frames for the nutrient converter.
    """
    book = pd.read_excel(synthetic_inputs[0], engine="calamine", sheet_name=None, dtype={"WATERSHED": str})
    return dict(hucs={HUC_A, HUC_B},
                watershed=book["1. Watershed Land Use"].set_index("WATERSHED"),
                animals=book["2. Agricultural Animals"].set_index("WATERSHED"),
                weights=book["Animal Weight"], runoff=book["7. Nutrient Concentration"],
                groundwater=book["7a. Nutrient Concentration"])


def test_ambiguous_area_and_positive_unmapped_animals(nutrient_sheets):
    """Require a decision for conflicting acreage bases and unweighted cohorts.

    Parameters
    ----------
    nutrient_sheets : dict
        Synthetic PLET worksheets.
    """
    sheets = nutrient_sheets
    sheets["animals"].loc[HUC_A, "SWINE"] = 1
    sheets["watershed"].loc[HUC_A, "TOTAL"] = 20
    with pytest.raises(ValueError, match="--density-area"):
        nutrient_tables(**sheets, manure_source=None, density_area=None)
    # One 200 lb hog raises this HUC from 1500 to 1520 lb/agricultural acre.
    for basis, expected in (("agricultural", 2.9), ("watershed", 1.9)):
        tables = nutrient_tables(**sheets, manure_source=None, density_area=basis)
        rates = tables["surface_concentration"].set_index(["huc_id", "land_cover", "pollutant"])
        assert rates.at[(HUC_A, "cropland", "TN"), "value"] == expected
    sheets["animals"]["YOUNG_BEEF"] = 1
    with pytest.raises(ValueError, match="Animal Weight YOUNG_BEEF"):
        nutrient_tables(**sheets, manure_source=None, density_area="watershed")


@pytest.mark.parametrize("sheet,column,value", [
    ("runoff", "LANDUSE", "7. Forest"),
    ("groundwater", "LANDUSE", "Forest"),
    ("runoff", "N", -1),
    ("groundwater", "P", np.nan),
    ("animals", "NUM_MON_MANURE_CROP", 13),
    ("animals", "NUM_MON_MANURE_PAST", -1),
    ("animals", "SWINE", -1),
])
def test_invalid_chemistry_is_rejected(nutrient_sheets, sheet, column, value):
    """Reject invalid observations and ambiguous lookups.

    Parameters
    ----------
    nutrient_sheets : dict
        Synthetic PLET worksheets.
    sheet, column : str
        Location of a bad value in the export.
    value : object
        Invalid reference label or numeric cell.
    """
    table = nutrient_sheets[sheet]
    table.loc[table.index[0], column] = value
    with pytest.raises(ValueError, match="Duplicate|nonnegative|months"):
        nutrient_tables(**nutrient_sheets, density_area=None, manure_source="external")


def test_manure_policy_survives_huc_refresh_and_stochastic_conversion(
    synthetic_inputs, tmp_path,
):
    """Verify month weighting, provenance and independent pathway envelopes.

    Parameters
    ----------
    synthetic_inputs : tuple
        Temporary workbook and HUC polygons.
    tmp_path : pathlib.Path
        Output directory for this conversion.
    """
    workbook, polygons = synthetic_inputs
    sheets = pd.read_excel(workbook, engine="calamine", sheet_name=None, dtype={"WATERSHED": str})
    animals = sheets["2. Agricultural Animals"]
    animals["NUM_MON_MANURE_CROP"] = animals.WATERSHED.astype(str).map({HUC_A: 3.5, HUC_B: 12})
    animals["NUM_MON_MANURE_PAST"] = 6
    with pd.ExcelWriter(workbook, engine="xlsxwriter") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)

    ids = {HUC_A, HUC_B}
    with pytest.raises(ValueError, match="--manure-source"):
        workbook_tables(workbook, ids)
    external, _ = workbook_tables(workbook, ids, manure_source="external")
    background = external["surface_concentration"].set_index(["huc_id", "land_cover", "pollutant"])
    assert background.at[(HUC_A, "cropland", "TN"), "value"] == 1.9
    assert "plet_manure_months" not in background
    tables, _ = workbook_tables(workbook, ids, manure_source="workbook")
    assert tables["subsurface_concentration"].equals(external["subsurface_concentration"])
    fixed = tmp_path / "fixed.gpkg"
    variable = tmp_path / "variable.gpkg"
    hucs = gpd.read_file(polygons, layer="hucs")
    write_huc12_package(fixed, hucs, tables)
    write_huc12_package(fixed, hucs, read_existing_parameter_tables(fixed))
    create_vary_inputs(polygons, fixed, tmp_path / "parcel_copy.gpkg", variable)
    for path, column in ((fixed, "value"), (variable, "p50")):
        result = read_existing_parameter_tables(path)
        surface = result["surface_concentration"].set_index(["huc_id", "land_cover", "pollutant"])
        groundwater = result["subsurface_concentration"].set_index(["huc_id", "land_cover", "pollutant"])
        crop = (HUC_A, "cropland", "TN")
        assert surface.at[crop, column] == pytest.approx((8.5 * 1.9 + 3.5 * 8.1) / 12)
        assert surface.at[crop, "plet_manure_months"] == 3.5
        assert surface.at[(HUC_B, "cropland", "TP"), column] == 4.
        assert surface.at[(HUC_A, "pastureland", "TP"), column] == pytest.approx(.5)
        assert groundwater.at[crop, column] == 1.44
        assert "Table 7a" in groundwater.at[crop, "notes"]
        assert "Table 7 runoff" in surface.at[crop, "notes"]
