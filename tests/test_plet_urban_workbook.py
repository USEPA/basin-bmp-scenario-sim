"""Offline PLET urban worksheet and HUC12 persistence checks."""

from contextlib import closing
import sqlite3

import geopandas as gpd
import pandas as pd
import pytest

from test_create_plet_model_inputs import HUC_A, HUC_B, synthetic_inputs
from utils.create_plet_model_inputs import workbook_tables
from utils.create_plet_vary_inputs import create_vary_inputs
from utils.download_wbd_huc12 import read_existing_parameter_tables, write_huc12_package
from utils.plet_urban import urban_categories


@pytest.fixture
def urban_sheets():
    """Build distinct HUC mixtures with shuffled references and zero-share rows.

    Returns
    -------
    dict
        Worksheets using the column names from the EPA export.
    """
    shares = pd.DataFrame({
        "WATERSHED": [HUC_B, HUC_A],
        "COMMERCIAL_PERC": [0, 15], "INDUSTRIAL_PERC": [0, 10],
        "INSTITUTIONAL_PERC": [0, 10], "TRANSPORTATION_PERC": [0, 10],
        "MULTI_FAMILY_PERC": [0, 10], "SINGLE_FAMILY_PERC": [0, 30],
        "URBAN_CULTIVATED": [0, 5], "VACANT": [100, 5], "OPEN_SPACE_PERC": [0, 5],
    })
    curves = pd.DataFrame({
        "SHG": ["Commercial", "Industrial", "Institutional", "Transportation", "Multi-Family",
                "Single-Family", "Urban Cultivated", "Vacant-Developed", "Open Space"],
        **{group: list(range(start, start + 9)) for group, start in zip("ABCD", [30, 40, 50, 60])},
    }).iloc[::-1]
    concentrations = pd.DataFrame({
        "POLLUTANT": ["TSS", "TP", "TN"],
        "TRANSPORT": [150, .5, 3], "SINGLE_FAMILY": [100, .4, 2.2],
        "COMMERCIAL": [75, .2, 2], "INDUSTRIAL": [120, .4, 2.5],
        "INSTITUTIONAL": [67, .3, 1.8], "MULTI_FAMILY": [100, .4, 2.2],
        "URBAN_CULTIVATED": [150, .3, 1.9], "VACANT": [70, .15, 1.5],
        "OPEN_SPACE": [70, .15, 1.5],
    })
    return {"8. Urban Land Use Distribution": shares, "6a. Detailed Urban Reference": curves,
            "Urban pollutant concentration": concentrations}


@pytest.mark.parametrize("include_bod", [False, True])
def test_urban_references_survive_refresh_and_stochastic_conversion(
    synthetic_inputs, urban_sheets, tmp_path, include_bod,
):
    """Test every join independently from worksheet and HUC order.

    Parameters
    ----------
    synthetic_inputs : tuple
        Small nonurban workbook and matching HUC polygons.
    urban_sheets : dict
        Three urban worksheets.
    tmp_path : pathlib.Path
        Output directory for GeoPackage copies.
    include_bod : bool
        Whether the workbook also contains BOD concentrations.
    """
    book, polygons = synthetic_inputs
    if include_bod:
        concentrations = urban_sheets["Urban pollutant concentration"]
        concentrations.loc[3] = ["BOD", *range(10, 19)]
    sheets = pd.read_excel(book, engine="calamine", sheet_name=None, dtype={"WATERSHED": str})
    with pd.ExcelWriter(book, engine="xlsxwriter") as writer:
        for name, frame in {**sheets, **urban_sheets}.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    tables, hydrology = workbook_tables(book, {HUC_A, HUC_B})
    assert "urban" not in set(tables["surface_concentration"].land_cover)
    assert len(tables["subsurface_concentration"].query("land_cover == 'urban'")) == 4
    assert len(hydrology["infiltration_fraction"].query("land_cover == 'urban'")) == 4
    detail = tables["plet_urban_categories"]
    assert len(detail) == 18 and ("bod_mg_l" in detail) == include_bod
    rows = detail.set_index(["huc_id", "category"])
    if include_bod:
        assert rows.at[(HUC_A, "transportation"), "bod_mg_l"] == 10
    assert rows.at[(HUC_A, "transportation"), "cn_d"] == 63
    assert rows.at[(HUC_B, "vacant_developed"), "area_fraction"] == 1
    assert rows.at[(HUC_A, "transportation"), "tss_mg_l"] == 150
    assert rows.at[(HUC_A, "urban_cultivated"), "tn_mg_l"] == 1.9
    assert rows.at[(HUC_A, "open_space"), "tp_mg_l"] == .15
    # Equation 55 weights the pervious share by land-use area.
    pervious = detail.area_fraction * (1 - detail.impervious_fraction)
    assert pervious.groupby(detail.huc_id).sum().to_dict() == pytest.approx({HUC_A: .4565, HUC_B: .30})

    fixed, varied = tmp_path / "fixed.gpkg", tmp_path / "varied.gpkg"
    hucs = gpd.read_file(polygons, layer="hucs")
    write_huc12_package(fixed, hucs, tables)
    write_huc12_package(fixed, hucs, read_existing_parameter_tables(fixed))
    create_vary_inputs(polygons, fixed, tmp_path / "parcel_copy.gpkg", varied)
    for path in (fixed, varied):
        with closing(sqlite3.connect(path)) as db:
            assert db.execute(
                "SELECT data_type FROM gpkg_contents WHERE table_name='plet_urban_categories'"
            ).fetchone() == ("attributes",)
        actual = read_existing_parameter_tables(path)["plet_urban_categories"]
        pd.testing.assert_frame_equal(actual, detail, check_dtype=False)


def test_partial_urban_export_is_rejected(synthetic_inputs, urban_sheets):
    """Reject missing urban worksheets instead of silently selecting a fallback.

    Parameters
    ----------
    synthetic_inputs : tuple
        Nonurban workbook and HUC polygons.
    urban_sheets : dict
        Three urban worksheets.
    """
    book, _ = synthetic_inputs
    sheets = pd.read_excel(book, engine="calamine", sheet_name=None, dtype={"WATERSHED": str})
    sheets["6a. Detailed Urban Reference"] = urban_sheets["6a. Detailed Urban Reference"]
    with pd.ExcelWriter(book, engine="xlsxwriter") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    with pytest.raises(ValueError, match="Incomplete PLET urban export"):
        workbook_tables(book, {HUC_A})


@pytest.mark.parametrize("sheet, column, value, message", [
    ("8. Urban Land Use Distribution", "COMMERCIAL_PERC", -1, "area_fraction"),
    ("8. Urban Land Use Distribution", "VACANT", 99, "must sum"),
    ("6a. Detailed Urban Reference", "SHG", "Industrial", "curve row"),
    ("6a. Detailed Urban Reference", "B", 0, "cn_b"),
    ("6a. Detailed Urban Reference", "C", 101, "cn_c"),
    ("Urban pollutant concentration", "POLLUTANT", "TN", "TN row"),
    ("Urban pollutant concentration", "OPEN_SPACE", float("nan"), "tss_mg_l"),
    ("Urban pollutant concentration", "COMMERCIAL", -1, "tss_mg_l"),
])
def test_invalid_urban_export(urban_sheets, sheet, column, value, message):
    """Reject invalid shares, curve numbers, concentration values and labels.

    Parameters
    ----------
    urban_sheets : dict
        Input worksheets.
    sheet, column : str
        Cell location to change in the first record.
    value : object
        Invalid cell value.
    message : str
        Expected error text.
    """
    urban_sheets[sheet].loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        urban_categories({HUC_A, HUC_B},
                         urban_sheets["8. Urban Land Use Distribution"].set_index("WATERSHED"),
                         urban_sheets["6a. Detailed Urban Reference"],
                         urban_sheets["Urban pollutant concentration"])
