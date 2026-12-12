"""Scope resolution and input validation for detailed urban PLET runs."""

import logging

import pandas as pd
import pytest

from basin_bmp_sim.config.annual.inputs import load_and_validate_all
from basin_bmp_sim.config.annual.settings import normalize_config, validate_config
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs

from annual_input_fixtures import evaluate_loaded
from test_input_scopes import Logger, inputs, plet_domain_tables, resolve, write_tables


@pytest.fixture
def urban(inputs):
    """Set up one urban HUC and one forest HUC.

    Parameters
    ----------
    inputs : tuple
        Parcel, domain and HUC GeoPackage fixture.

    Returns
    -------
    tuple
        Configuration, package paths, parcels and nine valid category rows.
    """
    cfg, paths, parcels, _ = inputs
    cfg["load_generation"] = {"mode": "plet_rusle"}
    write_tables(paths["domain"], input_land_cover=[{"value": "forest"}])
    write_tables(paths["huc_parameters"], input_land_cover=[{"huc_id": "05090202", "value": "developed"}])
    categories = [
        "commercial", "industrial", "institutional", "transportation", "multi_family",
        "single_family", "urban_cultivated", "vacant_developed", "open_space",
    ]
    rows = pd.DataFrame({
        "id": range(1, 10), "huc_id": "05090202", "category": categories,
        "area_fraction": [0.5, 0.5] + [0.0] * 7, "impervious_fraction": 0.5,
        "cn_a": 45, "cn_b": 61, "cn_c": 83, "cn_d": 100,
        "tn_mg_l": 2.0, "tp_mg_l": 0.0, "tss_mg_l": 45.0,
    })
    return cfg, paths, parcels, rows


def test_urban_uses_effective_classification_and_only_exact_surface_overrides(urban):
    """Keep exact urban overrides and retain normal precedence elsewhere.

    Parameters
    ----------
    urban : tuple
        Scoped inputs with category rows for one HUC.
    """
    cfg, paths, parcels, rows = urban
    write_tables(
        paths["huc_parameters"],
        plet_urban_categories=rows.assign(bod_mg_l=1.5),
        input_surface_concentration=[{"huc_id": "05090202", "pollutant": "TP", "value": 8}],
        input_subsurface_concentration=[{"huc_id": "05090202", "pollutant": "TP", "value": 2}],
    )
    write_tables(paths["domain"], input_surface_concentration=[{"pollutant": "TN", "value": 4}])
    write_tables(
        paths["parcels"],
        input_land_cover=[{"pid": 2, "value": "forest"}],
        input_surface_concentration=[
            {"pid": None, "pollutant": "TSS", "value": 10},
            {"pid": 1, "pollutant": "nitrogen", "mean": 3, "sd": 0.3, "sample_group": "override"},
        ],
    )
    tables = resolve(cfg, parcels)
    detailed = tables["plet_urban_categories"]
    assert list(detailed.columns) == ["pid", *rows.columns[1:], "bod_mg_l"]
    assert detailed.pid.tolist() == [1] * 9
    assert set(detailed.category) == set(rows.category)
    assert detailed.bod_mg_l.eq(1.5).all()
    surface = tables["input_surface_concentration"].set_index(["pid", "pollutant"])
    assert set(surface.loc[1].index) == {"TN"}
    assert surface.loc[(1, "TN"), ["mean", "sd", "sample_group"]].tolist() == [3, 0.3, "override"]
    assert surface.loc[(2, "TP"), "value"] == 8
    assert surface.loc[(2, "TN"), "value"] == 4
    assert surface.loc[(2, "TSS"), "value"] == 10
    groundwater = tables["input_subsurface_concentration"]
    assert set(groundwater.pid) == {1, 2}
    assert groundwater.value.eq(2).all()


def test_parcel_only_defaults_do_not_leak_to_urban_parcels(urban):
    """Expand generic surface concentrations only to nonurban parcels.

    Parameters
    ----------
    urban : tuple
        Scoped inputs with category rows for one HUC.
    """
    cfg, paths, parcels, rows = urban
    cfg["load_generation"]["urban_method"] = "categories"
    write_tables(paths["huc_parameters"], plet_urban_categories=rows)
    write_tables(
        paths["parcels"],
        parcel_huc=[{"pid": pid, "huc_id": "05090202" if pid in (2, 3) else "05090203"}
                    for pid in parcels.pid],
        input_surface_concentration=[{"pid": None, "pollutant": "TN", "value": 4, "units": "mg/L"}],
    )
    tables = resolve(cfg, parcels)
    detailed = tables["plet_urban_categories"]
    assert detailed.groupby("pid").size().to_dict() == {2: 9, 3: 9}
    assert detailed.huc_id.eq("05090202").all()
    assert "bod_mg_l" not in detailed
    assert set(tables["input_surface_concentration"].pid) == {1, 4, 5}
    subset = parcels[parcels.pid.isin([2, 3])].copy()
    subset.attrs["source_pid_universe"] = parcels.pid
    empty = resolve(cfg, subset)["input_surface_concentration"]
    assert empty.empty
    assert set(empty.columns) == {"pid", "pollutant", "value", "units"}


def test_mode_switches_and_missing_category_table(urban):
    """Require explicit categories and bypass unrelated or unused category data.

    Parameters
    ----------
    urban : tuple
        Scoped inputs with category rows for one HUC.
    """
    cfg, paths, parcels, rows = urban
    write_tables(paths["parcels"], input_surface_concentration=[{"pid": None, "pollutant": "TN", "value": 2}])
    assert "plet_urban_categories" not in resolve(cfg, parcels)
    cfg["load_generation"]["urban_method"] = "categories"
    with pytest.raises(ValueError, match="requires plet_urban_categories"):
        resolve(cfg, parcels)
    with pytest.raises(ValueError, match="requires plet_urban_categories"):
        resolve({**cfg, "huc_parameters": None, "domain": None}, parcels)
    write_tables(paths["huc_parameters"], plet_urban_categories=rows.head(1))
    for generation in ({"mode": "plet_rusle", "urban_method": "aggregate"}, {"mode": "statistical"}):
        tables = resolve({**cfg, "load_generation": generation}, parcels)
        assert "plet_urban_categories" not in tables
        assert tables["input_surface_concentration"].pid.isna().all()


@pytest.mark.parametrize(("column", "bad", "message"), [
    ("category", "vacant", "unknown category"),
    ("category", " INDUSTRIAL ", "duplicate rows"),
    ("huc_id", "05090209", "absent from the spatial layer"),
    ("huc_id", "foo", "Invalid HUC"),
    ("impervious_fraction", 1.01, "impervious_fraction"),
    ("area_fraction", -0.01, "area_fraction"),
    ("area_fraction", 0.49, "sum to 1"),
    ("cn_a", 0, "cn_a"),
    ("cn_d", 101, "cn_d"),
    ("tn_mg_l", -1, "tn_mg_l"),
    ("tp_mg_l", float("inf"), "tp_mg_l"),
    ("tss_mg_l", None, "tss_mg_l"),
])
def test_invalid_category_inputs(urban, column, bad, message):
    """Reject malformed HUC keys, category keys, shares and physical quantities.

    Parameters
    ----------
    urban : tuple
        Scoped inputs with category rows for one HUC.
    column : str
        Field to corrupt.
    bad : object
        Invalid replacement.
    message : str
        Expected validation diagnostic.
    """
    cfg, paths, parcels, rows = urban
    rows.loc[0, column] = bad
    write_tables(paths["huc_parameters"], plet_urban_categories=rows)
    with pytest.raises(ValueError, match=message):
        resolve(cfg, parcels)


def test_missing_urban_coverage_and_required_columns(urban):
    """Require complete active HUC coverage, including zero-share categories.

    Parameters
    ----------
    urban : tuple
        Scoped inputs with category rows for one HUC.
    """
    cfg, paths, parcels, rows = urban
    for incomplete in (rows.head(8), rows.assign(huc_id="05090203")):
        write_tables(paths["huc_parameters"], plet_urban_categories=incomplete)
        with pytest.raises(ValueError, match="nine categories.*05090202"):
            resolve(cfg, parcels)
    write_tables(paths["huc_parameters"], plet_urban_categories=rows.drop(columns="cn_c"))
    with pytest.raises(ValueError, match="cn_c"):
        resolve(cfg, parcels)
    write_tables(paths["huc_parameters"], plet_urban_categories=rows)
    cfg["pollutants"] = "BOD"
    with pytest.raises(ValueError, match="bod_mg_l"):
        resolve(cfg, parcels)


def test_huc_keys_bind_mixtures_and_ignore_overlap_weights(urban):
    """Keep distinct HUC area shares independent of assignment overlap.

    Parameters
    ----------
    urban : tuple
        Scoped inputs with category rows for one HUC.
    """
    cfg, paths, parcels, rows = urban
    other = rows.assign(huc_id="05090203", area_fraction=[1.0] + [0.0] * 8, tn_mg_l=9.0)
    write_tables(
        paths["huc_parameters"],
        plet_urban_categories=pd.concat([other, rows], ignore_index=True),
    )
    write_tables(
        paths["parcels"],
        parcel_huc=[{"pid": pid, "huc_id": "05090202" if pid <= 2 else "05090203", "area_fraction": 0.8}
                    for pid in parcels.pid],
        input_land_cover=[{"pid": 4, "value": "urban"}],
    )
    categories = resolve(cfg, parcels)["plet_urban_categories"]
    assert categories.groupby("pid").area_fraction.sum().to_dict() == {1: 1.0, 2: 1.0, 4: 1.0}
    commercial = categories[categories.category == "commercial"].set_index("pid")
    assert commercial.area_fraction.to_dict() == {1: 0.5, 2: 0.5, 4: 1.0}
    assert commercial.tn_mg_l.to_dict() == {1: 2.0, 2: 2.0, 4: 9.0}
    forest = parcels[parcels.pid.isin([3, 5])].copy()
    forest.attrs["source_pid_universe"] = parcels.pid
    assert resolve(cfg, forest)["plet_urban_categories"].empty


@pytest.mark.parametrize(("mode", "method", "message"), [
    ("statistical", "aggregate", "requires plet_rusle"),
    ("statistical", "categories", "requires plet_rusle"),
    ("plet_rusle", "mistyped", "categories.*aggregate"),
    ("plet_rusle", "categories", "requires huc_parameters"),
])
def test_urban_method_config_errors(mode, method, message):
    """Catch unsupported methods and absent HUC packages before file loading.

    Parameters
    ----------
    mode : str
        Load generation mode.
    method : str
        Requested urban treatment.
    message : str
        Expected configuration diagnostic.
    """
    cfg = normalize_config({"load_generation": {"mode": mode, "urban_method": method}})
    with pytest.raises(ValueError, match=message):
        validate_config(cfg)


@pytest.fixture
def mixed_plet(urban):
    """Prepare category urban and concentration-only cropland parcels.

    Parameters
    ----------
    urban : tuple
        Scoped inputs with category rows for one HUC.

    Returns
    -------
    tuple
        Validated configuration and paths for synthetic annual loading.
    """
    cfg, paths, _, rows = urban
    cfg["pollutants"] = ["TN", "TSS"]
    cfg["load_generation"]["urban_method"] = "categories"
    validate_config(normalize_config(cfg))
    pd.DataFrame([
        {"cps": 340, "pollutant": pol, "pathway": "surface", "value": 0.5}
        for pol in cfg["pollutants"]
    ]).to_csv(cfg["bmp_efficiency"], index=False)
    domain = {k: v for k, v in plet_domain_tables().items() if not k.startswith("input_rusle_")}
    # A detailed urban parcel needs no aggregate curve number.
    domain["input_infiltration_fraction"].append({"land_cover": "urban", "hsg": "B", "value": 0.3})
    domain["input_sediment_n_pct"] = [{"value": 0.1}]
    domain["input_sediment_p_pct"] = [{"value": 0.03}]
    domain["input_sediment_delivery_ratio"] = [{"value": 0.5}]
    domain["input_enrichment_ratio"] = [{"value": 2.0}]
    domain["input_surface_concentration"].append({"pollutant": "TSS", "value": 35})
    write_tables(paths["domain"], **domain)
    write_tables(
        paths["huc_parameters"],
        plet_urban_categories=rows,
        input_rusle_r=[{"huc_id": "05090202", "value": 100}],
    )
    return cfg, paths


def test_urban_and_concentration_only_cropland_reach_annual_inputs(mixed_plet):
    """Keep urban concentrations separate from nonurban soil and TSS inputs.

    Parameters
    ----------
    mixed_plet : tuple
        PLET configuration and package paths.
    """
    cfg, paths = mixed_plet
    write_tables(paths["parcels"], input_surface_concentration=[
        {"pid": 1, "pollutant": "TN", "value": 5.0},
    ])
    loaded = load_and_validate_all(cfg, Logger())
    prepared = PreparedAnnualInputs.from_loaded(cfg, loaded, logging.getLogger(__name__))
    assert {pid: len(rows) for pid, rows in prepared.plet_urban_categories.items()} == {"1": 9, "2": 9}
    assert all(row["huc_id"] == "05090202" for row in prepared.plet_urban_categories["1"])
    assert set(prepared.groundwater_concentrations.pid) == {1, 2, 3, 4, 5}
    assert set(prepared.pollutant_concentrations.pid) == {1, 3, 4, 5}
    assert set(prepared.pollutant_concentrations.pollutant) == {"TN", "TSS"}
    assert set(prepared.rusle_inputs.parameter) == {
        "sediment_n_pct", "sediment_p_pct", "sdr", "enrichment_ratio", "r",
    }
    _, _, diagnostics = evaluate_loaded(cfg, loaded)
    sampled = pd.DataFrame(diagnostics["tables"]["load_parameters"]).set_index("pid")
    assert sampled.loc["1", "initial_concentration_tn_mg_l"] == pytest.approx(5)
    assert sampled.loc["2", "initial_concentration_tn_mg_l"] == pytest.approx(2)
    assert sampled.loc["1", "initial_concentration_tss_mg_l"] == pytest.approx(45)
    assert sampled.loc["3", "initial_concentration_tss_mg_l"] == pytest.approx(35)
    assert sampled.loc["1", "initial_infiltration_fraction"] == pytest.approx(0.15)
    assert sampled.loc["3", "initial_infiltration_fraction"] == pytest.approx(0.30)
    assert sampled.initial_sediment_load_rate_kg_ha_yr.eq(0).all()
    assert sampled.initial_surface_tss_load_rate_kg_ha_yr.gt(0).all()


@pytest.mark.parametrize(("table", "rows", "message"), [
    ("input_rusle_k", [{"value": 0.2}], "RUSLE inputs for pid=3 are incomplete"),
    ("input_surface_concentration", [{"pollutant": "TN", "value": 2}], "TSS for pid=3 requires"),
    ("input_surface_concentration", [{"pollutant": "TSS", "value": 35}], "Surface concentration for pid=3"),
    ("input_subsurface_concentration", [{"pollutant": "TP", "value": 1}], "Subsurface concentration for pid=1"),
])
def test_categories_cannot_mask_other_missing_inputs(mixed_plet, table, rows, message):
    """Check nonurban RUSLE completeness and pathway concentration coverage.

    Parameters
    ----------
    mixed_plet : tuple
        PLET configuration and package paths.
    table : str
        Domain table to replace.
    rows : list
        Replacement rows leaving a required input missing.
    message : str
        Expected runtime validation diagnostic.
    """
    cfg, paths = mixed_plet
    write_tables(paths["domain"], **{table: rows})
    with pytest.raises(ValueError, match=message):
        load_and_validate_all(cfg, Logger())


def test_all_urban_run_needs_no_aggregate_cn_or_surface_table(urban):
    """Run both HUCs from category inputs and require CN again for cropland.

    Parameters
    ----------
    urban : tuple
        Scoped inputs with category rows for the first HUC.
    """
    cfg, paths, _, rows = urban
    other = rows.assign(id=range(10, 19), huc_id="05090203", cn_b=100, tn_mg_l=3.0)
    write_tables(paths["huc_parameters"], plet_urban_categories=pd.concat([rows, other]))
    domain = plet_domain_tables()
    del domain["input_curve_number"], domain["input_surface_concentration"]
    domain["input_land_cover"] = [{"value": "urban"}]
    domain["input_infiltration_fraction"].append({"land_cover": "urban", "hsg": "B", "value": 0.3})
    write_tables(paths["domain"], **domain)
    loaded = load_and_validate_all(cfg, Logger())
    assert loaded["pollutant_concentrations"].empty
    _, _, diagnostics = evaluate_loaded(cfg, loaded)
    sampled = pd.DataFrame(diagnostics["tables"]["load_parameters"]).set_index("pid")
    assert sampled.initial_land_cover.eq("urban").all()
    assert "initial_cn" not in sampled
    # Each HUC has uniform category properties. Forty 0.6-inch events
    # produce runoff by CN 61 in the first HUC and CN 100 in the second.
    rates = sampled.initial_surface_tn_load_rate_kg_ha_yr
    assert rates.loc["1"] == pytest.approx(0.254 * 2 * 40 * 0.6**2 / (0.6 + 1000 / 61 - 10))
    assert rates.loc["3"] == pytest.approx(0.254 * 3 * 40 * 0.6)
    write_tables(paths["parcels"], input_land_cover=[{"pid": 4, "value": "cropland"}])
    with pytest.raises(ValueError, match="missing=.*cropland.*cn"):
        load_and_validate_all(cfg, Logger())
