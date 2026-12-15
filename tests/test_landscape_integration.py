"""Exercise persistent source fields and conditional treatment in real annual runs."""
import json

import pandas as pd
import pytest
import yaml

from annual_case_fixtures import _case
from annual_input_fixtures import evaluate_loaded, evaluate_payload, fixed_inventory
from test_input_scopes import Logger, inputs, write_tables

from basin_bmp_sim.config.annual.inputs import load_and_validate_all
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.outputs.streaming import iter_retained_evaluations


@pytest.mark.parametrize("scope,count", [("domain", 1), ("huc_parameters", 2), ("parcels", 5)])
def test_map_persistence_respects_input_scope(inputs, scope, count):
    """The seed pins a map while input scope controls which fields share a draw.

    Parameters
    ----------
    inputs : tuple
        Five parcels spanning two hydrologic units in one modeled domain.
    scope : str
        GeoPackage supplying the common load distribution.
    count : int
        Number of independent TN rates expected in this landscape.
    """
    cfg, paths, _, hucs = inputs
    spec = {"pollutant": "TN", "min": 10., "max": 40.}
    if scope == "huc_parameters":
        rows = [dict(spec, huc_id=huc) for huc in hucs.huc_id]
    else:
        cfg.pop("huc_parameters")
        rows = [dict(spec, pid=None) if scope == "parcels" else spec]
    write_tables(paths[scope], input_pollutant_load_rate=rows)
    cfg["landscape_seed"] = 0
    data = load_and_validate_all(cfg, Logger())
    maps = []
    for seed in (10, 11):
        _, _, result = evaluate_loaded(cfg, data, seed=seed)
        rates = {row["pid"]: row["load_rate_kg_ha_yr"] for row in result["tables"]["background_pathways"]}
        assert len(rates) == 5 and len(set(rates.values())) == count
        if scope == "huc_parameters":
            assert rates["1"] == rates["2"]
            assert rates["3"] == rates["4"] == rates["5"]
        maps.append(rates)
    assert maps[0] == maps[1]


def test_crossed_maps_and_responses_replay_through_detailed_stream(inputs, tmp_path):
    """Reconcile each retained outcome against its field map and responsive TN.

    Parameters
    ----------
    inputs : tuple
        Five equal-area crop units draining to one outlet.
    tmp_path : pathlib.Path
        Isolated run directory with small GeoPackage inputs.
    """
    cfg, paths, _, _ = inputs
    cfg.pop("huc_parameters")
    # A parcel default defines five separate draws from the same distribution.
    write_tables(paths["parcels"], input_pollutant_load_rate=[
        {"pid": None, "pollutant": "TN", "min": 10., "max": 40.}])
    shares = {"surface": .3, "shallow subsurface": .4, "deep subsurface": .3}
    pd.DataFrame([
        {"cps": 340, "pollutant": "TN", "pathway": "surface", "min": .2, "max": .8},
        *[{"cps": 340, "pollutant": "TN", "pathway": p, "value": 0.}
          for p in shares if p != "surface"],
    ]).to_csv(cfg["bmp_efficiency"], index=False)
    cfg.update(
        pollutant_load_rate_pathway_fractions=shares,
        pathway_uncertainty={"TN": {"surface_concentration": 20, "shallow_given_subsurface_concentration": 12}},
        bmp_exposure=[{"cps": 340, "pollutant": "TN", "pathway": "surface",
                       "efficiency_basis": "conditional_on_susceptible_mass",
                       "fraction": {"zero_probability": 0., "mean_when_positive": .6, "concentration": 12}}],
    )
    (tmp_path / "formulation.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    strategy = tmp_path / "strategy.yaml"
    strategy.write_text(yaml.safe_dump({
        "schema_version": 1, "base_seed": 33, "n_realizations": 2, "max_placements": 1,
        "practices": [{"cps": 340, "weight": 1}],
        "parcel_source": {"path": str(paths["parcels"]), "domain_path": str(paths["domain"]),
                          "downstream_table": "parcel_down", "default_eligible_cps": [340]},
    }), encoding="utf-8")
    evaluation = tmp_path / "evaluation.yaml"
    evaluation.write_text(yaml.safe_dump({
        "schema_version": 1, "evaluation_base_seed": 123, "diagnostics": True,
        "factory": "basin_bmp_sim.science.annual.evaluator:create_evaluator",
        "input_files": {"model_config": "formulation.yaml"},
        "metrics": [{"name": "TN_export", "unit": "kg/yr", "spatial_support": "outlet",
                     "location_ids": ["A"], "temporal_support": "annual", "paired_baseline": True}],
        "experiment": {"parameter_sets": 4, "replicates": 2, "parameter_draws": {
            "landscape_seed": {"classification": "epistemic", "distribution": "crossed", "values": [0, 42]},
            "response_seed": {"classification": "epistemic", "distribution": "seed"},
        }},
    }), encoding="utf-8")
    output = tmp_path / "out"
    manifest = stream_ensemble(strategy, evaluation, output, retention="detailed")
    draws = json.loads(manifest.read_text(encoding="utf-8"))["sampled_parameters"]
    records = list(iter_retained_evaluations(output))
    assert len(records) == 16
    maps, exposures, responses, inventories = {}, {}, {}, {}
    for record in records:
        draw = draws[str(record["parameter_set_id"])]
        landscape, response = draw["landscape_seed"], draw["response_seed"]
        rid = record["realization_id"]
        assert inventories.setdefault(rid, record["inventory_sha256"]) == record["inventory_sha256"]
        tables = record["diagnostics"]["tables"]
        rates = {(r["pid"], r["pathway"]): r["load_rate_kg_ha_yr"] for r in tables["background_pathways"]}
        assert len(rates) == 15
        assert maps.setdefault(landscape, rates) == rates
        totals = [sum(rates[p["pid"], path] for path in shares) for p in tables["parcels"]]
        assert len(set(totals)) == 5 and all(10. < x < 40. for x in totals)
        fractions = [rates[p["pid"], "surface"] / total for p, total in zip(tables["parcels"], totals)]
        assert len(set(fractions)) == 5
        entry, = tables["bmp_exposure"]
        assert entry["placement_id"] == 1 and entry["basis"] == "susceptible"
        pid = entry["source_pid"]
        assert 0. < entry["fraction"] < 1.
        assert exposures.setdefault((landscape, pid), entry["fraction"]) == entry["fraction"]
        # Each 90 m square covers 0.81 ha. No other pathway receives credit.
        treated = .81 * rates[pid, "surface"] * entry["fraction"]
        assert entry["exposed_kg_yr"] == pytest.approx(treated)
        pair = record["values"]["TN_export"]["A"]
        assert pair["baseline"] == pytest.approx(.81 * sum(totals))
        assert pair["change"] == pytest.approx(-entry["removed_kg_yr"])
        efficiency = -pair["change"] / treated
        assert .2 < efficiency < .8
        assert responses.setdefault(response, efficiency) == pytest.approx(efficiency)
    assert set(maps) == {0, 42} and maps[0] != maps[42]
    assert len(inventories) == 2
    assert len(set(responses.values())) == 2
    assert len(exposures) == 4  # Two different host parcels on each landscape


def test_wetland_contact_is_source_specific_and_preserves_upstream_gauge():
    """Separate partial wetland contact, source area and downstream delivery."""
    payload, cfg, _ = _case("statistical_multi")
    payload.update(
        parcel_ids=["P1", "P2"], pid_to_index={"P1": 0, "P2": 1},
        parcel_area_ha=[1., 2.], parcel_perim_m=[100., 120.],
        parcel_up_idxs=[[1], []], parcel_out_oids=[["O1"], ["O1", "up"]], outlet_oids=["O1", "up"],
        pollutant_load_rate_stats=payload["pollutant_load_rate_stats"] * 2,
    )
    delivery = payload["delivery_coeffs"]
    delivery["P2", "up"] = delivery["P1", "O1"].copy()
    delivery["P2", "O1"] = dict(delivery["P1", "O1"], ndr_f_to_s=.5)
    inventory = fixed_inventory(payload, codes=[656])
    inventory["placements"][0]["design"].update(
        cost_quantity_ha=.5, metadata={"wetland_area_ha": .5, "catchment_to_wetland_ratio": 3.,
                                      "impacted_pids": "P1,P2"},
        treated=[{"pid": "P1", "fraction": 1.}, {"pid": "P2", "fraction": .5}],
    )
    cfg["bmp_exposure"] = [
        {"cps": 656, "pollutant": "TN", "pathway": "surface", "efficiency_basis": "conditional_on_contact",
         "source_pid": pid, "host_pid": "P1", "fraction": contact}
        for pid, contact in (("P1", 0.), ("P2", .25))]
    values, impacts, diagnostics = evaluate_payload(payload, cfg, inventory=inventory)
    rows = {r["source_pid"]: r for r in diagnostics["tables"]["bmp_exposure"]}
    assert rows["P1"]["bypassed_kg_yr"] == pytest.approx(7.5)
    assert rows["P1"]["removed_kg_yr"] == 0.
    # The upstream 2 ha supply 15 kg surface TN. Half is in the design,
    # a quarter reaches it, half is removed and half of that would reach O1.
    assert rows["P2"]["outside_design_kg_yr"] == pytest.approx(7.5)
    assert rows["P2"]["bypassed_kg_yr"] == pytest.approx(5.625)
    assert rows["P2"]["removed_kg_yr"] == pytest.approx(.9375)
    assert values["TN_export"]["up"] == pytest.approx({"baseline": 25., "scenario": 25.})
    assert values["TN_export"]["O1"] == pytest.approx({"baseline": 25., "scenario": 25. - .46875})
    assert impacts[0]["changes"]["TN_export"] == pytest.approx({"up": 0., "O1": -.46875})


def test_plet_exposure_preserves_native_subsurface_and_replays_source_draws():
    """Pin two native concentration draws and adjust only contact on the surface."""
    payload, cfg, _ = _case("mixed_plet")
    for key in ("pollutant_concentrations", "groundwater_concentrations"):
        payload[key] = payload[key].drop(columns="value").assign(min=1., max=3.)
    cfg.update(landscape_seed=0, bmp_fail_rate=0., bmp_exposure=[
        {"cps": 412, "pollutant": "TN", "pathway": "surface",
         "efficiency_basis": "conditional_on_contact", "fraction": .25}])
    inventory = fixed_inventory(payload, codes=[412])
    first = evaluate_payload(payload, cfg, seed=1, inventory=inventory)
    assert evaluate_payload(payload, cfg, seed=2, inventory=inventory) == first
    values, impacts, diagnostics = first
    row, = diagnostics["tables"]["load_parameters"]
    surface = row["initial_surface_tn_load_rate_kg_ha_yr"]
    subsurface = row["initial_subsurface_tn_load_rate_kg_ha_yr"]
    assert row["final_subsurface_tn_load_rate_kg_ha_yr"] == subsurface > 0.
    # A one-hectare parcel, quarter-area design, quarter contact and 50% removal.
    reduction = surface * .25 * .25 * .5
    assert row["final_surface_tn_load_rate_kg_ha_yr"] == pytest.approx(surface - reduction)
    assert impacts[0]["changes"]["TN_export"]["O1"] == pytest.approx(-reduction)
    changed = evaluate_payload(payload, dict(cfg, landscape_seed=1), seed=1, inventory=inventory)
    assert changed[0]["TN_export"]["O1"]["baseline"] != values["TN_export"]["O1"]["baseline"]
