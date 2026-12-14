"""Integration regressions at PLET/RUSLE-to-scenario boundaries."""

from __future__ import annotations
from basin_bmp_sim.config.annual import delivery, spatial

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from basin_bmp_sim.domain.placement import OUTPUT_IMPACTED_PIDS
from basin_bmp_sim.config.annual.spatial import _build_parcel_down_map
from basin_bmp_sim.config.annual.plet_rusle_validation import validate_plet_runtime_inputs
from basin_bmp_sim.science.accounting.bmp_mass import _bmp_impacted_parcel_indices


def test_normalized_downstream_edges_are_all_resolved() -> None:
    """Three upstream sources may converge on one receiving parcel."""
    edges = pd.DataFrame([
        {'pid': '1', 'pid_down': '10'},
        {'pid': '2', 'pid_down': '10'},
        {'pid': '3', 'pid_down': '10'},
    ])
    mapping = _build_parcel_down_map(edges, ['1', '2', '3', '10'])
    assert mapping == {'1':'10', '2':'10', '3':'10', '10': None}


def test_wetland_impacted_parcels_use_full_hydrologic_universe() -> None:
    """Ensure upstream wetland parcels are retained for downstream accounting."""
    ctx = SimpleNamespace(
        inputs=SimpleNamespace(
            parcel_ids=['A', 'B', 'C'],
            pid_to_index={'A': 0, 'B': 1, 'C': 2},
        ),
    )
    bmp_rec = {OUTPUT_IMPACTED_PIDS: "C,A,B"}

    impacted = _bmp_impacted_parcel_indices(ctx, 2, bmp_rec)

    assert impacted == [2, 0, 1]


def test_wetland_baseline_mass_inputs_can_preserve_originating_parcels() -> None:
    """Document the parcel-resolved information needed for wetland routing tests."""
    ctx = SimpleNamespace(
        inputs=SimpleNamespace(
            parcel_ids=['A', 'B', 'C'],
            pid_to_index={'A': 0, 'B': 1, 'C': 2},
            parcel_area_ha=np.asarray([1.0, 2.0, 3.0]),
        ),
    )
    bmp_rec = {OUTPUT_IMPACTED_PIDS: "C,A,B"}
    pre = np.asarray([[10.0], [20.0], [30.0]])
    post = np.asarray([[8.0], [15.0], [27.0]])

    origin_removed_mass_rates = {}
    for idx in _bmp_impacted_parcel_indices(ctx, 2, bmp_rec):
        origin_removed_mass_rates[ctx.inputs.parcel_ids[idx]] = (
            (pre[idx, 0] - post[idx, 0]) * ctx.inputs.parcel_area_ha[idx]
        )

    assert origin_removed_mass_rates == {"C": 9.0, "A": 2.0, "B": 10.0}


def _patch_loader_preamble(monkeypatch) -> None:
    """Bypass unrelated file I/O so load-generation config errors are isolated.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    import basin_bmp_sim.config.annual.inputs as input_config

    monkeypatch.setattr(input_config, "normalize_config", lambda cfg: cfg)
    monkeypatch.setattr(input_config, "validate_config", lambda cfg: None)
    monkeypatch.setattr(spatial, "_load_domain", lambda cfg, logger: object())
    monkeypatch.setattr(
        spatial,
        "_load_parcels",
        lambda cfg, domain, logger: pd.DataFrame({"pid": [1]}),
    )
    monkeypatch.setattr(
        spatial,
        "_load_parcel_graph",
        lambda cfg, logger: pd.DataFrame(columns=["pid", "pid_down"]),
    )
    monkeypatch.setattr(
        spatial,
        "_load_parcel_outlets",
        lambda cfg, logger: pd.DataFrame({"pid": [1], "oid": ["O1"]}),
    )
    monkeypatch.setattr(input_config, "_load_pollutants", lambda cfg: ["TN"])
    monkeypatch.setattr(input_config, "_load_cps", lambda cfg: [340])
    monkeypatch.setattr(
        spatial,
        "_load_outlet_loc",
        lambda cfg, domain, logger: pd.DataFrame({"oid": ["O1"]}),
    )
    monkeypatch.setattr(
        delivery,
        "load_outlet_statistics",
        lambda *args, **kwargs: (None, None),
    )


def test_removed_pathway_mode_key_is_rejected() -> None:
    """Reject undeclared scientific configuration before reading model assets."""
    from basin_bmp_sim.config.annual.settings import normalize_config, validate_config

    cfg = normalize_config({"load_generation": {"mode": "plet_rusle", "pathway_mode": "derive_from_plet"}})
    with pytest.raises(ValueError, match="Unknown load_generation"):
        validate_config(cfg)


def test_unknown_load_generation_mode_is_rejected(monkeypatch) -> None:
    """Ensure misspelled/unsupported load-generation modes fail explicitly.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    import logging

    import pytest

    from basin_bmp_sim.config.annual.inputs import load_and_validate_all

    _patch_loader_preamble(monkeypatch)
    cfg = {"load_generation": {"mode": "plet_rusel"}}

    with pytest.raises(ValueError, match="Unsupported load_generation mode"):
        load_and_validate_all(cfg, logging.getLogger("test_bad_load_mode"))


@pytest.mark.parametrize(
    "label", ["watershed_area_mi2", "watershed_area_sqmi", "Watershed Area SQ MI"]
)
def test_removed_watershed_area_rusle_input_is_rejected(label) -> None:
    """Ensure a stale watershed-area row cannot be silently ignored at 100% delivery.

    Parameters
    ----------
    label : str
        Label selected by the parameterized test.
    """
    rusle_inputs = pd.DataFrame(
        [
            {"pid": None, "parameter": "r", "value": 100.0},
            {"pid": None, "parameter": label, "value": 5.0},
        ]
    )

    with pytest.raises(ValueError, match="no longer supported"):
        validate_plet_runtime_inputs(
            pd.DataFrame(columns=["pid", "parameter", "value"]),
            rusle_inputs,
            None,
            None,
            ["P1"],
            ["TN"],
        )


def test_runtime_validation_accepts_avg_rain_without_annual_rainfall_pair() -> None:
    """AVG_RAIN is a complete precipitation forcing alternative with corrected rain days."""
    plet_inputs = pd.DataFrame(
        [
            {"pid": None, "parameter": "avg_rain_in", "value": 0.60},
            {"pid": None, "parameter": "rain_days", "value": 150.0},
            {"pid": None, "parameter": "runoff_day_fraction", "value": 0.40},
            {"pid": None, "parameter": "land_cover", "value": "cropland"},
            {"pid": None, "parameter": "hsg", "value": "B"},
        ]
    )
    surface = pd.DataFrame(
        [{"pid": None, "pollutant": "TN", "value": 2.0}]
    )
    subsurface = pd.DataFrame(
        [{"pid": None, "pollutant": "TN", "value": 1.0}]
    )

    validate_plet_runtime_inputs(
        plet_inputs,
        None,
        surface,
        subsurface,
        [1],
        ["TN"],
    )
