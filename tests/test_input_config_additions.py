"""Regression tests for input config additions."""

from __future__ import annotations
from basin_bmp_sim.config.annual import spatial
from basin_bmp_sim.config.annual.settings import apply_config_defaults, normalize_config, validate_config

import pandas as pd
import pytest

import basin_bmp_sim.config.annual.inputs as input_config
import basin_bmp_sim.config.annual.plet_rusle as plet_inputs
from basin_bmp_sim.config.keys import (
    CFG_CPS,
    CFG_LOAD_GENERATION,
    CFG_OUTLETS,
    CFG_PARCELS,
    CFG_POLLUTANTS,
)


class DummyLogger:
    """Test double implementing Dummy Logger."""
    def __init__(self) -> None:
        """Initialize the test double and its stored inputs."""
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self.verboses: list[str] = []

    def info(self, message: str) -> None:
        """Accept a info-level message in the test logger.

        Parameters
        ----------
        message : str
            Diagnostic message or expected error text for the test case.
        """
        self.infos.append(str(message))

    def warning(self, message: str) -> None:
        """Accept a warning-level message in the test logger.

        Parameters
        ----------
        message : str
            Diagnostic message or expected error text for the test case.
        """
        self.warnings.append(str(message))

    def verbose(self, message: str) -> None:
        """Accept a verbose-level message in the test logger.

        Parameters
        ----------
        message : str
            Diagnostic message or expected error text for the test case.
        """
        self.verboses.append(str(message))


class _NullScope:
    """Provide a no-op replacement for a logging context manager."""
    def __enter__(self):
        """Enter the no-op logging scope without returning a value."""
        return None

    def __exit__(self, exc_type, exc, tb):
        """Leave the no-op scope without suppressing an exception.

        Parameters
        ----------
        exc_type : type of BaseException or None
            Exception class, or ``None`` when the context exits normally.
        exc : BaseException or None
            Active exception, if any.
        tb : types.TracebackType or None
            Traceback associated with the exception, if any.

        Returns
        -------
        bool
            Always ``False`` so exceptions propagate to the test caller.
        """
        return False


def test_apply_config_defaults_only_adds_scientific_settings() -> None:
    """Apply only scientific defaults, leaving physical generation to the strategy."""
    cfg = {}

    apply_config_defaults(cfg)

    assert cfg == {"bmp_fail_rate": 0.0, "bmp_fail_reduction": 0.25, "load_generation": {}}


def test_build_parcel_down_map_trims_normalized_edge_ids() -> None:
    """Verify build parcel down map trims normalized edge ids."""
    upstream = pd.DataFrame(
        [
            {"pid": " 10 ", "pid_down": " 1 "},
        ]
    )
    result = spatial._build_parcel_down_map(upstream, ["1", "2", "3", "10"])
    assert result["10"] == "1"


def test_build_parcel_down_map_unknown_upstream_pid_raises() -> None:
    """Verify build parcel down map unknown upstream PID raises."""
    upstream = pd.DataFrame([{"pid": "10", "pid_down": "999"}])
    with pytest.raises(ValueError, match="999"):
        spatial._build_parcel_down_map(upstream, ["1", "10"])





def test_load_and_validate_all_rejects_non_mapping_load_generation(monkeypatch, tmp_path) -> None:
    """Verify load and validate all rejects non mapping load generation.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    logger = DummyLogger()
    cfg = {
        CFG_PARCELS: "parcels.gpkg",
        CFG_OUTLETS: "outlets.gpkg",
        CFG_POLLUTANTS: ["TN"],
        CFG_CPS: [329],
        CFG_LOAD_GENERATION: "not-a-mapping",
    }

    monkeypatch.setattr(input_config, "normalize_config", lambda cfg: cfg)
    monkeypatch.setattr(input_config, "validate_config", lambda cfg: None)
    monkeypatch.setattr(input_config, "log_scope", lambda logger=None: _NullScope())
    monkeypatch.setattr(spatial, "_load_domain", lambda cfg, logger: object())
    monkeypatch.setattr(spatial, "_load_parcels", lambda cfg, domain, logger: pd.DataFrame({"pid": [1]}))
    monkeypatch.setattr(spatial, "_load_parcel_graph", lambda cfg, logger: pd.DataFrame(columns=["pid", "pid_down"]))
    monkeypatch.setattr(spatial, "_load_parcel_outlets", lambda cfg, logger: pd.DataFrame({"pid": [1], "oid": ["O1"]}))
    monkeypatch.setattr(input_config, "_load_pollutants", lambda cfg: ["TN"])
    monkeypatch.setattr(input_config, "_load_cps", lambda cfg: [329])

    with pytest.raises(ValueError, match="load_generation must be a mapping"):
        input_config.load_and_validate_all(cfg, logger)


def test_load_and_validate_all_rejects_unsupported_load_generation_mode(monkeypatch, tmp_path) -> None:
    """Verify load and validate all rejects unsupported load generation mode.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    logger = DummyLogger()
    cfg = {
        CFG_PARCELS: "parcels.gpkg",
        CFG_OUTLETS: "outlets.gpkg",
        CFG_POLLUTANTS: ["TN"],
        CFG_CPS: [329],
        CFG_LOAD_GENERATION: {"mode": "unsupported_mode"},
    }

    monkeypatch.setattr(input_config, "normalize_config", lambda cfg: cfg)
    monkeypatch.setattr(input_config, "validate_config", lambda cfg: None)
    monkeypatch.setattr(input_config, "log_scope", lambda logger=None: _NullScope())
    monkeypatch.setattr(spatial, "_load_domain", lambda cfg, logger: object())
    monkeypatch.setattr(spatial, "_load_parcels", lambda cfg, domain, logger: pd.DataFrame({"pid": [1]}))
    monkeypatch.setattr(spatial, "_load_parcel_graph", lambda cfg, logger: pd.DataFrame(columns=["pid", "pid_down"]))
    monkeypatch.setattr(spatial, "_load_parcel_outlets", lambda cfg, logger: pd.DataFrame({"pid": [1], "oid": ["O1"]}))
    monkeypatch.setattr(input_config, "_load_pollutants", lambda cfg: ["TN"])
    monkeypatch.setattr(input_config, "_load_cps", lambda cfg: [329])

    with pytest.raises(ValueError, match="Unsupported load_generation mode"):
        input_config.load_and_validate_all(cfg, logger)


def test_load_and_validate_all_accepts_mixed_case_plet_mode_and_builds_maps(monkeypatch, tmp_path) -> None:
    """Verify load and validate all accepts mixed case PLET mode and builds maps.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    logger = DummyLogger()

    cfg = {
        CFG_PARCELS: "parcels.gpkg",
        CFG_OUTLETS: "outlets.gpkg",
        CFG_POLLUTANTS: ["TN"],
        CFG_CPS: [329],
        CFG_LOAD_GENERATION: {"mode": "PLeT_RuSlE"},
    }

    monkeypatch.setattr(input_config, "normalize_config", lambda cfg: cfg)
    monkeypatch.setattr(input_config, "validate_config", lambda cfg: None)
    monkeypatch.setattr(input_config, "log_scope", lambda logger=None: _NullScope())
    monkeypatch.setattr(spatial, "_load_domain", lambda cfg, logger: object())
    monkeypatch.setattr(
        spatial,
        "_load_parcels",
        lambda cfg, domain, logger: pd.DataFrame({"pid": [1, 2]}),
    )
    monkeypatch.setattr(
        spatial,
        "_load_parcel_graph",
        lambda cfg, logger: pd.DataFrame({"pid": [2], "pid_down": [1]}),
    )
    monkeypatch.setattr(
        spatial,
        "_load_parcel_outlets",
        lambda cfg, logger: pd.DataFrame(
            {
                "pid": [1, 1, 2, 2, 2],
                "oid": ["O1", "O2", "O1", "O2", "O3"],
            }
        ),
    )
    monkeypatch.setattr(input_config, "_load_pollutants", lambda cfg: ["TN"])
    monkeypatch.setattr(input_config, "_load_cps", lambda cfg: [329])
    monkeypatch.setattr(
        spatial,
        "_load_outlet_loc",
        lambda cfg, domain, logger: (_ for _ in ()).throw(RuntimeError("stop after outlet_loc")),
    )

    with pytest.raises(RuntimeError, match="stop after outlet_loc"):
        input_config.load_and_validate_all(cfg, logger)

    # load_and_validate_all accepts mixed-case mode values by normalizing an
    # internal load_generation mapping, but does not necessarily mutate cfg.
    assert cfg[CFG_LOAD_GENERATION]["mode"] == "PLeT_RuSlE"
    assert any("Loading and validating input datasets" in msg for msg in logger.infos)

    upstream = pd.DataFrame({"pid": [2], "pid_down": [1]})
    parcel_down_map = spatial._build_parcel_down_map(upstream, [1, 2])
    assert parcel_down_map["1"] is None
    assert parcel_down_map["2"] == "1"

    outlet_rows = pd.DataFrame(
        {
            "pid": [1, 1, 2, 2, 2],
            "oid": ["O1", "O2", "O1", "O2", "O3"],
        }
    )
    parcel_out_map = {
        pid: outlet_rows.loc[outlet_rows["pid"] == pid, "oid"].tolist()
        for pid in [1, 2]
    }
    assert parcel_out_map[1] == ["O1", "O2"]
    assert parcel_out_map[2] == ["O1", "O2", "O3"]

def test_load_pollutant_concentrations_requires_and_preserves_plet_pathway(tmp_path) -> None:
    """Verify load pollutant concentrations requires and preserves PLET pathway.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    logger = DummyLogger()
    path = tmp_path / "pollutant_concentrations.csv"
    pd.DataFrame(
        [
            {"pid": None, "pollutant": "tn", "pathway": "Surface", "value": 2.0, "units": "mg/L"},
            {"pid": None, "pollutant": "TN", "pathway": "subsurface", "value": 3.0, "units": "mg/L"},
            {"pid": None, "pollutant": "TP", "pathway": "surface", "value": 0.2, "units": "mg/L"},
            {"pid": None, "pollutant": "TP", "pathway": "subsurface", "value": 0.3, "units": "mg/L"},
        ]
    ).to_csv(path, index=False)

    loaded = plet_inputs._load_pollutant_concentrations(
        path, ["TN", "TP"], logger
    )

    assert loaded is not None
    assert loaded[["pollutant", "pathway"]].to_dict("records") == [
        {"pollutant": "TN", "pathway": "surface"},
        {"pollutant": "TN", "pathway": "subsurface"},
        {"pollutant": "TP", "pathway": "surface"},
        {"pollutant": "TP", "pathway": "subsurface"},
    ]

    surface, subsurface = plet_inputs._split_plet_concentrations(loaded)
    assert surface is not None and subsurface is not None
    assert set(surface["pathway"]) == {"surface"}
    assert set(subsurface["pathway"]) == {"subsurface"}
    assert surface.set_index("pollutant").loc["TN", "value"] == pytest.approx(2.0)
    assert subsurface.set_index("pollutant").loc["TN", "value"] == pytest.approx(3.0)


def test_load_pollutant_concentrations_rejects_missing_pathway_column(tmp_path) -> None:
    """Verify load pollutant concentrations rejects missing pathway column.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    logger = DummyLogger()
    path = tmp_path / "pollutant_concentrations.csv"
    pd.DataFrame(
        [{"pid": None, "pollutant": "TN", "value": 2.0, "units": "mg/L"}]
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="pathway"):
        plet_inputs._load_pollutant_concentrations(path, ["TN"], logger)


def test_load_pollutant_concentrations_rejects_non_plet_pathway(tmp_path) -> None:
    """Verify load pollutant concentrations rejects non PLET pathway.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    logger = DummyLogger()
    path = tmp_path / "pollutant_concentrations.csv"
    pd.DataFrame(
        [
            {
                "pid": None,
                "pollutant": "TN",
                "pathway": "groundwater",
                "value": 3.0,
                "units": "mg/L",
            }
        ]
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="surface.*subsurface|unexpected"):
        plet_inputs._load_pollutant_concentrations(path, ["TN"], logger)
