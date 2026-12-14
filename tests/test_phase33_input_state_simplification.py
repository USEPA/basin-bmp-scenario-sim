"""Input ownership and lightweight numeric validation regression checks."""
from __future__ import annotations

import ast
from dataclasses import replace
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from basin_bmp_sim.common.statistics_validation import (
    validate_named_parameter_stats, validate_numeric_distribution_rows,
)
from basin_bmp_sim.science.annual.context import AnnualScientificContext
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
from annual_input_fixtures import science_inputs
from annual_case_fixtures import _case
from test_serial_stacking_live import _minimal_cfg, _minimal_data


@pytest.mark.parametrize("field", ["cfg", "rng", "logger", "_sample_from_stats", "response_state", "current_pathway_load_rates"])
def test_prepared_record_cannot_install_worker_fields(tmp_path, field):
    """Verify prepared record cannot install worker fields.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    field : str
        Input field whose value or validation is being exercised.
    """
    payload, cfg, seed = _case("mixed_plet")
    prepared = science_inputs(payload)
    with pytest.raises(TypeError, match=field):
        replace(prepared, **{field: object()})
    with pytest.raises(TypeError, match="PreparedAnnualInputs"):
        AnnualScientificContext(cfg, {**payload, field: object()}, logging.getLogger(__name__), np.random.default_rng(seed), scientific_seed=seed)


def test_worker_contexts_own_their_state(tmp_path):
    """Verify worker contexts own their state.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    payload, cfg, seed = _case("mixed_plet")
    prepared = science_inputs(payload)
    logger = logging.getLogger(__name__)
    ctx = AnnualScientificContext(cfg, prepared, logger, np.random.default_rng(seed), scientific_seed=seed)
    other = AnnualScientificContext(cfg, prepared, logger, np.random.default_rng(seed + 1), scientific_seed=seed + 1)
    assert ctx.inputs is other.inputs is prepared
    assert not hasattr(ctx, "parcel_ids")
    assert not hasattr(ctx, "afo_inputs")
    assert callable(ctx._sample_from_stats)
    assert ctx.logger is logger
    assert not hasattr(ctx, "response_state")
    assert not hasattr(ctx, "current_pathway_load_rates")
    assert other.rng is not ctx.rng
    assert ctx.scientific_seed == seed
    assert not hasattr(ctx, "_get_bmp_cost")
    assert not hasattr(ctx, "_sample_parcel_index")


def test_prepared_science_has_no_physical_selection_state():
    """Prepared science owns neither sampling nor physical implementation inputs."""
    science = PreparedAnnualInputs.from_loaded(_minimal_cfg(), _minimal_data(), logging.getLogger(__name__))
    for name in ("rng", "_sample_from_stats", "data", "bmp_selection_probs", "bmp_cost"):
        assert not hasattr(science, name)


def test_prepared_science_omits_physical_cost_dimensions():
    """Physical facility costs cannot enter scientific prepared inputs."""
    data = _minimal_data()
    data["afo_inputs"] = {
        "operations": [{"afo_id": "A1", "pid": "P1", "feedlot_area_ha": 0.9}],
        "animals": [{"afo_id": "A1", "count": 12}],
        "feedlot_cost_dimensions": {("A1", 340): {"cost_area_ha": 0.3, "cost_length_m": 27.0}},
    }
    science = PreparedAnnualInputs.from_loaded(_minimal_cfg(), data, logging.getLogger(__name__))
    assert "feedlot_cost_dimensions" not in science.afo_inputs
    assert science.afo_inputs["animals"] == data["afo_inputs"]["animals"]
    data["afo_inputs"]["animals"][0]["count"] = 99
    assert science.afo_inputs["animals"][0]["count"] == 12


@pytest.mark.parametrize("stats,pattern", [
    ({"value": 3.0}, None),
    ({"mean": 2., "sd": 1.}, None),
    ({"min": 1., "p50": 2., "max": 3.}, None),
    ({"mean": 2., "sd": -1.}, "sd must be >= 0"),
    ({"min": 1., "max": 3., "p50": 4.}, "not monotonic"),
    ({"min": 1.}, "both min and max"),
    ({"value": 1., "mean": 1., "sd": 0.}, "mixes fixed value"),
])
def test_named_and_table_validation_agree(stats, pattern):
    """Verify named and table validation agree.

    Parameters
    ----------
    stats : dict
        Fixed or stochastic specification used by the sampling fixture.
    pattern : None or str
        Pattern used to match the expected diagnostic.
    """
    wide = {f"count_{key}": val for key, val in stats.items()}
    if pattern:
        with pytest.raises(ValueError, match=pattern):
            validate_named_parameter_stats(wide, "count", "animal")
        with pytest.raises(ValueError, match=pattern):
            validate_numeric_distribution_rows(pd.DataFrame([stats]), "animal")
    else:
        assert validate_named_parameter_stats(wide, "count", "animal") == stats
        validate_numeric_distribution_rows(pd.DataFrame([stats]), "animal")


def test_native_execution_modules_are_removed():
    """Scientific evaluation has no native runner or reexport compatibility module."""
    package = Path(__file__).resolve().parents[1] / "src" / "basin_bmp_sim"
    assert not list((package / "execution/annual").glob("*.py"))
    assert not (package / "execution/cli.py").exists()


def test_practice_eligibility_uses_prepared_inputs_without_configuration_imports():
    """Verify practice eligibility uses prepared inputs without configuration imports."""
    package = Path(__file__).resolve().parents[1] / "src" / "basin_bmp_sim"
    tree = ast.parse((package / "bmp_generation/eligibility.py").read_text(encoding="utf-8"))
    assert not any(isinstance(node, ast.ImportFrom) and
                   (node.module or "").startswith("basin_bmp_sim.config")
                   for node in ast.walk(tree))
