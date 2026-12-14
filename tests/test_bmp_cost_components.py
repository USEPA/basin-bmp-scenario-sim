"""Regression tests for BMP cost components."""

from pathlib import Path

import pandas as pd
import pytest

from basin_bmp_sim.common.columns import COL_COST_COMPONENT
from basin_bmp_sim.bmp_generation.cost_tables import load_cost_table


class DummyLogger:
    """Test double implementing Dummy Logger."""
    def verbose(self, *args, **kwargs):
        """Accept a verbose-level message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        pass

    def warning(self, *args, **kwargs):
        """Accept a warning-level message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        pass


def test_load_bmp_cost_allows_multiple_named_components_per_cps(tmp_path: Path):
    """Verify load BMP cost allows multiple named components per cps.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "bmp_cost.csv"
    pd.DataFrame(
        [
            {"cps": 340, "cost_component": "seed", "unit": "USD/ha", "value": 50.0},
            {"cps": 340, "cost_component": "planting", "unit": "USD/ha", "value": 40.0},
        ]
    ).to_csv(path, index=False)

    loaded = load_cost_table(path, [340], DummyLogger())

    assert loaded is not None
    assert loaded[COL_COST_COMPONENT].tolist() == ["seed", "planting"]


@pytest.mark.parametrize("component", [None, "", "   "])
def test_load_bmp_cost_requires_explicit_component_names(tmp_path: Path, component):
    """Missing and blank names cannot be silently assigned a component identity.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory containing an invalid component CSV.
    component : str or None
        Blank component value, or None to omit the required column entirely.
    """
    path = tmp_path / "bmp_cost.csv"
    row = {"cps": 340, "unit": "USD/ha", "value": 100.0}
    if component is not None:
        row["cost_component"] = component
    pd.DataFrame([row]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="cost_component"):
        load_cost_table(path, [340], DummyLogger())


def test_load_bmp_cost_rejects_duplicate_component_key(tmp_path: Path):
    """Verify load BMP cost rejects duplicate component key.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "bmp_cost.csv"
    pd.DataFrame(
        [
            {"cps": 340, "cost_component": "seed", "unit": "USD/ha", "value": 50.0},
            {"cps": 340, "cost_component": "seed", "unit": "USD/ha", "value": 60.0},
        ]
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="conflicting duplicate rows"):
        load_cost_table(path, [340], DummyLogger())


def test_load_bmp_cost_rejects_same_component_with_different_units(tmp_path: Path):
    """Verify load BMP cost rejects same component with different units.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "bmp_cost.csv"
    pd.DataFrame(
        [
            {"cps": 340, "cost_component": "seed", "unit": "USD/ha", "value": 50.0},
            {"cps": 340, "cost_component": "seed", "unit": "USD/project", "value": 60.0},
        ]
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="conflicting duplicate rows"):
        load_cost_table(path, [340], DummyLogger())


@pytest.mark.parametrize("second_price", [10, 20])
def test_cost_components_match_normalized_cps_across_csv_files(tmp_path, second_price):
    """Verify cost components match normalized cps across CSV files.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    second_price : int
        Second price selected by the parameterized test.
    """
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    header = "cps,cost_component,unit,value\n"
    first.write_text(header + "340,seed,USD/ha,10\n340,labor,USD/ha,15\n", encoding="utf-8")
    # A nonbreaking space can survive CSV type inference when a code is pasted.
    second.write_text(header + f"340\u00a0,seed,USD/ha,{second_price}\n", encoding="utf-8")
    paths = [first, second]

    if second_price != 10:
        with pytest.raises(ValueError, match="conflicting duplicate rows"):
            load_cost_table(paths, [340], DummyLogger())
    else:
        result = load_cost_table(paths, [340], DummyLogger())
        assert result[["cps", "cost_component", "value"]].values.tolist() == [
            [340, "seed", 10], [340, "labor", 15],
        ]
