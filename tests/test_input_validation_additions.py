"""Regression tests for input validation additions."""

from __future__ import annotations

import pandas as pd
import pytest

from basin_bmp_sim.common.statistics_validation import validate_numeric_distribution_rows




def test_validate_numeric_distribution_rows_accepts_blank_row() -> None:
    """Verify validate numeric distribution rows accepts blank row."""
    table = pd.DataFrame([{}])

    validate_numeric_distribution_rows(table, "x")


@pytest.mark.parametrize(
    ("table", "pattern"),
    [
        (pd.DataFrame([{"mean": 5.0, "sd": 1.0, "min": 6.0, "max": 10.0}]), "mean must lie between min and max"),
        (pd.DataFrame([{"min": 0.0, "p25": 4.0, "p50": 3.0, "max": 10.0}]), "distribution is not monotonic"),
    ],
)
def test_validate_numeric_distribution_rows_rejects_invalid_bound_relationships(table, pattern) -> None:
    """Verify validate numeric distribution rows rejects invalid bound relationships.

    Parameters
    ----------
    table : pandas.DataFrame
        Table name requested by the reader or writer.
    pattern : str
        Pattern used to match the expected diagnostic.
    """
    with pytest.raises(ValueError, match=pattern):
        validate_numeric_distribution_rows(table, "x")
