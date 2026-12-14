"""Regression tests for PID wildcard defaults."""

from __future__ import annotations

import pandas as pd
import pytest

from basin_bmp_sim.common.columns import (
    COL_NDR_F_TO_S,
    COL_NDR_S_TO_O,
    COL_OID,
    COL_PID,
    COL_PID_DOWN,
    COL_SDR_F_TO_S,
    COL_SDR_S_TO_O,
)
from basin_bmp_sim.config.annual.spatial import _build_parcel_down_map
from basin_bmp_sim.config.annual.delivery import _complete_delivery_ratio_defaults


class RecordingLogger:
    """Test double implementing Recording Logger."""
    def warning(self, message: str) -> None:
        """Accept a warning-level message in the test logger.

        Parameters
        ----------
        message : str
            Diagnostic message or expected error text for the test case.
        """
        pass

    def verbose(self, message: str) -> None:
        """Accept a verbose-level message in the test logger.

        Parameters
        ----------
        message : str
            Diagnostic message or expected error text for the test case.
        """
        pass

    def info(self, message: str) -> None:
        """Accept a info-level message in the test logger.

        Parameters
        ----------
        message : str
            Diagnostic message or expected error text for the test case.
        """
        pass






def test_parcel_down_has_one_downstream_per_source():
    """Verify parcel down has one downstream per source."""
    edges = pd.DataFrame([
        {COL_PID: 1, COL_PID_DOWN: 3},
        {COL_PID: 2, COL_PID_DOWN: 3},
        {COL_PID: 3, COL_PID_DOWN: 4},
    ])
    assert _build_parcel_down_map(edges, [1, 2, 3, 4]) == {
        "1": "3", "2": "3", "3": "4", "4": None,
    }


def test_parcel_down_rejects_legacy_compound_relationships():
    """Verify parcel down rejects legacy compound relationships."""
    edges = pd.DataFrame([{COL_PID: 3, COL_PID_DOWN: "1,2"}])
    with pytest.raises(ValueError, match="comma-separated"):
        _build_parcel_down_map(edges, [1, 2, 3])


def test_missing_delivery_ratio_columns_receive_neutral_defaults() -> None:
    """Verify missing delivery ratio columns receive neutral defaults."""
    out = _complete_delivery_ratio_defaults(
        None,
        {"1": ["1"], "2": ["1", "2"]},
    )
    got = {
        (str(row[COL_PID]), str(row[COL_OID])): (
            float(row[COL_SDR_F_TO_S]),
            float(row[COL_SDR_S_TO_O]),
            float(row[COL_NDR_F_TO_S]),
            float(row[COL_NDR_S_TO_O]),
        )
        for _, row in out.iterrows()
    }
    assert got == {
        ("1", "1"): (1.0, 1.0, 1.0, 1.0),
        ("2", "1"): (1.0, 1.0, 1.0, 1.0),
        ("2", "2"): (1.0, 1.0, 1.0, 1.0),
    }
