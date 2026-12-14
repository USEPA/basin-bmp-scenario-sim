"""Regression tests for validation."""

from __future__ import annotations


import pandas as pd
import pytest

from basin_bmp_sim.domain.annual_input_keys import DATA_PARCELS
from basin_bmp_sim.config.annual.spatial import _build_parcel_down_map
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs


class DummyLogger:
    """Test double implementing Dummy Logger."""
    def log(self, *args, **kwargs):
        """Accept a log message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        return None

    def info(self, *args, **kwargs):
        """Accept a info-level message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        return None

    def warning(self, *args, **kwargs):
        """Accept a warning-level message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        return None
    def verbose(self, *args, **kwargs):
        """Accept a verbose-level message in the test logger.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        return None







def test_downstream_single_destination_and_reverse_in_memory():
    """Verify downstream single destination and reverse in memory."""
    edges = pd.DataFrame({'pid':['4','5','9'], 'pid_down':['9','9','10']})
    mapping = _build_parcel_down_map(edges, ['4','5','9','10'])
    assert mapping == {'4':'9', '5':'9', '9':'10', '10':None}


def test_downstream_rejects_compound_ids():
    """Verify downstream rejects compound ids."""
    rows = pd.DataFrame({'pid':['9'], 'pid_down':['4,5']})
    with pytest.raises(ValueError, match='comma-separated'):
        _build_parcel_down_map(rows, ['4','5','9'])


def test_downstream_rejects_two_targets_even_when_duplicated():
    """Verify downstream rejects two targets even when duplicated."""
    rows = pd.DataFrame({'pid':['9','9'], 'pid_down':['4','5']})
    with pytest.raises(ValueError, match='more than one downstream'):
        _build_parcel_down_map(rows, ['4','5','9'])


def test_downstream_unknown_ids_rejected():
    """Verify downstream unknown ids rejected."""
    rows = pd.DataFrame({'pid':['9'], 'pid_down':['missing']})
    with pytest.raises(ValueError, match='missing'):
        _build_parcel_down_map(rows, ['4','9'])


def test_downstream_integer_ids():
    """Verify downstream integer ids."""
    rows = pd.DataFrame({'pid':[1], 'pid_down':[2]})
    assert _build_parcel_down_map(rows, ['1','2']) == {'1':'2','2':None}




def test_prepare_lookup_tables_rejects_duplicate_parcel_ids() -> None:
    """Verify prepare lookup tables rejects duplicate parcel ids."""
    data = {
        DATA_PARCELS: pd.DataFrame(
            {
                "pid": ["p1", "p1"],
                "area_ha": [1.0, 2.0],
                "perim_m": [10.0, 20.0],
            }
        )
    }
    with pytest.raises(ValueError, match="Duplicate parcel IDs"):
        PreparedAnnualInputs.from_loaded({}, data, DummyLogger())


def test_config_rejects_legacy_per_file_parcel_and_outlet_keys() -> None:
    """Verify config rejects legacy per file parcel and outlet keys."""
    from basin_bmp_sim.config.annual.settings import validate_config

    cfg = {
        "n_scenarios": 1,
        "buffer_depth_ft": 25.0,
        "bmp_fail_rate": 0.0,
        "bmp_fail_reduction": 0.25,
        "parcel_out": "parcel_out.csv",
    }
    with pytest.raises(ValueError, match="Unknown configuration"):
        validate_config(cfg)


def test_config_rejects_legacy_plet_file_keys() -> None:
    """Verify config rejects legacy PLET file keys."""
    from basin_bmp_sim.config.annual.settings import validate_config

    cfg = {
        "n_scenarios": 1,
        "buffer_depth_ft": 25.0,
        "bmp_fail_rate": 0.0,
        "bmp_fail_reduction": 0.25,
        "load_generation": {"mode": "plet_rusle", "plet_inputs": "plet_inputs.csv"},
    }
    with pytest.raises(ValueError, match="Unknown configuration|Unknown load_generation"):
        validate_config(cfg)
