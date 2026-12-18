"""Regression tests for BMP efficiency coverage."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from basin_bmp_sim.science.bmp_response.sampling import _sample_efficiency_map
from basin_bmp_sim.config.keys import CFG_BMP_EFFICIENCY
from basin_bmp_sim.config.annual.bmp_response import (
    _load_bmp_efficiency,
    validate_statistical_efficiency_coverage,
)


class RecordingLogger:
    """Test double implementing Recording Logger."""
    def __init__(self) -> None:
        """Initialize the test double and its stored inputs."""
        self.verbose_messages: list[str] = []
        self.warning_messages: list[str] = []

    def verbose(self, message, *args, **kwargs) -> None:
        """Accept a verbose-level message in the test logger.

        Parameters
        ----------
        message : str
            Diagnostic message or expected error text for the test case.
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        self.verbose_messages.append(str(message))

    def warning(self, message, *args, **kwargs) -> None:
        """Accept a warning-level message in the test logger.

        Parameters
        ----------
        message : str
            Diagnostic message or expected error text for the test case.
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        self.warning_messages.append(str(message))


def test_loader_preserves_explicit_pathways_without_inventing_rows(tmp_path):
    """Verify loader preserves explicit pathways without inventing rows.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "efficiency.csv"
    pd.DataFrame([
        {"cps": 340, "pollutant": "TN", "pathway": "surface", "value": .25},
        {"cps": 340, "pollutant": "TN", "pathway": "custom", "value": .10},
    ]).to_csv(path, index=False)
    loaded = _load_bmp_efficiency({CFG_BMP_EFFICIENCY: str(path)}, [340], ["TN"], RecordingLogger())
    assert loaded.set_index("pathway")["value"].to_dict() == {"surface": .25, "custom": .10}
    validate_statistical_efficiency_coverage(loaded, [340], ["TN"], ["surface", "custom"])
    with pytest.raises(ValueError, match="missing required statistical-mode coverage"):
        validate_statistical_efficiency_coverage(loaded, [340, 590], ["TN"], ["surface", "custom"])


def test_loader_defers_missing_pathway_to_scientific_formulation(tmp_path):
    """Verify loader defers missing pathway to scientific formulation.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "efficiency.csv"
    pd.DataFrame([{"cps": 340, "pollutant": "TN", "value": .35}]).to_csv(path, index=False)
    logger = RecordingLogger()
    loaded = _load_bmp_efficiency({CFG_BMP_EFFICIENCY: str(path)}, [340], ["TN"], logger)
    assert "pathway" not in loaded
    from basin_bmp_sim.config.annual.bmp_response import _complete_plet_bmp_efficiency_coverage
    completed = _complete_plet_bmp_efficiency_coverage(loaded, [340], ["TN"], logger)
    assert completed.set_index("pathway")["value"].to_dict() == {"surface": .35, "subsurface": 0.}


def test_efficiency_sampler_rejects_incomplete_internal_pathway_state() -> None:
    """Verify efficiency sampler rejects incomplete internal pathway state."""
    model = SimpleNamespace(
        inputs=SimpleNamespace(
            pollutants=['TN'],
            bmp_efficiency_stats={340: [{'surface': {'value': 0.25}}]},
        ),
        _sample_from_stats=lambda stats, kind: float(stats['value']),
    )

    with pytest.raises(ValueError, match="missing pathways"):
        _sample_efficiency_map(model, 340, 0)


def test_statistical_efficiency_coverage_indexes_integer_codes_without_mutation():
    """Preserve textual input codes and detect gaps before validating statistics."""
    frame = pd.DataFrame({
        "cps": ["0340", "0340"], "pollutant": ["TN", "TN"],
        "pathway": ["tile", "surface"], "value": [.1, .2],
    })
    out = validate_statistical_efficiency_coverage(frame, [340], ["TN"], ["surface", "tile"])
    pd.testing.assert_frame_equal(out, frame)
    frame["value"] = 2.
    with pytest.raises(ValueError) as exc:
        validate_statistical_efficiency_coverage(frame, [590, 340], ["TN"], ["surface", "tile"])
    assert str(exc.value) == (
        "bmp_efficiency is missing required statistical-mode coverage: "
        "cps=590, pollutant=TN, pathway=surface, cps=590, pollutant=TN, pathway=tile"
    )
    with pytest.raises(ValueError, match="bmp_efficiency contains duplicate rows"):
        validate_statistical_efficiency_coverage(
            frame.iloc[[0, 0, 1]], [590, 340], ["TN"], ["surface", "tile"])
