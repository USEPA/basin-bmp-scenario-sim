"""Opt-in serial/spawn/resume/reporting verification of a configured study.

Set BASIN_BMP_PORTABILITY_STUDY to a study.yaml using streaming execution and
at least two selected inventories per strategy. The configured workload runs
unchanged, so choose a scientifically representative study whose cost is
appropriate. Larger watersheds remain outside the ordinary tests/ suite.
"""
from __future__ import annotations

import os

import pytest

from basin_bmp_sim.verification.portability import verify_portability


@pytest.mark.skipif(
    not os.environ.get("BASIN_BMP_PORTABILITY_STUDY"),
    reason="BASIN_BMP_PORTABILITY_STUDY is required for configured study verification",
)
def test_real_scientific_parallel_study_resume_and_reporting():
    """Verify real scientific parallel study resume and reporting."""
    report = verify_portability(os.environ["BASIN_BMP_PORTABILITY_STUDY"], workers=2)
    assert report["process_start_method"] == "spawn"
    assert report["checks"]["serial_parallel_results_identical"]
    assert report["checks"]["completed_resume_unchanged"]
    assert report["checks"]["report_completed"]
    assert report["checks"]["report_preserved_run_files"]
    assert report["checks"]["inputs_unchanged"]
