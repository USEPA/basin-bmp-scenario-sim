"""Versioned evidence for the callable evaluator and primary study workflow.

Version 5 replaces the retired annual transport checks with observed evaluator
and study behavior. Historical reports cannot be upgraded by editing labels.
"""
from __future__ import annotations

from typing import Any, Literal

ACCEPTANCE_REPORT_SCHEMA_VERSION = 5
PORTABILITY_REPORT_SCHEMA_VERSION = 5
GATE_SCHEMA_VERSION = 5
ACCEPTANCE_SCOPE = "inventory_evaluator_repeatability_and_lifetime_verification"
PORTABILITY_SCOPE = "study_serial_spawn_completed_resume_and_reporting_verification"
IDENTITY_FIELDS = (
    "configuration_sha256", "scientific_inputs_sha256", "evaluation_contract_sha256",
    "framework_source_sha256", "evaluator_source_sha256",
)
ACCEPTANCE_CHECKS = (
    "metric_contract_validated", "same_instance_repeat", "fresh_instance_repeat",
    "inventory_isolated", "success_lifetimes_closed", "error_lifetime_closed",
)
PORTABILITY_CHECKS = (
    "serial_parallel_results_identical", "completed_resume_unchanged",
    "report_completed", "report_preserved_run_files", "inputs_unchanged",
)


def validate_report_contract(data: dict[str, Any], kind: Literal["acceptance", "portability"]) -> None:
    """Reject old or mismatched evidence before interpreting its check results.

    Parameters
    ----------
    data : dict
        Decoded verification report whose schema, checks and source identities
        are being validated.
    kind : {'acceptance', 'portability'}
        Evidence contract selected for report schema and scope validation.
    """
    version, scope = {
        "acceptance": (ACCEPTANCE_REPORT_SCHEMA_VERSION, ACCEPTANCE_SCOPE),
        "portability": (PORTABILITY_REPORT_SCHEMA_VERSION, PORTABILITY_SCOPE),
    }[kind]
    actual = data.get(f"{kind}_schema_version")
    if type(actual) is not int or actual != version or data.get("scope") != scope:
        raise ValueError(
            f"{kind.capitalize()} report schema or scope is incompatible; expected schema {version}. "
            "Regenerate verification evidence with the current framework and "
            "basin_bmp_sim.verification.local_verification on each required operating system. "
            "Keep historical reports unchanged; editing labels does not rerun the checks."
        )
