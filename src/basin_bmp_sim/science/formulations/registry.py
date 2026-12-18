"""Supported, versioned scientific model formulations.

Each definition names a compatible combination of process and BMP response
methods. Selection checks the declared configuration against these definitions;
the builder verifies their executable implementations. Software support does
not establish empirical validity for a particular study domain. Additional
combinations require an explicit definition and implementation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class Formulation:
    identifier: str
    baseline_mode: str
    process_methods: Mapping[str, str]
    bmp_response_methods: Mapping[str, str]


FORMULATIONS: dict[str, Formulation] = {
    "plet_rusle_annual_v1": Formulation(
        "plet_rusle_annual_v1", "plet_rusle",
        {"runoff":"plet_curve_number", "infiltration":"plet_balance",
         "sediment":"rusle", "nutrients":"plet_emc"},
        {"wetland":"plet_pathway_efficiency", "grassed":"plet_pathway_efficiency",
         "infield":"plet_pathway_efficiency"},
    ),
    "statistical_annual_v1": Formulation(
        "statistical_annual_v1", "statistical",
        {"baseline_loads":"statistical_pathway_loads"},
        {"wetland":"plet_pathway_efficiency", "grassed":"plet_pathway_efficiency",
         "infield":"plet_pathway_efficiency"},
    ),
}


def select_formulation(cfg: Mapping[str, Any], *, default_mode: str = "statistical") -> Formulation:
    """Choose the registered definition compatible with the configuration.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with optional formulation identifier
        and a ``load_generation.mode`` declaration.
    default_mode : str, optional
        Mode of the prepared inputs or worker when no mode was supplied.

    Returns
    -------
    Formulation
        Registered formulation definition consistent with the configured
        baseline mode and any explicit formulation identifier.
    """
    simulation = cfg.get("simulation", {})
    if not isinstance(simulation, dict):
        raise ValueError("simulation must be a mapping")
    unknown = set(simulation) - {"formulation", "bmp_methods"}
    if unknown:
        raise ValueError(f"Unknown simulation options: {sorted(unknown, key=str)}")
    loading = cfg.get("load_generation", {})
    if not isinstance(loading, dict):
        raise ValueError("load_generation must be a mapping")
    mode = str(loading.get("mode", default_mode)).strip().lower()
    requested = simulation.get("formulation", {
        "plet_rusle": "plet_rusle_annual_v1", "statistical": "statistical_annual_v1"
    }.get(mode))
    if not isinstance(requested, str) or requested not in FORMULATIONS:
        raise ValueError(
            f"Unsupported model formulation {requested!r}; "
            f"supported: {sorted(FORMULATIONS)}"
        )
    form = FORMULATIONS[requested]
    if mode != form.baseline_mode:
        raise ValueError(
            f"Formulation {requested!r} requires load_generation.mode="
            f"{form.baseline_mode!r}; got {mode!r}"
        )
    methods = simulation.get("bmp_methods", {})
    if not isinstance(methods, dict):
        raise ValueError("simulation.bmp_methods must be a mapping")
    for kind, method in methods.items():
        if kind not in form.bmp_response_methods:
            raise ValueError(f"Unsupported BMP response family: {kind!r}")
        approved = form.bmp_response_methods[kind]
        if method != approved:
            raise ValueError(
                f"Unapproved BMP response method {method!r} for {kind!r} "
                f"in formulation {requested!r}; currently approved: {approved!r}"
            )
    return form
