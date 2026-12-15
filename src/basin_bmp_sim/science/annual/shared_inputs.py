"""Validate effective shared-value definitions before annual realizations start."""

from __future__ import annotations

from basin_bmp_sim.common.distributions import sample_group_key, stats_from_row
from basin_bmp_sim.common.sampling_groups import SharedDraws
from basin_bmp_sim.common.table_normalization import is_nonblank
from basin_bmp_sim.science.annual.parameters import parameter_unit_kind
from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
    _ParcelRowIndex, _parameter_row_index, canonical_parameter_name,
    normalize_plet_hsg, normalize_plet_land_cover,
)


def load_group_probability(cfg, mode):
    """Check the optional sensitivity for statistical rows with a shared draw.

    Parameters
    ----------
    cfg : mapping
        Normalized annual formulation.
    mode : str
        Active baseline formulation.

    Returns
    -------
    float
        Probability that a parcel uses its declared group draw. Independent
        rows never participate. Omitting the setting preserves all groups.
    """
    from basin_bmp_sim.common.validation import finite

    if "load_group_probability" not in cfg:
        return 1.
    probability = finite(cfg["load_group_probability"], "load_group_probability")
    if not 0 <= probability <= 1 or mode != "statistical":
        raise ValueError("load_group_probability requires statistical loads and a probability in [0, 1]")
    return probability


def validate_load_groups(inputs) -> None:
    """Check statistical loads in the same pollutant and pathway as the sampler.

    Parameters
    ----------
    inputs : PreparedAnnualInputs or object
        Effective parcel loads after scope resolution and default expansion.
    """
    groups = SharedDraws()
    for pid, entries in zip(inputs.parcel_ids, inputs.pollutant_load_rate_stats):
        for pollutant, entry in zip(inputs.pollutants, entries):
            if entry is None:
                continue
            rows = {"aggregate": entry} if inputs.pollutant_load_rate_is_aggregate else entry
            for path, row in rows.items():
                if not is_nonblank(row.get("sample_group")):
                    continue
                variable = f"load_rate:{pollutant}:{path}"
                key = sample_group_key(row, pid=str(pid), variable=variable)
                stats = stats_from_row(row, expected_kind="load_rate")
                groups.check(key, stats, f"load rate pid={pid}, pollutant={pollutant}, pathway={path}")


def _has_groups(table) -> bool:
    """Identify tables that require a shared-value check.

    Parameters
    ----------
    table : pandas.DataFrame or None
        Source statistics with optional sharing metadata.

    Returns
    -------
    bool
        Whether any row declares a sampling group.
    """
    return table is not None and "sample_group" in table and table["sample_group"].notna().any()


def _parameter_spec(row, parameter):
    """Normalize a PLET parameter for a shared draw.

    Parameters
    ----------
    row : mapping
        Effective source row for a parcel.
    parameter : str
        Canonical variable name used by the sampling cache.

    Returns
    -------
    dict
        Fixed classification or numeric statistics expressed in internal units.
    """
    if parameter == "land_cover":
        return {"value": normalize_plet_land_cover(row["value"])}
    if parameter == "hsg":
        return {"value": normalize_plet_hsg(row["value"])}
    return stats_from_row(row, expected_kind=parameter_unit_kind(parameter))


def validate_parcel_groups(table, parcel_ids, process, *, parameters):
    """Compare only rows that survive per-parcel override selection.

    Parameters
    ----------
    table : pandas.DataFrame or None
        Parameter or concentration rows for one independent sampling cache.
    parcel_ids : sequence of str
        Modeled source parcels.
    process : str
        Input table name for error messages.
    parameters : bool
        Whether keys represent parameters or pollutant concentrations.
    """
    if not _has_groups(table):
        return
    # Each table has its own cache. Check an inherited default only once,
    # on the first parcel that actually uses it.
    groups = SharedDraws()
    index = (_parameter_row_index(table) if parameters
             else _ParcelRowIndex(table, table["pollutant"]))
    seen = set()
    for pid in parcel_ids:
        for _, pos in index._selected_positions(str(pid) if parameters else pid):
            if pos in seen:
                continue
            seen.add(pos)
            row = table.iloc[pos]
            if not is_nonblank(row.get("sample_group")):
                continue
            if parameters:
                variable = canonical_parameter_name(row["parameter"])
                stats = _parameter_spec(row, variable)
            else:
                variable = str(row["pollutant"]).strip().upper()
                stats = stats_from_row(row, expected_kind="concentration")
            key = sample_group_key(row, pid=str(pid), variable=variable)
            groups.check(key, stats, f"{process} row {pos}, pid={pid}")


def validate_plet_groups(inputs) -> None:
    """Check PLET and RUSLE variables using the runtime row-selection rules.

    Parameters
    ----------
    inputs : PreparedAnnualInputs
        Ordered parcels, effective parameter tables and hydrology lookups.
        A fully overridden default supplies no draw and cannot conflict.
    """
    tables = (
        ("plet", inputs.plet_inputs, True),
        ("rusle", inputs.rusle_inputs, True),
        ("surface", inputs.pollutant_concentrations, False),
        ("subsurface", inputs.groundwater_concentrations, False),
    )
    for process, table, parameters in tables:
        validate_parcel_groups(table, inputs.parcel_ids, process, parameters=parameters)

    lookup = inputs.load_generation.get("_hydrology_lookup_table")
    if not _has_groups(lookup) or "pid" not in lookup:
        # Class-only lookups already have a single row per variable and pair.
        return
    groups = SharedDraws()
    classified = _parameter_row_index(inputs.plet_inputs)
    pairs = {}
    for pid in inputs.parcel_ids:
        values = {name: row["value"] for row in classified.iter_rows(str(pid))
                  if (name := canonical_parameter_name(row["parameter"])) in ("land_cover", "hsg")}
        pairs[str(pid)] = (normalize_plet_land_cover(values["land_cover"]), normalize_plet_hsg(values["hsg"]))
    for pos, row in lookup.iterrows():
        pid = str(row["pid"])
        if not is_nonblank(row.get("sample_group")) or pid not in pairs:
            continue
        cover, hsg = pairs[pid]
        if (row["land_cover"], row["hsg"]) != (cover, hsg):
            continue
        parameter = canonical_parameter_name(row["parameter"])
        if parameter == "cn" and pid in inputs.plet_urban_categories:
            continue
        variable = f"hydrology:{cover}:{hsg}:{parameter}"
        key = sample_group_key(row, pid=pid, variable=variable)
        groups.check(key, _parameter_spec(row, parameter), f"hydrology row {pos}, pid={pid}")
