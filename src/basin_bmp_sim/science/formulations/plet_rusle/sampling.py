"""Sample parcel parameters, concentrations and hydrology for PLET/RUSLE."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from basin_bmp_sim.common.distributions import sample_group_key, stats_from_row
from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
    PLET_CLASSIFICATION_PARAMETERS,
    PLET_DERIVED_PARAMETERS as _PLET_DERIVED_PARAMETERS,
)
from basin_bmp_sim.science.annual.parameters import parameter_unit_kind, sampling_kind_for_parameter
from basin_bmp_sim.science.annual.inputs import PreparedAnnualInputs
from basin_bmp_sim.science.annual.shared_inputs import validate_parcel_groups
from basin_bmp_sim.science.random_streams import scientific_stream

from .parameters import (
    _ParcelRowIndex,
    _parameter_row_index,
    _rows_for_pid,
    canonical_parameter_name,
    normalize_plet_hsg,
    normalize_plet_land_cover,
)


def _sample_stats(
    ctx: Any,
    stats: Mapping[str, float],
    *,
    kind: Optional[str] = None,
) -> float:
    """Sample one numeric value using an explicit physical sampling domain.

    Parameters
    ----------
    ctx : Any
        Object providing ``_sample_from_stats``.
    stats : Mapping[str, float]
        Sampling statistics or a fixed ``value`` entry.
    kind : str or None, optional
        Physical sampling semantic. Bounded Normal inputs are sampled as
        truncated Normal distributions; fixed/explicit support values outside
        the domain are rejected rather than clipped.

    Returns
    -------
    float
        Sampled numeric value.
    """
    return float(ctx._sample_from_stats(dict(stats), kind=kind))


def _sample_parameter_table(
    ctx: Any,
    table: Optional[pd.DataFrame],
    parcel_ids: Sequence[str],
    *,
    cache_prefix: str,
) -> List[Dict[str, Any]]:
    """Build sampled parameter dictionaries for each parcel.

    Parameters
    ----------
    ctx : Any
        Context object providing sampling helpers and input tables.
    table : pandas.DataFrame or None
        Source table containing parameter rows.
    parcel_ids : sequence of str
        Parcel identifiers to sample.
    cache_prefix : str
        Prefix used to separate cached samples for different input tables.

    Returns
    -------
    list[dict[str, Any]]
        Sampled parameter values for each parcel.
    """
    # Raw table callers bypass the prepared snapshot's one-time check.
    if not isinstance(getattr(ctx, "inputs", None), PreparedAnnualInputs):
        parcel_ids = tuple(parcel_ids)
        validate_parcel_groups(table, parcel_ids, cache_prefix, parameters=True)
    sampled: List[Dict[str, Any]] = []
    cache: Dict[Tuple[str, str, str], Any] = {}
    row_index = None
    for pid in parcel_ids:
        if row_index is None:
            row_index = _parameter_row_index(table)
        values: Dict[str, Any] = {}
        for row in _rows_for_pid(table, str(pid), row_index=row_index):
            parameter = canonical_parameter_name(row["parameter"])
            variable_key, group_key = sample_group_key(
                row, pid=str(pid), variable=parameter
            )
            cache_key = (cache_prefix, variable_key, group_key)
            if cache_key not in cache:
                if parameter in PLET_CLASSIFICATION_PARAMETERS:
                    raw_value = row.get("value")
                    if pd.isna(raw_value) or str(raw_value).strip() == "":
                        raise ValueError(
                            f"No fixed value supplied for PLET classification "
                            f"'{parameter}'"
                        )
                    if parameter == "land_cover":
                        cache[cache_key] = normalize_plet_land_cover(raw_value)
                    else:
                        cache[cache_key] = normalize_plet_hsg(raw_value)
                else:
                    stats = stats_from_row(
                        row, {"pid", "parameter", "sample_group", "units"},
                        expected_kind=parameter_unit_kind(parameter),
                    )
                    if not stats:
                        raise ValueError(
                            f"No value or statistics supplied for {cache_prefix} "
                            f"parameter '{parameter}'"
                        )
                    with scientific_stream(ctx, "environmental_parameters", *cache_key):
                        cache[cache_key] = _sample_stats(
                            ctx, stats, kind=sampling_kind_for_parameter(parameter),
                        )
            values[parameter] = cache[cache_key]
        sampled.append(values)
    return sampled


def _sample_concentrations(ctx: Any, table: Optional[pd.DataFrame], parcel_ids: Sequence[str], *, process="surface_concentrations") -> List[Dict[str, float]]:
    """Build sampled concentration dictionaries for each parcel.

    Parameters
    ----------
    ctx : Any
        Context object providing sampling helpers.
    table : pandas.DataFrame or None
        Source table containing pollutant concentration rows.
    parcel_ids : sequence of str
        Parcel identifiers to sample.
    process : str
        Named scientific process used to resolve a method or derive its random
        stream.

    Returns
    -------
    list[dict[str, float]]
        Sampled concentrations for each parcel.
    """
    if not isinstance(getattr(ctx, "inputs", None), PreparedAnnualInputs):
        parcel_ids = tuple(parcel_ids)
        validate_parcel_groups(table, parcel_ids, process, parameters=False)
    sampled: List[Dict[str, float]] = []
    cache: Dict[Tuple[str, str], float] = {}
    if table is None:
        return [{} for _ in parcel_ids]
    row_index = None
    for pid in parcel_ids:
        if row_index is None:
            row_index = _ParcelRowIndex(table, None if table.empty else table["pollutant"])
        values: Dict[str, float] = {}
        for row in row_index.iter_rows(pid):
            pollutant = str(row["pollutant"]).strip().upper()
            variable_key, group_key = sample_group_key(
                row, pid=str(pid), variable=pollutant
            )
            key = (variable_key, group_key)
            if key not in cache:
                stats = stats_from_row(
                    row, {"pid", "pollutant", "sample_group", "units"}
                )
                if not stats:
                    raise ValueError(f"No concentration value or statistics supplied for {pid}/{pollutant}")
                with scientific_stream(ctx, process, *key):
                    cache[key] = _sample_stats(ctx, stats, kind="nonnegative")
            values[pollutant] = cache[key]
        sampled.append(values)
    return sampled


class _HydrologyRowIndex:
    """Index hydrology row positions without parsing distributions or drawing."""

    def __init__(self, ctx) -> None:
        """Prepare strict class and optional parcel keys for one baseline.

        Parameters
        ----------
        ctx : Any
            Scientific context providing the validated hydrology input table.

        Raises
        ------
        ValueError
            If no nonempty hydrology DataFrame is available.
        """
        generation = getattr(ctx.inputs, "load_generation", {}) or {}
        self.table = generation.get("_hydrology_lookup_table")
        if self.table is None or not isinstance(self.table, pd.DataFrame) or self.table.empty:
            raise ValueError(
                "plet_rusle requires validated curve-number and infiltration-fraction input tables"
            )
        self.by_parcel = "pid" in self.table
        columns = [self.table[name].astype(str) for name in ("land_cover", "hsg", "parameter")]
        if self.by_parcel:
            columns.append(self.table["pid"].map(str))
        self.positions: dict[tuple[str, ...], list[int]] = {}
        for position, key in enumerate(zip(*columns)):
            self.positions.setdefault(key, []).append(position)

    def matching(self, land_cover, hsg, parameter, pid):
        """Return strict class/parameter/PID matches, retaining duplicate rows.

        Parameters
        ----------
        land_cover : str
            Canonical land-cover classification.
        hsg : str
            Canonical hydrologic soil group.
        parameter : str
            Hydrology variable requested for this class pair.
        pid : str
            Exact string parcel key, used only for tables with a PID column.

        Returns
        -------
        sequence of int
            Matching source-row positions, including duplicate matches so
            the sampler can retain its exact-one-row validation.
        """
        key = (land_cover, hsg, parameter)
        if self.by_parcel:
            key += (str(pid),)
        return self.positions.get(key, ())


def _sample_plet_hydrology(
    ctx: Any,
    land_cover: Any,
    hsg: Any,
    *,
    pid: str,
    cache: Dict[Tuple[str, str], float],
    row_index: Optional[_HydrologyRowIndex] = None,
) -> Dict[str, Any]:
    """Sample CN and infiltration fraction for one parcel's PLET class pair.

        Production ``plet_rusle`` runs assemble a validated hydrology table from
        ``input_curve_number`` and ``input_infiltration_fraction`` across input scopes.
        Each land-cover/HSG pairing has one row for each variable, and each row may
        be a fixed value or a distribution. Rows are sampled independently
        for each parcel unless a ``sample_group`` requests a shared draw.
        HUC/domain rows receive automatic source-row groups during inheritance.

        Parameters
        ----------
        ctx : Any
            Active scenario or model context.
        land_cover : Any
            PLET land-cover classification.
        hsg : Any
            Hydrologic soil group classification.
        pid : str
            Parcel identifier.
        cache : Dict[Tuple[str, str], float]
            Cache of previously sampled values.
        row_index : _HydrologyRowIndex or None, optional
            Transient row positions prepared once for this baseline. Direct
            calls continue to resolve their context's table themselves.

        Returns
        -------
        Dict[str, Any]
            Sampled PLET hydrology parameters for the parcel.

        Raises
        ------
        ValueError
            If the validated hydrology lookup is unavailable, ambiguous, or lacks statistics for the requested class pair.

    """
    index = row_index if row_index is not None else _HydrologyRowIndex(ctx)
    canonical_land_cover = normalize_plet_land_cover(land_cover)
    canonical_hsg = normalize_plet_hsg(hsg)
    values: Dict[str, Any] = {
        "land_cover": canonical_land_cover,
        "hsg": canonical_hsg,
    }
    for parameter in _PLET_DERIVED_PARAMETERS:
        if parameter == "cn" and str(pid) in getattr(ctx.inputs, "plet_urban_categories", {}):
            continue
        positions = index.matching(canonical_land_cover, canonical_hsg, parameter, pid)
        if len(positions) != 1:
            raise ValueError(
                "PLET hydrology inputs must contain exactly one row for "
                f"land_cover={canonical_land_cover}, hsg={canonical_hsg}, "
                f"parameter={parameter}; found {len(positions)}"
            )
        row = index.table.iloc[positions[0]]
        stats = stats_from_row(
            row,
            {
                "land_cover",
                "hsg",
                "parameter",
                "sample_group",
                "units",
                "notes",
            },
        )
        if not stats:
            raise ValueError(
                f"PLET hydrology inputs have no value/distribution for "
                f"{canonical_land_cover}/{canonical_hsg}/{parameter}"
            )
        variable = f"hydrology:{canonical_land_cover}:{canonical_hsg}:{parameter}"
        variable_key, group_key = sample_group_key(
            row, pid=str(pid), variable=variable
        )
        cache_key = (variable_key, group_key)
        if cache_key not in cache:
            with scientific_stream(ctx, "hydrology", *cache_key):
                cache[cache_key] = _sample_stats(
                    ctx, stats, kind=sampling_kind_for_parameter(parameter)
                )
        values[parameter] = float(cache[cache_key])
    return values
