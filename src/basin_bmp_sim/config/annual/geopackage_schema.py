"""Schema declarations and structural validation for annual input GeoPackages.

The registry in this module is the single source of truth for user-facing
``input_*`` tables. Its keys describe parcel inputs; HUC tables substitute
``huc_id`` for ``pid`` and domain tables omit the spatial key. Hydrology lookups
retain their classification keys and may optionally include a parcel ``pid``.
Where a variable supports a package-wide default, ``pid IS NULL`` represents
that default and exact integer ``pid`` rows override it. Loaders may still perform
variable-specific semantic validation, but table discovery, key columns,
required modes, and basic input kinds are defined here so the contract is not
spread across several modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import difflib
from numbers import Real
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from basin_bmp_sim.common.columns import COL_PID, COL_PID_DOWN
from basin_bmp_sim.config.keys import CFG_PARCELS, ci_get

from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
    PLET_CLASSIFICATION_PARAMETERS,
    PLET_REQUIRED_PARAMETERS,
)

# Input schema metadata
INPUT_SCHEMA_TABLE = "model_input_schema"
INPUT_SCHEMA_VERSION = 3

# Canonical tables/layers in consolidated GeoPackage inputs.
# Structural tables have no ``input_`` prefix. Every user-supplied parcel-side
# model variable is stored in its own ``input_*`` table.
GPKG_PARCELS_LAYER = "parcels"
GPKG_PARCEL_DOWN_TABLE = "parcel_down"
GPKG_PARCEL_OUTLETS_TABLE = "parcel_outlets"
GPKG_OUTLETS_LAYER = "outlets"
GPKG_OUTLET_STATS_TABLE = "outlet_stats"

# Standard per-variable parcel input tables. Values in these tables all use the
# same fixed-value/distribution columns; only their key columns differ.
PARCEL_PARAMETER_INPUT_TABLES = {
    "annual_precip_in": "input_annual_precip_in",
    "avg_rain_in": "input_avg_rain_in",
    "rain_days": "input_rain_days",
    "rain_correction_fraction": "input_rain_correction_fraction",
    "runoff_day_fraction": "input_runoff_day_fraction",
    "land_cover": "input_land_cover",
    "hsg": "input_hsg",
    "ia_ratio": "input_ia_ratio",
    "r": "input_rusle_r",
    "k": "input_rusle_k",
    "ls": "input_rusle_ls",
    "c": "input_rusle_c",
    "p": "input_rusle_p",
    "sdr": "input_sediment_delivery_ratio",
    "sediment_n_pct": "input_sediment_n_pct",
    "sediment_p_pct": "input_sediment_p_pct",
    "enrichment_ratio": "input_enrichment_ratio",
}
GPKG_INPUT_SELECTION_WEIGHT = "input_selection_weight"
GPKG_INPUT_CURVE_NUMBER = "input_curve_number"
GPKG_INPUT_INFILTRATION_FRACTION = "input_infiltration_fraction"
GPKG_INPUT_POLLUTANT_LOAD_RATE = "input_pollutant_load_rate"
GPKG_INPUT_SURFACE_CONCENTRATION = "input_surface_concentration"
GPKG_INPUT_SUBSURFACE_CONCENTRATION = "input_subsurface_concentration"
GPKG_DELIVERY_RATIO_TABLES = {
    "sdr_f_to_s": "input_sdr_f_to_s",
    "sdr_s_to_o": "input_sdr_s_to_o",
    "ndr_f_to_s": "input_ndr_f_to_s",
    "ndr_s_to_o": "input_ndr_s_to_o",
}

# Consolidated input schema
@dataclass(frozen=True)
class InputVariableSpec:
    """Description of one user-facing ``input_*`` table."""

    name: str
    table: str
    key_columns: tuple[str, ...]
    kind: str
    required_modes: tuple[str, ...] = ()
    canonical_units: str | None = None
    default_row_allowed: bool = False


def _build_input_variable_specs() -> dict[str, InputVariableSpec]:
    """Build the canonical input-variable schema from registered specifications.

    Returns
    -------
    dict of str to InputVariableSpec
        Input variable specifications keyed by canonical table name, with
        units, key columns, domains, and scope rules.
    """
    registry: dict[str, InputVariableSpec] = {}
    for parameter, table in PARCEL_PARAMETER_INPUT_TABLES.items():
        kind = (
            "classification"
            if parameter in PLET_CLASSIFICATION_PARAMETERS
            else "numeric_distribution"
        )
        required_modes = ("plet_rusle",) if parameter in PLET_REQUIRED_PARAMETERS else ()
        registry[table] = InputVariableSpec(
            name=parameter,
            table=table,
            key_columns=("pid",),
            kind=kind,
            required_modes=required_modes,
            default_row_allowed=True,
        )
    registry[GPKG_INPUT_SELECTION_WEIGHT] = InputVariableSpec(
        name="selection_weight",
        table=GPKG_INPUT_SELECTION_WEIGHT,
        key_columns=("pid",),
        kind="fixed_numeric",
        default_row_allowed=True,
    )
    registry[GPKG_INPUT_CURVE_NUMBER] = InputVariableSpec(
        name="cn",
        table=GPKG_INPUT_CURVE_NUMBER,
        key_columns=("land_cover", "hsg"),
        kind="numeric_distribution",
        required_modes=("plet_rusle",),
    )
    registry[GPKG_INPUT_INFILTRATION_FRACTION] = InputVariableSpec(
        name="infiltration_fraction",
        table=GPKG_INPUT_INFILTRATION_FRACTION,
        key_columns=("land_cover", "hsg"),
        kind="numeric_distribution",
        required_modes=("plet_rusle",),
    )
    registry[GPKG_INPUT_POLLUTANT_LOAD_RATE] = InputVariableSpec(
        name="pollutant_load_rate",
        table=GPKG_INPUT_POLLUTANT_LOAD_RATE,
        key_columns=("pid", "pollutant"),
        kind="numeric_distribution",
        required_modes=("statistical",),
        default_row_allowed=True,
    )
    registry[GPKG_INPUT_SURFACE_CONCENTRATION] = InputVariableSpec(
        name="surface_concentration",
        table=GPKG_INPUT_SURFACE_CONCENTRATION,
        key_columns=("pid", "pollutant"),
        kind="numeric_distribution",
        default_row_allowed=True,
    )
    registry[GPKG_INPUT_SUBSURFACE_CONCENTRATION] = InputVariableSpec(
        name="subsurface_concentration",
        table=GPKG_INPUT_SUBSURFACE_CONCENTRATION,
        key_columns=("pid", "pollutant"),
        kind="numeric_distribution",
        default_row_allowed=True,
    )
    for name, table in GPKG_DELIVERY_RATIO_TABLES.items():
        registry[table] = InputVariableSpec(
            name=name,
            table=table,
            key_columns=("pid", "oid"),
            kind="fixed_numeric",
            default_row_allowed=True,
        )
    return registry


INPUT_VARIABLE_SPECS: dict[str, InputVariableSpec] = _build_input_variable_specs()
KNOWN_INPUT_TABLES = frozenset(INPUT_VARIABLE_SPECS)


def required_input_tables(mode: str) -> frozenset[str]:
    """Return tables that must exist across the selected input scopes for a mode.

    Parameters
    ----------
    mode : str
        Load-generation mode, normally ``statistical`` or ``plet_rusle``.

    Returns
    -------
    frozenset of str
        Canonical variable-table names that must be present across configured
        scopes for the selected load-generation mode.
    """
    normalized = str(mode).strip().lower()
    return frozenset(
        spec.table
        for spec in INPUT_VARIABLE_SPECS.values()
        if normalized in spec.required_modes
    )


def _matches_schema_version(value: Any) -> bool:
    """Compare SQLite number or numeric text metadata to the declared version.

    Parameters
    ----------
    value : int, float or str
        Schema-version metadata read from SQLite; numeric text is permitted,
        but Boolean, nonfinite, and nonintegral values are not.

    Returns
    -------
    bool
        Whether the finite integral metadata value equals the supported
        GeoPackage input schema version.
    """
    if isinstance(value, str):
        text = value.strip()
        if not text.isascii() or "_" in text:
            return False
        try:
            version = Decimal(text)
        except InvalidOperation:
            return False
        return version.is_finite() and version == INPUT_SCHEMA_VERSION
    return isinstance(value, Real) and value == INPUT_SCHEMA_VERSION


def _validate_input_package_schema(
    cfg: Dict[str, Any], load_mode: str, logger: Any,
    *, input_tables: Optional[Mapping[str, Any]] = None,
) -> None:
    """Reject unknown input tables and require mode-specific tables.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    load_mode : str
        Load-generation mode, normally ``statistical`` or ``plet_rusle``.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.
    input_tables : Optional[Mapping[str, Any]]
        Already resolved input tables keyed by logical table name; absent
        tables may be read from configured sources.
    """
    # Keep the declarative table registry usable without importing its I/O stack.
    from basin_bmp_sim.common.io import (
        list_geopackage_tables, read_geopackage_table, read_geopackage_table_info,
    )
    from basin_bmp_sim.common.table_normalization import normalize_columns, require_columns

    raw_package = ci_get(cfg, CFG_PARCELS)
    # The spatial parcel loader owns path existence/requiredness. Keeping this
    # helper focused on schema discovery also makes it easy to unit-test loader
    # stages independently with mocked spatial inputs.
    if raw_package is None:
        return
    package = Path(raw_package)
    if not package.exists():
        return
    table_names = set(list_geopackage_tables(package))
    supplied_input_tables = {name for name in table_names if name.startswith("input_")}
    unknown = sorted(supplied_input_tables - set(KNOWN_INPUT_TABLES))
    if unknown:
        details = []
        known = sorted(KNOWN_INPUT_TABLES)
        for name in unknown:
            match = difflib.get_close_matches(name, known, n=1, cutoff=0.65)
            details.append(f"{name!r}" + (f" (did you mean {match[0]!r}?)" if match else ""))
        raise ValueError("Unknown input_* table(s) in parcels GeoPackage: " + ", ".join(details))

    available = table_names | set(input_tables or {})
    required = set(required_input_tables(load_mode))
    categories = (input_tables or {}).get("plet_urban_categories")
    if categories is not None and not categories.empty:
        # Table 6a supplies CN on detailed urban parcels. Hydrology lookup
        # validation still checks every other modeled land-cover/HSG pair.
        required.discard(GPKG_INPUT_CURVE_NUMBER)
    missing = sorted(required - available)
    if missing:
        raise ValueError(
            f"load_generation.mode={load_mode!r} requires input table(s) missing from parcels/HUC/domain GeoPackages: {missing}"
        )

    if INPUT_SCHEMA_TABLE in table_names:
        schema = read_geopackage_table(package, INPUT_SCHEMA_TABLE)
        schema = normalize_columns(schema)
        require_columns(schema, ["schema_version"], INPUT_SCHEMA_TABLE, logger)
        if len(schema) != 1 or not _matches_schema_version(schema["schema_version"].iloc[0]):
            raise ValueError(
                f"{INPUT_SCHEMA_TABLE} must contain exactly one row with schema_version={INPUT_SCHEMA_VERSION}"
            )

        parcel_info = read_geopackage_table_info(package, GPKG_PARCELS_LAYER)
        parcel_columns = {row["name"].lower(): row for row in parcel_info}
        pid_meta = parcel_columns.get(COL_PID)
        if (
            pid_meta is None
            or "INT" not in pid_meta["type"].upper()
            or int(pid_meta["pk"]) != 1
            or "fid" in parcel_columns
        ):
            raise ValueError(
                "GeoPackage schema v3 requires parcels.pid to be the INTEGER PRIMARY KEY "
                "and does not use a separate fid column"
            )

        editable_tables = (set(KNOWN_INPUT_TABLES) | {GPKG_PARCEL_DOWN_TABLE, GPKG_PARCEL_OUTLETS_TABLE, "parcel_huc"}) & table_names
        editable_tables.discard("input_selection_weight")
        for table_name in sorted(editable_tables):
            info = read_geopackage_table_info(package, table_name)
            metadata = {row["name"].lower(): row for row in info}
            if not any(int(row["pk"]) > 0 for row in info):
                raise ValueError(
                    f"GeoPackage schema v3 requires {table_name!r} to have an integer primary-key row ID so it is editable in QGIS"
                )
            for pid_column in (COL_PID, COL_PID_DOWN):
                if pid_column in metadata and "INT" not in metadata[pid_column]["type"].upper():
                    raise ValueError(
                        f"GeoPackage schema v3 requires {table_name}.{pid_column} to use INTEGER storage"
                    )
    else:
        logger.warning(
            f"{INPUT_SCHEMA_TABLE} is not present in {package.name}; accepting the current table layout, "
            f"but future input packages should declare schema_version={INPUT_SCHEMA_VERSION}"
        )
