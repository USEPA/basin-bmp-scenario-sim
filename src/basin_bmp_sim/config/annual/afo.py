"""Load and validate animal feeding operation inputs for the annual formulations."""

from __future__ import annotations

from contextlib import closing, nullcontext
from importlib.resources import as_file
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Sequence

import pandas as pd

from basin_bmp_sim.common.distributions import stats_from_row
from basin_bmp_sim.common.io import read_csv_table
from basin_bmp_sim.common.units import convert_statistics
from basin_bmp_sim.common.table_normalization import (
    is_nonblank,
    normalize_columns,
    validate_unique_rows,
)
from basin_bmp_sim.config.annual.assets import bundled_excretion_reference
from basin_bmp_sim.config.annual.tables import _normalize_integer_identifier_value
from basin_bmp_sim.config.annual.scopes import normalize_huc_id
from basin_bmp_sim.common.statistics_validation import validate_named_parameter_stats
from basin_bmp_sim.config.input_distributions import validate_stats_rows
from basin_bmp_sim.science.afo.excretion import validate_excretion_groups
from basin_bmp_sim.science.afo.parameters import (
    AFO_FEEDLOT_MAX_CONCENTRATIONS as _FEEDLOT_MAX_CONC,
    _EXCRETION_PARAMETERS, _animal_species, _finite,
)
from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
    _ParcelRowIndex, normalize_plet_land_cover,
)


def validate_plet_manure_sources(afo: Mapping[str, Any], surface: pd.DataFrame,
                                 parameters: pd.DataFrame) -> None:
    """Prevent AFO field additions on top of workbook-manured runoff.

    Parameters
    ----------
    afo : mapping
        Prepared operations and explicit receiving parcels.
    surface : pandas.DataFrame
        Resolved surface concentrations for the configured pollutants.
    parameters : pandas.DataFrame
        Validated PLET parameters, including fixed land cover.
    """
    marker = "plet_manure_months"
    if surface is None or marker not in surface or not surface[marker].notna().any():
        return
    active = [op for op in afo["operations"]
              if afo["method"] == "mass_based" or float(op["manure_months"]) > 0]
    explicit = {op["afo_id"] for op in active if op["allocation"] == "explicit"}
    receivers = {row["pid"] for row in afo["fields"] if row["afo_id"] in explicit}
    if any(op["allocation"] == "sampled" for op in active):
        # Match the eligible pool before any realization draws its fields.
        available = afo["area_ha"].copy()
        for op in afo["operations"]:
            available[op["pid"]] -= float(op["feedlot_area_ha"])
        tolerance = 1e-12 if afo["method"] == "mass_based" else 1e-10
        cover = parameters[parameters["parameter"] == "land_cover"]
        covers = _ParcelRowIndex(cover, cover["parameter"])
        for pid, area in available.items():
            if area > tolerance and next(covers.iter_rows(pid))["value"] in {"cropland", "pastureland"}:
                receivers.add(pid)
    concentrations = _ParcelRowIndex(surface, surface["pollutant"])
    for pid in sorted(receivers):
        for row in concentrations.iter_rows(pid):
            if row["pollutant"] not in {"TN", "TP"} or pd.isna(row[marker]):
                continue
            if _finite(row[marker], marker, high=12.) > 0:
                raise ValueError(
                    f"Receiving pid {pid} has workbook manure in {row['pollutant']} runoff "
                    "and could receive AFO manure. Rebuild with --manure-source external "
                    "to prevent double counting."
                )


def _need_columns(df: pd.DataFrame, name: str, required: Sequence[str]) -> None:
    """Require the specified columns in an animal-operation input table.

    Parameters
    ----------
    df : pandas.DataFrame
        AFO attribute table whose required columns are checked before
        preparation.
    name : str
        AFO table label used in the missing-column error.
    required : Sequence[str]
        Column names that must occur in the table.
    """
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def reference_excretion_factors(
    path: str | Path | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Load D384.1 reference rate statistics and required representative masses.

    Parameters
    ----------
    path : str or pathlib.Path or None, optional
        Optional CSV replacement for the bundled manure excretion reference;
        ``None`` loads the distributed reference.

    Returns
    -------
    dict
        Canonical species mapped to nitrogen and phosphorus daily-rate
        distribution statistics and representative animal mass inputs; rate
        units are kg/day per 1,000 kg live mass.
    """
    source = as_file(bundled_excretion_reference()) if path is None else nullcontext(path)
    with source as csv_path:
        label = f"manure excretion factors ({csv_path})"
        table = normalize_columns(read_csv_table(csv_path))
    _need_columns(table, label, ["species", "parameter"])
    if table.empty:
        raise ValueError(f"{label} requires at least one species")
    for column in ("species", "parameter"):
        if table[column].isna().any() or table[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"{label}.{column} must not be blank")
        table[column] = table[column].astype(str).str.strip().str.lower()
    table["species"] = table["species"].map(_animal_species)
    unexpected = set(table["parameter"]) - set(_EXCRETION_PARAMETERS)
    if unexpected:
        raise ValueError(f"{label} contains unsupported parameters: {sorted(unexpected)}")
    validate_unique_rows(table, ["species", "parameter"], label)
    validate_stats_rows(table, label)
    factors = {}
    for species, rows in table.groupby("species", sort=False):
        missing = set(_EXCRETION_PARAMETERS) - set(rows["parameter"])
        if missing:
            raise ValueError(f"{label} species {species!r} is missing parameters: {sorted(missing)}")
        factors[species] = {}
        for _, row in rows.iterrows():
            stats = stats_from_row(row)
            group = row.get("sample_group")
            record: dict[str, Any] = dict(stats)
            if group is not None and pd.notna(group) and str(group).strip():
                record["sample_group"] = str(group).strip()
            factors[species][row["parameter"]] = record
    return factors


def _afo_id(value: Any, label: str) -> str:
    """Normalize operation IDs once, rejecting missing and whitespace-only IDs.

    Parameters
    ----------
    value : str or int
        Source operation identifier; it is converted to trimmed text and must
        be non-null and nonblank.
    label : str
        Input/table label included in validation errors and diagnostics.

    Returns
    -------
    str
        Trimmed nonempty operation identifier, preserving its meaningful text.
    """
    if value is None or pd.isna(value):
        raise ValueError(f"{label} must contain nonblank AFO IDs")
    normalized = str(value).strip()
    if not normalized:
        raise ValueError(f"{label} must contain nonblank AFO IDs")
    return normalized


def _normalize_afo_ids(frame: pd.DataFrame, label: str) -> None:
    """Normalize operation identifiers in place when the table contains them.

    Parameters
    ----------
    frame : pandas.DataFrame
        AFO table whose ``afo_id`` column is normalized in place.
    label : str
        Input/table label included in validation errors and diagnostics.
    """
    if "afo_id" in frame.columns:
        frame["afo_id"] = frame["afo_id"].map(lambda value: _afo_id(value, label))


def _read_table(conn: sqlite3.Connection, name: str, *, optional: bool = False) -> pd.DataFrame:
    """Read an AFO attribute table while excluding geometry and annotation fields.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open SQLite connection used to read the source tables.
    name : str
        SQLite table name to read from the open AFO GeoPackage connection.
    optional : bool
        Whether absence of the requested table is permitted.

    Returns
    -------
    pandas.DataFrame
        AFO attribute rows excluding geometry and annotation columns; an empty
        frame when an optional table is absent.
    """
    names = {str(x[0]) for x in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if name not in names:
        if optional:
            return pd.DataFrame()
        raise ValueError(f"AFO GeoPackage is missing table {name!r}")
    # AFO example GeoPackages expose operation point geometry and explanatory
    # per-record notes in QGIS. Neither is a numerical model input; in
    # particular, the notes field must not be mistaken for a distribution
    # statistic in concentration-increment mode.
    model_columns = [col[1] for col in conn.execute(f'PRAGMA table_info("{name}")')
                     if str(col[1]).strip().lower() not in {"fid", "geom", "notes"}]
    projection = ", ".join('"' + col.replace('"', '""') + '"' for col in model_columns)
    frame = pd.read_sql_query(f'SELECT {projection} FROM "{name}"', conn)
    frame.columns = [str(col).strip().lower() for col in frame.columns]
    return frame


def _integer_pid(value: Any, name: str) -> str:
    """Normalize an exact integer parcel ID to its canonical string form.

    Parameters
    ----------
    value : int, float or str
        Finite integral host/receiver parcel ID; exact integer strings are
        parsed without floating-point conversion.
    name : str
        AFO host or receiving-field label included in identifier validation
        errors.

    Returns
    -------
    str
        Canonical decimal representation of an exact integer PID, without
        rounding large integer strings through binary floating point.

    Raises
    ------
    ValueError
        If the supplied host/receiver ID is not a finite integer parcel
        identifier.
    """
    return str(_normalize_integer_identifier_value(value, name))


def _require_fixed_parameter(
    row: Mapping[str, Any], name: str, label: str,
    *, low: float = 0., high: float | None = None, exclusive_low: bool = False,
) -> float:
    """Reject ambiguous/distribution columns for explicitly fixed AFO fields.

    Parameters
    ----------
    row : mapping
        Wide AFO input row that must provide a fixed value for the requested
        field.
    name : str
        AFO parameter whose bare or fixed-value statistics column is required.
    label : str
        Input/table label included in validation errors and diagnostics.
    low : float
        Lower bound permitted for the validated or sampled value.
    high : float | None
        Upper bound permitted for the validated or sampled value; ``None``
        means no upper limit where supported.
    exclusive_low : bool
        Whether the lower numeric bound is excluded.

    Returns
    -------
    float
        Validated finite fixed scalar within the requested bounds; no
        distribution is sampled.
    """
    stats = validate_named_parameter_stats(
        row, name, label, required=True, low=low, high=high,
        exclusive_low=exclusive_low,
    )
    if set(stats) != {"value"} or pd.isna(row.get(name)):
        raise ValueError(f"{label}: {name} must be one fixed scalar, not a distribution")
    return float(stats["value"])


def _prepare_named(record: dict, row: Mapping[str, Any], name: str, label: str,
                   *, as_statistics: bool = False, **bounds: Any) -> dict[str, float]:
    """Validate a wide input once and replace its columns with a canonical value.

    Bare fixed values stay scalar; prefixed statistics stay mappings, including
    prefixed fixed values. Excretion overrides always use a statistics mapping.
    Missing optional inputs are omitted, so runtime defaults remain explicit.

    Parameters
    ----------
    record : dict
        Mutable prepared AFO record; all original wide columns for the named
        parameter are removed and replaced by its canonical representation.
    row : mapping
        Original wide AFO input row containing the named fixed value or
        distribution statistics.
    name : str
        Base name shared by the bare value and prefixed statistics columns.
    label : str
        Input/table label included in validation errors and diagnostics.
    as_statistics : bool
        Whether to retain a canonical distribution specification instead of
        returning only a fixed scalar.
    bounds : dict
        Bounds forwarded to ``validate_named_parameter_stats``, including
        required, low/high, and exclusive_low when applicable.

    Returns
    -------
    dict of str to float
        Validated canonical statistics, or an empty mapping when the optional
        value is absent. Matching wide columns in ``record`` are replaced with
        the fixed scalar or statistics mapping.
    """
    stats = validate_named_parameter_stats(row, name, label, **bounds)
    bare = is_nonblank(row.get(name))
    for column in list(record):
        if column == name or column.startswith(name + "_"):
            del record[column]
    if stats:
        record[name] = stats["value"] if bare and not as_statistics else stats
    return stats


def load_afo_inputs(path: str | Path, parcels: pd.DataFrame, pollutants: Sequence[str],
                    *, method: str = "concentration_increment", mode: str = "plet_rusle",
                    pathways: Sequence[str] = ("surface",), surface_pathway: str = "surface",
                    parcel_path: str | Path | None = None,
                    excretion_factors_path: str | Path | None = None,
                    runoff_adjusted_export: bool = False,
                    reference_runoff_mm: float | None = None,
                    feedlot_bmp_cps: Sequence[int] = ()) -> dict[str, Any]:
    """Load, validate and prepare AFO inputs for repeated realizations.

    Parameters
    ----------
    path : path-like
        Read-only AFO GeoPackage containing operation, animal, and method-
        specific manure tables.
    parcels : pd.DataFrame
        Parcel rows with identifiers and physical dimensions; spatial
        operations also require geometry and CRS.
    pollutants : Sequence[str]
        Canonical pollutant names, in the order used by load arrays.
    method : str, optional
        Manure source formulation: ``mass_based`` for nutrient conservation or
        ``concentration_increment`` for seasonal concentration exposure.
    mode : str
        Load-generation mode, normally ``statistical`` or ``plet_rusle``.
    pathways : Sequence[str]
        Pathway names in the order used by pathway-load arrays.
    surface_pathway : str
        Pathway name receiving direct feedlot or manure-attributable surface
        loads.
    parcel_path : path-like or None, optional
        Parcel GeoPackage used for optional HUC-scoped statistical AFO
        hydrology; it is separate from the AFO tables.
    excretion_factors_path : str | Path | None
        External excretion-factor reference; otherwise use the bundled
        reference.
    runoff_adjusted_export : bool
        Whether field export fractions are adjusted by annual runoff relative
        to the reference runoff.
    reference_runoff_mm : float | None
        Positive annual reference runoff depth in mm/yr used by the runoff
        adjustment.
    feedlot_bmp_cps : Sequence[int]
        Practice codes explicitly configured to target feedlot sources.

    Returns
    -------
    dict
        Prepared AFO operations, cohorts, receiving fields, projected geometry,
        hydrology and manure/BMP settings. Fixed values and validated
        distributions remain unsampled.
    """
    if not isinstance(runoff_adjusted_export, bool):
        raise ValueError("manure_loading.runoff_adjusted_export must be boolean")
    if method == "mass_based":
        if runoff_adjusted_export:
            if reference_runoff_mm is None:
                raise ValueError("runoff-adjusted manure export requires reference_runoff_mm")
            reference_runoff_mm = _finite(
                reference_runoff_mm, "manure_loading.reference_runoff_mm", low=1e-12
            )
        elif reference_runoff_mm is not None:
            raise ValueError("reference_runoff_mm requires runoff_adjusted_export: true")
    elif runoff_adjusted_export or reference_runoff_mm is not None:
        raise ValueError("runoff-adjusted manure export requires method: mass_based")
    package = Path(path)
    if not package.is_file():
        raise FileNotFoundError(f"AFO GeoPackage not found: {package}")
    with closing(sqlite3.connect(package.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        operations = _read_table(conn, "afo_operations")
        animals = _read_table(conn, "afo_animals")
        fields = _read_table(conn, "afo_manure_fields", optional=True)
        increments = _read_table(conn, "afo_manure_concentration_increments", optional=method == "mass_based")
        management = _read_table(conn, "afo_manure_management", optional=method != "mass_based")
        eligibility = _read_table(conn, "afo_field_eligibility", optional=mode != "statistical")
        hydrology = _read_table(conn, "afo_hydrology", optional=mode != "statistical")
        recovery = _read_table(conn, "afo_feedlot_manure_effects", optional=True)
    operation_columns = ["afo_id", "pid", "feedlot_area_ha", "paved_pct", "allocation"]
    excretion_factors = {}
    if method == "concentration_increment":
        operation_columns.append("manure_months")
    _need_columns(operations, "afo_operations", operation_columns)
    if "manure_months" not in operations.columns:
        operations["manure_months"] = 12.0
    _need_columns(animals, "afo_animals", ["afo_id", "species"])
    if method not in {"mass_based", "concentration_increment"}:
        raise ValueError("manure_loading.method must be mass_based or concentration_increment")
    if method == "concentration_increment":
        _need_columns(increments, "afo_manure_concentration_increments", ["land_cover", "pollutant"])
    else:
        _need_columns(management, "afo_manure_management", ["afo_id"])
        if mode == "statistical":
            _need_columns(eligibility, "afo_field_eligibility", ["pid", "eligible"])
            _need_columns(hydrology, "afo_hydrology", ["pid"])
            if surface_pathway not in pathways:
                raise ValueError(f"Configured surface pathway {surface_pathway!r} is not an active statistical pathway")
    if not fields.empty:
        _need_columns(fields, "afo_manure_fields", ["afo_id", "pid"])
    if not recovery.empty:
        if method != "mass_based":
            raise ValueError("afo_feedlot_manure_effects requires mass_based manure loading")
        _need_columns(recovery, "afo_feedlot_manure_effects", ["afo_id", "cps"])
    if operations.empty:
        raise ValueError("AFO package requires at least one operation")
    for table, label in ((operations, "afo_operations.afo_id"),
                         (animals, "afo_animals.afo_id"),
                         (fields, "afo_manure_fields.afo_id"),
                         (management, "afo_manure_management.afo_id"),
                         (recovery, "afo_feedlot_manure_effects.afo_id")):
        _normalize_afo_ids(table, label)
    operations["pid"] = operations["pid"].astype(object)
    if operations["afo_id"].duplicated().any():
        raise ValueError("afo_operations.afo_id must contain distinct nonblank IDs")
    op_ids = set(operations["afo_id"])
    prepared_recovery = []
    if not recovery.empty:
        cps_allowed = {int(c) for c in feedlot_bmp_cps}
        cps_normalized = []
        for _, row in recovery.iterrows():
            op_id = row["afo_id"]
            if op_id not in op_ids:
                raise ValueError(f"afo_feedlot_manure_effects references unknown operation {op_id!r}")
            cps = _integer_pid(row["cps"], "afo_feedlot_manure_effects.cps")
            cps = int(cps)
            if cps not in cps_allowed:
                raise ValueError(f"afo_feedlot_manure_effects CPS {cps} must be in feedlot_bmp_cps")
            cps_normalized.append(cps)
            rec = row.to_dict()
            rec["cps"] = cps
            _prepare_named(
                rec, row, "additional_collection_fraction",
                f"afo_feedlot_manure_effects[{op_id}/{cps}]",
                required=True, low=0., high=1.,
            )
            prepared_recovery.append(rec)
        recovery["cps"] = cps_normalized
        if recovery.duplicated(["afo_id", "cps"]).any():
            raise ValueError("Duplicate afo_feedlot_manure_effects operation/CPS pair")
    area_by_pid = dict(zip(parcels["pid"].astype(str), parcels["area_ha"].astype(float)))
    prepared_operations = []
    for k, row in operations.iterrows():
        op_id = row["afo_id"]
        pid = _integer_pid(row["pid"], f"afo_operations[{op_id}].pid")
        if pid not in area_by_pid:
            raise ValueError(f"Operation {op_id} refers to unknown host pid {pid}")
        operations.at[k, "pid"] = pid
        _require_fixed_parameter(row, "feedlot_area_ha", f"afo_operations[{op_id}]",
                                 exclusive_low=True)
        area = _finite(row["feedlot_area_ha"], f"{op_id}.feedlot_area_ha", low=1e-12)
        if area > area_by_pid[pid] + 1e-8:
            raise ValueError(f"Operation {op_id} feedlot area exceeds host parcel area")
        _require_fixed_parameter(row, "paved_pct", f"afo_operations[{op_id}]", high=100.)
        if method == "concentration_increment":
            _require_fixed_parameter(row, "manure_months", f"afo_operations[{op_id}]",
                                     high=12.)
        allocation_mode = str(row["allocation"]).strip().lower()
        if allocation_mode not in {"explicit", "sampled"}:
            raise ValueError(f"Operation {op_id} allocation must be explicit or sampled")
        operations.at[k, "allocation"] = allocation_mode
        rec = operations.loc[k].to_dict()
        if allocation_mode == "sampled":
            selection = row.get("selection")
            if pd.isna(selection) or not selection:
                selection = "nearest"
            selection = str(selection).strip().lower()
            if selection not in {"nearest", "random"}:
                raise ValueError(f"Operation {op_id} selection must be nearest or random")
            operations.loc[k, "selection"] = selection
            rec["selection"] = selection
            _prepare_named(
                rec, row, "n_fields", f"afo_operations[{op_id}]",
                required=True, low=1.,
            )
        prepared_operations.append(rec)
    host_area = {}
    for _, row in operations.iterrows():
        host_area[row["pid"]] = host_area.get(row["pid"], 0.) + float(row["feedlot_area_ha"])
    for pid, total in host_area.items():
        if total > area_by_pid[pid] + 1e-8:
            raise ValueError(f"Combined feedlot footprints exceed parcel area for pid {pid}")
    for op_id in op_ids:
        if not animals["afo_id"].eq(op_id).any():
            raise ValueError(f"Operation {op_id} has no animal inventory")
    prepared_animals = []
    for _, row in animals.iterrows():
        rec = row.to_dict()
        op_id = str(row["afo_id"]).strip()
        if op_id not in op_ids:
            raise ValueError(f"afo_animals references unknown AFO {op_id}")
        if not str(row["species"]).strip():
            raise ValueError("afo_animals.species must not be blank")
        _prepare_named(
            rec, row, "count", f"afo_animals[{op_id}/{row['species']}]",
            required=True, low=0.,
        )
        _prepare_named(
            rec, row, "animal_days", f"afo_animals[{op_id}/{row['species']}]",
            low=0., high=366.,
        )
        for pol in set(p.upper() for p in pollutants).intersection(_FEEDLOT_MAX_CONC):
            factor = f"factor_{pol.lower()}"
            if factor not in animals or pd.isna(row[factor]):
                raise ValueError(f"afo_animals requires {factor} for {op_id}; PLET equivalent animal factor")
            _require_fixed_parameter(row, factor, f"afo_animals[{op_id}/{row['species']}]")
        prepared_animals.append(rec)
    if fields.empty and "afo_id" not in fields:
        fields = pd.DataFrame(columns=["afo_id", "pid"])
    fields["pid"] = fields["pid"].astype(object)
    # Check relations after canonical integer PID and AFO-ID conversion: 1,
    # 1.0, and " 1 " all represent the same parcel, not distinct receivers.
    for k, row in fields.iterrows():
        op_id = row["afo_id"]
        pid = _integer_pid(row["pid"], "afo_manure_fields.pid")
        if op_id not in op_ids or pid not in area_by_pid:
            raise ValueError(f"Invalid manure field reference {op_id}/{pid}")
        fields.at[k, "pid"] = pid
    if fields.duplicated(["afo_id", "pid"]).any():
        raise ValueError("Duplicate operation-to-receiving-parcel relation")
    for _, row in fields.iterrows():
        op_id, pid = row["afo_id"], row["pid"]
        if validate_named_parameter_stats(
            row, "weight", f"afo_manure_fields[{op_id}/{pid}]",
            low=0., exclusive_low=True,
        ):
            _require_fixed_parameter(row, "weight", f"afo_manure_fields[{op_id}/{pid}]",
                                     exclusive_low=True)
    if fields["afo_id"].isin(set(operations.loc[operations.allocation == "sampled", "afo_id"])).any():
        raise ValueError("Sampled operations must not also specify explicit manure fields")
    for op_id in operations.loc[operations.allocation == "explicit", "afo_id"]:
        op_fields = fields.loc[fields["afo_id"].eq(op_id)]
        if op_fields.empty:
            raise ValueError(f"Explicit operation {op_id} has no manure-receiving fields")
        # Custom weights are an all-or-none choice for each mass-based AFO.
        # Reject incomplete assignments before any Monte Carlo workers start.
        if method == "mass_based" and "weight" in op_fields:
            has_weight = op_fields["weight"].notna()
            if has_weight.any() and not has_weight.all():
                raise ValueError(
                    f"afo_manure_fields[{op_id}]: all explicit receiving fields "
                    "must provide a positive weight if any field has a weight"
                )
    prepared_increments = []
    prepared_management = []
    if method == "concentration_increment":
        increments["land_cover"] = increments["land_cover"].map(normalize_plet_land_cover)
        increments["pollutant"] = increments["pollutant"].astype(str).str.upper().str.strip()
        if increments.duplicated(["land_cover", "pollutant"]).any():
            raise ValueError("Duplicate manure concentration increments by land_cover/pollutant")
        if not set(increments["land_cover"]).issubset({"cropland", "pastureland"}):
            raise ValueError("Manure concentration increments apply only to cropland/pastureland")
        if not set(increments["pollutant"]).issubset(set(map(str.upper, pollutants))):
            raise ValueError("Manure concentration increments reference unknown pollutants")
        # PLET land cover can vary between realizations. Before simulation,
        # require coverage for both possible agricultural receiver classes and
        # every active pollutant with a modeled manure concentration increment.
        incremental_pollutants = {str(pol).upper() for pol in pollutants} & {"TN", "TP", "BOD"}
        required_pairs = {(cover, pol) for cover in ("cropland", "pastureland")
                          for pol in incremental_pollutants}
        present_pairs = set(zip(increments["land_cover"], increments["pollutant"]))
        missing_pairs = sorted(required_pairs - present_pairs)
        if missing_pairs:
            raise ValueError(
                "afo_manure_concentration_increments is missing required "
                f"land_cover/pollutant combinations: {missing_pairs}"
            )
        for index, row in increments.iterrows():
            try:
                if is_nonblank(row.get("unit")) and is_nonblank(row.get("units")):
                    # Compare scales even for zero increments, where converting
                    # the observed value would conceal conflicting labels.
                    scales = [convert_statistics({"value": 1.}, row[key], expected_kind="concentration")
                              for key in ("unit", "units")]
                    if scales[0] != scales[1]:
                        raise ValueError("Conflicting unit and units for manure concentration")
                stats = stats_from_row(row, {"land_cover", "pollutant"}, expected_kind="concentration")
            except ValueError as exc:
                raise ValueError(f"afo_manure_concentration_increments row {index}: {exc}") from exc
            if not stats:
                raise ValueError("Each manure concentration increment needs a value or distribution")
            validate_stats_rows(
                pd.DataFrame([{"parameter": "increment", **stats}]),
                f"afo_manure_concentration_increments row {index}",
            )
            for name, value in stats.items():
                if name != "sd":
                    _finite(value, f"afo_manure_concentration_increments.{name}")
            prepared_increments.append({"land_cover": row["land_cover"],
                                        "pollutant": row["pollutant"],
                                        "statistics": stats})
    else:
        excretion_factors = reference_excretion_factors(excretion_factors_path)
        if management["afo_id"].astype(str).duplicated().any() or set(management["afo_id"].astype(str)) != op_ids:
            raise ValueError("afo_manure_management requires exactly one row per operation")
        # APLE-specific coefficients are not interchangeable with annual
        # export fractions. Fail rather than silently ignoring old inputs.
        deprecated = (
            "f_n", "alpha_n", "wep_fraction", "solids_pct", "season",
            "incorporated_fraction",
        )
        for _, row in management.iterrows():
            rec = row.to_dict()
            op_id = str(row["afo_id"])
            old = [name for name in deprecated if any(
                (column == name or column.startswith(name + "_")) and pd.notna(value)
                for column, value in row.items()
            )]
            if old:
                raise ValueError(
                    f"afo_manure_management[{op_id}] uses obsolete APLE parameters {old}; "
                    "replace with tn_surface_export_fraction and tp_surface_export_fraction "
                    "(do not convert coefficients mechanically)"
                )
            for name in ("tn_surface_export_fraction", "tp_surface_export_fraction"):
                _prepare_named(
                    rec, row, name, f"afo_manure_management[{op_id}]",
                    required=True, low=0., high=1.,
                )
            for name in ("collection_fraction", "export_fraction",
                         "n_retention_fraction", "p_retention_fraction"):
                _prepare_named(
                    rec, row, name, f"afo_manure_management[{op_id}]",
                    low=0., high=1.,
                )
            prepared_management.append(rec)
        for rec, (_, row) in zip(prepared_animals, animals.iterrows()):
            species = _animal_species(row["species"])
            unsupported = [
                column for column in animals.columns
                if any(column == name or column.startswith(name + "_")
                       for name in ("manure_kg_head_day", "tn_kg_head_day", "tp_kg_head_day",
                                    "manure_kg_1000kg_day"))
                and pd.notna(row[column])
            ]
            if unsupported:
                raise ValueError(
                    f"afo_animals contains unsupported excretion inputs {unsupported}; "
                    f"supported parameters are {', '.join(_EXCRETION_PARAMETERS)}"
                )
            for parameter in _EXCRETION_PARAMETERS:
                stats = _prepare_named(
                    rec, row, parameter, f"afo_animals[{row['afo_id']}/{species}]",
                    low=0., exclusive_low=(parameter == "representative_mass_kg"),
                    as_statistics=True,
                )
                if not stats and parameter not in excretion_factors.get(species, {}):
                    raise ValueError(
                        f"afo_animals[{row['afo_id']}/{species}] requires {parameter}; "
                        "supply an animal-row override or a species row in the excretion CSV"
                    )
        validate_excretion_groups({"animals": prepared_animals, "excretion_factors": excretion_factors})
    eligible_by_pid = {}
    hydrology_by_pid = {}
    if method == "mass_based" and mode == "statistical":
        for _, row in eligibility.iterrows():
            pid = _integer_pid(row["pid"], "afo_field_eligibility.pid")
            if pid not in area_by_pid or pid in eligible_by_pid:
                raise ValueError(f"Unknown/duplicate AFO eligibility pid {pid}")
            if float(row["eligible"]) not in (0., 1.):
                raise ValueError("AFO eligibility must be 0 or 1")
            eligible_by_pid[pid] = bool(float(row["eligible"]))
        # Inheritance: parcel-specific -> HUC -> NULL-pid domain default.
        mapping = {}
        if parcel_path is not None:
            with closing(sqlite3.connect(Path(parcel_path).resolve().as_uri() + "?mode=ro", uri=True)) as con:
                names = {x[0] for x in con.execute("SELECT name FROM sqlite_master")}
                if "parcel_huc12" in names:
                    raise ValueError("Replace obsolete parcel_huc12 with parcel_huc using huc_id identifiers")
                if "parcel_huc" in names:
                    cols = {info[1] for info in con.execute("PRAGMA table_info(parcel_huc)")}
                    if not {"pid", "huc_id"}.issubset(cols):
                        raise ValueError("parcel_huc requires pid and huc_id columns")
                    for pid, huc in con.execute("SELECT pid,huc_id FROM parcel_huc"):
                        key = _integer_pid(pid, "parcel_huc.pid")
                        if key in mapping:
                            raise ValueError(f"Duplicate parcel_huc pid {key}")
                        mapping[key] = normalize_huc_id(huc)
        if "huc12" in hydrology.columns:
            raise ValueError("afo_hydrology requires huc_id rather than obsolete huc12")
        # The legacy runoff override has been removed. Reject even a NULL
        # column to prevent silently retaining an obsolete GeoPackage schema.
        unsupported = [column for column in hydrology.columns
                       if column == "feedlot_runoff_mm" or column.startswith("feedlot_runoff_mm_")]
        if unsupported:
            raise ValueError(
                "afo_hydrology no longer accepts feedlot_runoff_mm; remove "
                f"obsolete column(s) {unsupported}. Feedlot runoff is derived "
                "from annual_precip_mm with the PLET curve-number method."
            )
        by_pid, by_huc, default = {}, {}, None
        for _, row in hydrology.iterrows():
            rec = row.to_dict()
            pid_value = rec.get("pid")
            huc_value = rec.get("huc_id")
            has_pid = pid_value is not None and not pd.isna(pid_value)
            has_huc = huc_value is not None and not pd.isna(huc_value)
            if has_pid and has_huc:
                raise ValueError("afo_hydrology row cannot specify both pid and huc_id")
            if has_pid:
                pid = _integer_pid(pid_value, "afo_hydrology.pid")
                if pid not in area_by_pid or pid in by_pid:
                    raise ValueError(f"Unknown/duplicate AFO hydrology pid {pid}")
                by_pid[pid] = rec
            elif has_huc:
                key = normalize_huc_id(huc_value)
                if key in by_huc:
                    raise ValueError(f"Duplicate AFO hydrology huc_id {key}")
                by_huc[key] = rec
            else:
                if default is not None:
                    raise ValueError("Duplicate default AFO hydrology row")
                default = rec
            for name in ("annual_runoff_mm", "annual_precip_mm"):
                _prepare_named(
                    rec, row, name, f"afo_hydrology row {row.name}", low=0.,
                )
            _prepare_named(
                rec, row, "rain_days", f"afo_hydrology row {row.name}", low=1., high=366.,
            )
        for pid in area_by_pid:
            rec = by_pid.get(pid) or by_huc.get(mapping.get(pid, "")) or default
            if rec is not None:
                hydrology_by_pid[pid] = rec
        active_hosts = {str(op["pid"]) for op in operations.to_dict("records")}
        # Constant-export mode needs no receiving-field hydrology. Direct
        # feedlot loading only needs precipitation at operation hosts.
        required_pids = active_hosts | ({pid for pid, yes in eligible_by_pid.items() if yes} if runoff_adjusted_export else set())
        for pid in required_pids:
            if pid not in hydrology_by_pid:
                raise ValueError(f"Missing statistical AFO hydrology for pid {pid}")
            row = hydrology_by_pid[pid]
            required = ["annual_runoff_mm"] if runoff_adjusted_export and eligible_by_pid.get(pid) else []
            if pid in active_hosts:
                required.append("annual_precip_mm")
            for name in required:
                if name not in row:
                    raise ValueError(f"Statistical AFO pid {pid} missing {name} or distribution")
        # Eligibility and feedlot footprints are fixed in statistical mode,
        # so the number of usable receiving parcels is known before sampling.
        available_receivers = sum(
            1 for pid, permitted in eligible_by_pid.items()
            if permitted and area_by_pid[pid] - host_area.get(pid, 0.) > 1e-12
        )
        if available_receivers == 0:
            raise ValueError("Statistical AFO requires at least one eligible field with positive available area")
        for _, op in operations.loc[operations.allocation == "sampled"].iterrows():
            validate_named_parameter_stats(
                op, "n_fields", f"afo_operations[{op['afo_id']}]",
                required=True, low=1., high=float(available_receivers),
            )
    return {"operations": prepared_operations, "animals": prepared_animals,
            "excretion_factors": excretion_factors,
            "fields": fields.to_dict("records"),
            "manure_concentration_increments": prepared_increments,
            "management": prepared_management,
            "feedlot_manure_effects": prepared_recovery,
            "eligible": eligible_by_pid, "hydrology": hydrology_by_pid,
            "surface_pathway": surface_pathway, "method": method, "mode": mode,
            "runoff_adjusted_export": runoff_adjusted_export,
            "reference_runoff_mm": reference_runoff_mm,
            "geometry": {str(r.pid): r.geometry for r in parcels.itertuples()},
            "area_ha": area_by_pid}
