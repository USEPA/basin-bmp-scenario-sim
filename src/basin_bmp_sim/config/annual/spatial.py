"""Load annual model geometry, parcel connectivity and outlet locations."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd

from basin_bmp_sim.common.columns import COL_OID, COL_PID, COL_PID_DOWN
from basin_bmp_sim.common.io import MissingInputTableError, read_geodataframe
from basin_bmp_sim.config.parcel_geometry import (
    prepare_parcel_geometry, read_domain, read_parcel_layer, reproject_geometry,
)
from basin_bmp_sim.common.parameter_bounds import (
    POSITIVE_DOMAIN,
    validate_numeric_columns_in_domain,
)
from basin_bmp_sim.config.annual.geopackage_schema import (
    GPKG_OUTLETS_LAYER, GPKG_PARCELS_LAYER, GPKG_PARCEL_DOWN_TABLE, GPKG_PARCEL_OUTLETS_TABLE,
)
from basin_bmp_sim.config.annual.tables import _normalize_identifier_columns, _read_gpkg_input_table
from basin_bmp_sim.config.keys import CFG_DOMAIN, CFG_OUTLETS, CFG_PARCELS, ci_get
from basin_bmp_sim.domain.parcel_graph import validate_acyclic_downstream_map
from basin_bmp_sim.common.table_normalization import require_columns, validate_unique_rows


def _load_domain(cfg: Dict[str, Any], logger: Any) -> gpd.GeoDataFrame:
    """Load and normalize the model domain boundary.

    Parameters
    ----------
    cfg : dict[str, Any]
        Configuration mapping.
    logger : Any
        Logger used for progress reporting.

    Returns
    -------
    geopandas.GeoDataFrame
        Domain boundary in a projected CRS with lowercase columns.
    """
    raw_domain = ci_get(cfg, CFG_DOMAIN)
    if raw_domain is None:
        raise ValueError("domain is required")
    domain_path = Path(raw_domain)
    if not domain_path.exists():
        raise FileNotFoundError(f"Domain not found: {domain_path}")
    return read_domain(domain_path, logger)


def _load_parcels(cfg: Dict[str, Any], domain: gpd.GeoDataFrame, logger: Any) -> gpd.GeoDataFrame:
    """Load the spatial ``parcels`` layer from the consolidated parcel GeoPackage.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    domain : gpd.GeoDataFrame
        Modeled domain boundary or prepared domain used to restrict spatial
        inputs.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    geopandas.GeoDataFrame
        Modeled parcel geometries clipped to the domain, with canonical PIDs,
        metric dimensions, and the complete source PID universe retained in
        attributes.
    """
    raw_parcels = ci_get(cfg, CFG_PARCELS)
    if raw_parcels is None:
        raise ValueError("parcels is required and must point to the consolidated parcels GeoPackage")
    parcels_path = Path(raw_parcels)
    if not parcels_path.exists():
        raise FileNotFoundError(f"Parcels GeoPackage not found: {parcels_path}")
    parcels = read_parcel_layer(parcels_path, GPKG_PARCELS_LAYER, reader=read_geodataframe)
    parcels = _normalize_identifier_columns(parcels, [COL_PID], CFG_PARCELS)
    if parcels[COL_PID].duplicated().any():
        dup_pids = sorted(parcels.loc[parcels[COL_PID].duplicated(), COL_PID].unique().tolist())
        raise ValueError(f"Parcel IDs must be unique in the source parcels layer; duplicates found: {dup_pids}")
    source_pid_universe = set(parcels[COL_PID].tolist())
    parcels = prepare_parcel_geometry(parcels, domain)
    parcels = parcels.rename(columns={c: c.lower() for c in parcels.columns})
    if parcels.empty:
        raise ValueError("No parcels remain after clipping to the domain")
    parcels = _normalize_identifier_columns(parcels, [COL_PID], CFG_PARCELS)
    if parcels[COL_PID].duplicated().any():
        dup_pids = sorted(parcels.loc[parcels[COL_PID].duplicated(), COL_PID].unique().tolist())
        raise ValueError(f"Parcel IDs must be unique after clipping; duplicates found: {dup_pids}")
    if parcels.geometry.isna().any() or parcels.geometry.is_empty.any():
        raise ValueError("Parcels contain null or empty geometry after clipping")
    if (~parcels.geometry.is_valid).any():
        raise ValueError("Parcels contain invalid geometry after clipping")
    validate_numeric_columns_in_domain(
        parcels, ["area_m2", "area_ha", "perim_m"], POSITIVE_DOMAIN, CFG_PARCELS
    )
    parcels.attrs["source_pid_universe"] = sorted(source_pid_universe)
    return parcels


def _load_parcel_graph(cfg: Dict[str, Any], logger: Any) -> pd.DataFrame:
    """Load required ``parcel_down(pid,pid_down)``; no legacy fallback.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    pandas.DataFrame
        Required source ``pid``/``pid_down`` links with integer identity
        normalization; parcels without an outgoing row are treated as terminal
        during graph preparation.
    """
    package = ci_get(cfg, CFG_PARCELS)
    try:
        return _read_gpkg_input_table(
            package,
            GPKG_PARCEL_DOWN_TABLE,
            [COL_PID, COL_PID_DOWN],
            GPKG_PARCEL_DOWN_TABLE,
            logger,
        )
    except MissingInputTableError as exc:
        raise ValueError(
            f"Required 'parcel_down(pid,pid_down)' table missing from {package}. "
            "Legacy parcel_up is not supported. Regenerate the drainage table "
            "using utils/create_parcel_down.py, or migrate the GeoPackage. "
            "An empty parcel_down table is valid when all parcels are outlets."
        ) from exc


def _build_parcel_down_map(
    downstream_rows: pd.DataFrame,
    parcel_ids: Sequence[str],
    source_parcel_ids: Optional[Sequence[str]] = None,
    logger: Any = None,
) -> Dict[str, Optional[str]]:
    """Validate one immediate downstream PID per source, filtering clipped edges.

    The GeoPackage stores ``source pid -> pid_down``. The model derives the
    reverse immediate-upstream adjacency in memory for wetland catchments.
    Unmodeled-domain links are filtered only *after* all source IDs have been
    checked, so missing/typo IDs do not masquerade as domain clipping.

    Parameters
    ----------
    downstream_rows : pd.DataFrame
        Immediate downstream relationships with ``pid`` and ``pid_down``
        columns.
    parcel_ids : Sequence[str]
        Parcel identifiers in the order used by the corresponding arrays.
    source_parcel_ids : Optional[Sequence[str]]
        Complete source parcel identifiers before domain clipping.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    dict of str to str or None
        Immediate downstream destination for every modeled parcel, with links
        outside the clipped domain represented as terminal ``None``.
    """
    ordered_pids = [str(pid).strip() for pid in parcel_ids]
    modeled = set(ordered_pids)
    source = ({str(pid).strip() for pid in source_parcel_ids}
              if source_parcel_ids is not None else modeled)
    downstream: Dict[str, Optional[str]] = {pid: None for pid in ordered_pids}
    source_to_target: dict[str,str] = {}
    unknown: set[str] = set()
    clipped_edges = 0

    def normalize_pid(value: Any) -> str:
        """Normalize a downstream-link identifier without treating null as a parcel.

        Parameters
        ----------
        value : str, int, float or None
            Downstream-link identifier, including null/blank terminal sentinels.

        Returns
        -------
        str
            Canonical textual parcel key; nulls and blank labels are represented by
            an empty string for terminal-link handling.
        """
        if pd.isna(value):
            return ""
        text = str(value).strip()
        if isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
            text = str(int(value))
        return text

    for row_idx, row in downstream_rows.iterrows():
        pid = normalize_pid(row[COL_PID])
        pid_down = normalize_pid(row[COL_PID_DOWN])
        if not pid or not pid_down:
            raise ValueError(f"parcel_down row {row_idx} requires nonblank pid and pid_down")
        if (pid == '*' or pid_down == '*' or ',' in pid or ',' in pid_down):
            raise ValueError("parcel_down requires a single integer pid_down per row; "
                             "wildcards and comma-separated values are invalid")
        if pid == pid_down:
            raise ValueError(f"parcel_down contains a self-link / directed cycle: {pid} -> {pid}")
        if pid not in source:
            unknown.add(pid)
        if pid_down not in source:
            unknown.add(pid_down)
        if pid in source_to_target:
            raise ValueError(f"parcel_down contains more than one downstream "
                             f"relationship for pid {pid}")
        source_to_target[pid] = pid_down
        if pid in modeled and pid_down in modeled:
            downstream[pid] = pid_down
        else:
            clipped_edges += 1
    if unknown:
        raise ValueError("parcel_down references parcel IDs absent from source "
                         f"parcels: {sorted(unknown)[:10]}")
    if clipped_edges and logger is not None:
        logger.verbose(f"Filtered {clipped_edges} parcel_down link(s) outside modeled domain")

    validate_acyclic_downstream_map(downstream)
    return downstream


def _validate_parcel_outlet_topology(
    parcel_down_map: Mapping[str, Optional[str]],
    parcel_out_map: Mapping[str, Sequence[str]],
) -> None:
    """Check complete downstream outlet membership for the representative graph.

    If p drains immediately to q, every modeled outlet downstream of q must
    also receive p's load. Extra outlets for p are valid (nested gauges).
    Parcels with no downstream neighbor may have any outlet membership.
    The check uses the post-domain-clipping mappings, not source-wide edges.

    Parameters
    ----------
    parcel_down_map : Mapping[str, Optional[str]]
        Immediate downstream parcel ID for each parcel, with ``None`` for a
        terminal parcel.
    parcel_out_map : Mapping[str, Sequence[str]]
        Configured outlet memberships for each parcel.
    """
    violations: List[str] = []
    for pid, downstream_pid in parcel_down_map.items():
        if downstream_pid is None:
            continue
        source_outlets = set(map(str, parcel_out_map.get(str(pid), ())))
        downstream_outlets = set(map(str, parcel_out_map.get(str(downstream_pid), ())))
        missing = sorted(downstream_outlets - source_outlets)
        if missing:
            violations.append(
                f'pid={pid} -> pid_down={downstream_pid}: missing downstream outlet(s) {missing}'
            )
    if violations:
        raise ValueError(
            'parcel_outlets is inconsistent with parcel_down: each upstream '
            'parcel must list every modeled outlet associated with its '
            'immediate downstream parcel. Example violation(s): '
            + '; '.join(violations[:10])
        )


def _load_parcel_outlets(cfg: Dict[str, Any], logger: Any) -> pd.DataFrame:
    """Load normalized parcel-to-outlet edges from ``parcels.gpkg``.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    pandas.DataFrame
        Source parcel-to-outlet relationships with canonical integer PIDs and
        textual outlet IDs.
    """
    return _read_gpkg_input_table(
        ci_get(cfg, CFG_PARCELS),
        GPKG_PARCEL_OUTLETS_TABLE,
        [COL_PID, COL_OID],
        GPKG_PARCEL_OUTLETS_TABLE,
        logger,
    )


def build_parcel_outlet_map(
    parcel_outlets: pd.DataFrame,
    parcel_ids: Sequence[int],
    source_parcel_ids: Sequence[int],
    parcel_down_map: Mapping[str, Optional[str]],
    logger: Any,
) -> Dict[str, List[str]]:
    """Validate source relationships and return outlet IDs for each modeled parcel.

    Parameters
    ----------
    parcel_outlets : pd.DataFrame
        Parcel-to-outlet relationship rows with ``pid`` and ``oid`` columns.
    parcel_ids : Sequence[int]
        Parcel identifiers in the order used by the corresponding arrays.
    source_parcel_ids : Sequence[int]
        Complete source parcel identifiers before domain clipping.
    parcel_down_map : Mapping[str, Optional[str]]
        Immediate downstream parcel ID for each parcel, with ``None`` for a
        terminal parcel.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    dict of str to list of str
        Validated outlet memberships for each modeled parcel, consistent with
        the modeled downstream graph.
    """
    out = parcel_outlets.copy()
    out[COL_PID] = out[COL_PID].astype("int64")
    out[COL_OID] = out[COL_OID].astype(str).str.strip()
    validate_unique_rows(out, [COL_PID, COL_OID], GPKG_PARCEL_OUTLETS_TABLE)
    unknown_out_pids = sorted(set(out[COL_PID]) - set(source_parcel_ids))
    if unknown_out_pids:
        raise ValueError(
            "parcel_outlets references parcel IDs not found in the source parcels layer: "
            f"{unknown_out_pids[:10]}"
        )
    clipped_out_rows = ~out[COL_PID].isin(parcel_ids)
    if clipped_out_rows.any():
        logger.verbose(
            f"Filtered {int(clipped_out_rows.sum())} parcel_outlets relationship(s) for parcels outside the modeled domain"
        )
        out = out.loc[~clipped_out_rows].copy()
    parcel_out_map: Dict[str, List[str]] = {str(pid): [] for pid in parcel_ids}
    for row in out.itertuples(index=False):
        pid = str(int(getattr(row, COL_PID)))
        oid = str(getattr(row, COL_OID))
        parcel_out_map[pid].append(oid)

    _validate_parcel_outlet_topology(parcel_down_map, parcel_out_map)
    return parcel_out_map


def _load_outlet_loc(cfg: Dict[str, Any], domain: gpd.GeoDataFrame, logger: Any) -> gpd.GeoDataFrame:
    """Load the spatial ``outlets`` layer from the consolidated outlet GeoPackage.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    domain : gpd.GeoDataFrame
        Modeled domain boundary or prepared domain used to restrict spatial
        inputs.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    geopandas.GeoDataFrame
        Outlet point geometries and attributes reprojected to the domain CRS,
        with normalized outlet identifiers.
    """
    raw_outlets = ci_get(cfg, CFG_OUTLETS)
    if raw_outlets is None:
        raise ValueError("outlets is required and must point to the consolidated outlets GeoPackage")
    outlet_path = Path(raw_outlets)
    if not outlet_path.exists():
        raise FileNotFoundError(f"Outlets GeoPackage not found: {outlet_path}")
    try:
        outlet_loc = reproject_geometry(read_geodataframe(outlet_path, layer=GPKG_OUTLETS_LAYER), domain.crs)
    except Exception as exc:
        raise ValueError(
            f"Outlets GeoPackage must contain spatial layer '{GPKG_OUTLETS_LAYER}': {outlet_path}"
        ) from exc
    outlet_loc = outlet_loc.rename(columns={c: c.lower() for c in outlet_loc.columns})
    require_columns(outlet_loc, [COL_OID], CFG_OUTLETS, logger)
    outlet_loc = _normalize_identifier_columns(outlet_loc, [COL_OID], CFG_OUTLETS)
    validate_unique_rows(outlet_loc, [COL_OID], CFG_OUTLETS)
    if outlet_loc.geometry.isna().any() or outlet_loc.geometry.is_empty.any():
        raise ValueError("Outlets contain null or empty geometry")
    if (~outlet_loc.geometry.is_valid).any():
        raise ValueError("Outlets contain invalid geometry")
    non_points = ~outlet_loc.geometry.geom_type.isin(["Point", "MultiPoint"])
    if non_points.any():
        raise ValueError("Outlets layer must contain point geometry")
    return outlet_loc.reset_index(drop=True)
