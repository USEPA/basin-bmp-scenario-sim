"""Read a physical strategy's parcel domain from a GeoPackage.

Attribute-only ingestion uses SQLite from the standard library. Geometry
measurement is optional and imports GIS libraries only when requested.
"""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

from basin_bmp_sim.common.validation import fields, integer, list_value, text
from basin_bmp_sim.domain.landscape import normalize_landscape_id
from basin_bmp_sim.domain.parcel_graph import pid_sort_key


def parcel_source_path(config: dict, base: Path) -> Path | None:
    """Resolve the explicitly declared source relative to its strategy file.

    Parameters
    ----------
    config : dict
        Physical strategy configuration with parcel/feature choices, practices,
        design/cost assumptions, selection policy, and stopping controls; paths
        are resolved relative to the supplied base when external assets are
        allowed.
    base : Path
        Base directory used to resolve relative input paths.

    Returns
    -------
    pathlib.Path or None
        Existing GeoPackage path for an external physical parcel source, or
        ``None`` when parcels are supplied inline.
    """
    if not isinstance(config, dict):
        raise ValueError("Standalone strategy must be a mapping")
    if "parcel_source" not in config:
        return None
    if "parcels" in config:
        raise ValueError("Specify exactly one of parcels or parcel_source")
    source = fields(config["parcel_source"], {"path"},
                    {"parcel_table", "geometry_crs", "eligibility_table", "default_eligible_cps",
                     "weight_table", "downstream_table", "domain_path"}, "parcel_source")
    if ("eligibility_table" in source) == ("default_eligible_cps" in source):
        raise ValueError("parcel_source requires exactly one of eligibility_table or default_eligible_cps")
    path = (base / Path(text(source["path"], "parcel_source.path")).expanduser()).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".gpkg":
        raise ValueError("parcel_source.path must be a GeoPackage file (.gpkg)")
    domain_source_path(config, base)
    return path


def domain_source_path(config, base):
    """Resolve the optional domain boundary declared by the parcel source.

    Parameters
    ----------
    config : dict
        Physical strategy configuration with parcel/feature choices, practices,
        design/cost assumptions, selection policy, and stopping controls; paths
        are resolved relative to the supplied base when external assets are
        allowed.
    base : pathlib.Path
        Base directory used to resolve relative input paths.

    Returns
    -------
    pathlib.Path or None
        Resolved clipping-domain path, or ``None`` when absent.
    """
    source = config.get("parcel_source", {})
    if "domain_path" not in source:
        return None
    if "geometry_crs" in source or "downstream_table" not in source:
        raise ValueError("domain_path sets the analysis CRS and requires downstream_table; omit geometry_crs")
    path = (base / text(source["domain_path"], "domain_path")).resolve(strict=True)
    if not path.is_file() or path.suffix.lower() != ".gpkg":
        raise ValueError("domain_path must be a GeoPackage file")
    return path


def _quote(name):
    """Quote an SQLite identifier, escaping embedded double quotes.

    Parameters
    ----------
    name : str
        SQLite table or column identifier, which may contain embedded double
        quotes.

    Returns
    -------
    str
        SQLite-safe double-quoted identifier.
    """
    return '"' + name.replace('"', '""') + '"'


def _table_rows(conn, table, columns):
    """Select only named attributes; do not load geometry blobs or scientific fields.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open SQLite connection used to read the source tables.
    table : str
        Existing SQLite table name; it is safely quoted as an identifier, not
        treated as SQL text.
    columns : sequence of str
        Required attribute columns to project, in the order expected in each
        returned row tuple.

    Returns
    -------
    tuple of list
        Selected attribute row tuples and the complete SQLite ``PRAGMA
        table_info`` rows, respectively, for the requested table.
    """
    table = text(table, "GeoPackage table name")
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
        raise ValueError(f"GeoPackage table not found: {table}")
    info = conn.execute(f"PRAGMA table_info({_quote(table)})").fetchall()
    missing = set(columns) - {row[1] for row in info}
    if missing:
        raise ValueError(f"GeoPackage table {table}: missing columns {sorted(missing)}")
    return conn.execute(f"SELECT {', '.join(map(_quote, columns))} FROM {_quote(table)}").fetchall(), info


def resolve_parcel_source(config: dict, base: Path) -> dict:
    """Return an ordinary inline strategy with canonical, PID-sorted parcels.

    No database modifications, inferred eligibility, or pollutant data loading.
    Optional domain clipping uses the same metric geometry operations as the annual evaluator. The CLI handles source fingerprints and output protection.

    Parameters
    ----------
    config : dict
        Physical strategy configuration with parcel/feature choices, practices,
        design/cost assumptions, selection policy, and stopping controls; paths
        are resolved relative to the supplied base when external assets are
        allowed.
    base : Path
        Base directory used to resolve relative input paths.

    Returns
    -------
    dict
        An ordinary inline strategy with canonical, PID-sorted parcels.
    """
    path = parcel_source_path(config, base)
    if path is None:
        return config
    source = config["parcel_source"]
    layer = source.get("parcel_table", "parcels")
    domain_path = domain_source_path(config, base)
    measure = "geometry_crs" in source or domain_path is not None
    columns = ("pid",) if measure else ("pid", "area_ha", "perim_m")
    parcels = {}
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as conn:
            conn.execute("BEGIN")
            _table_rows(conn, "gpkg_contents", ("table_name", "data_type"))
            rows, info = _table_rows(conn, layer, columns)
            for row in rows:
                pid = normalize_landscape_id(row[0])
                if pid in parcels:
                    raise ValueError(f"Duplicate parcel ID {pid}")
                parcels[pid] = {"pid": pid, "weight": 1.0, "eligible_cps": []}
                if not measure:
                    parcels[pid].update(area_ha=row[1], perim_m=row[2])
            if not parcels:
                raise ValueError("GeoPackage parcel table must not be empty")

            def known(raw, table):
                """Normalize a source parcel ID and reject references outside the source universe.

                Parameters
                ----------
                raw : str or int
                    Parcel reference found in an eligibility, weighting, or downstream
                    table.
                table : str
                    Source table label included when the reference is outside the parcel
                    universe.

                Returns
                -------
                str
                    Normalized parcel ID that belongs to the source universe.
                """
                pid = normalize_landscape_id(raw)
                if pid not in parcels:
                    raise ValueError(f"{table}: unknown parcel pid {pid}")
                return pid

            if "default_eligible_cps" in source:
                codes = list_value(source["default_eligible_cps"], "default_eligible_cps")
                for row in parcels.values():
                    row["eligible_cps"] = list(codes)
            else:
                table = source["eligibility_table"]
                pairs = set()
                for raw_pid, cps in _table_rows(conn, table, ("pid", "cps"))[0]:
                    pid = known(raw_pid, table)
                    cps = integer(cps, "eligibility cps", 1)
                    if (pid, cps) in pairs:
                        raise ValueError(f"{table}: duplicate eligibility pair {pid}, {cps}")
                    pairs.add((pid, cps))
                    parcels[pid]["eligible_cps"].append(cps)
                for row in parcels.values():
                    row["eligible_cps"].sort()
            if "weight_table" in source:
                table = source["weight_table"]
                seen = set()
                for raw_pid, weight in _table_rows(conn, table, ("pid", "value"))[0]:
                    pid = known(raw_pid, table)
                    if pid in seen:
                        raise ValueError(f"{table}: duplicate weight for {pid}")
                    seen.add(pid)
                    parcels[pid]["weight"] = weight
                if seen != parcels.keys():
                    raise ValueError(f"{table}: requires one weight per parcel")
            if "downstream_table" in source:
                table = source["downstream_table"]
                seen = set()
                for row in parcels.values():
                    row["downstream_pid"] = None
                for raw_pid, raw_down in _table_rows(conn, table, ("pid", "pid_down"))[0]:
                    pid = known(raw_pid, table)
                    if pid in seen:
                        raise ValueError(f"{table}: duplicate downstream link for {pid}")
                    seen.add(pid)
                    parcels[pid]["downstream_pid"] = None if raw_down is None else known(raw_down, table)
            if domain_path is not None:
                from basin_bmp_sim.config.parcel_geometry import clipped_parcel_dimensions
                dimensions = clipped_parcel_dimensions(path, layer, domain_path, set(parcels))
                parcels = {pid: row for pid, row in parcels.items() if pid in dimensions}
                for pid, row in parcels.items():
                    row["area_ha"], row["perim_m"] = dimensions[pid]
                    if row["downstream_pid"] not in parcels:
                        row["downstream_pid"] = None
            elif measure:
                from basin_bmp_sim.config.parcel_geometry import projected_parcel_dimensions
                # OGR exposes a sole INTEGER PRIMARY KEY as the feature ID.
                primary_key = [(name, declared_type.upper(), position)
                               for _, name, declared_type, _, _, position in info if position]
                dimensions = projected_parcel_dimensions(
                    path, layer, text(source["geometry_crs"], "geometry_crs"),
                    pid_is_fid=(primary_key == [("pid", "INTEGER", 1)]),
                )
                if dimensions.keys() != parcels.keys():
                    raise ValueError("Geometry and attribute parcel IDs do not match")
                for pid, (area, perimeter) in dimensions.items():
                    parcels[pid].update(area_ha=area, perim_m=perimeter)
    except sqlite3.Error as exc:
        raise ValueError(f"Cannot read GeoPackage {path}: {exc}") from exc
    return {**{key: val for key, val in config.items() if key != "parcel_source"},
            **({"complete_landscape": True} if domain_path is not None else {}),
            "parcels": [parcels[pid] for pid in sorted(parcels, key=pid_sort_key)]}
