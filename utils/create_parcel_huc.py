"""Write dominant parcel_huc assignments using local polygons at any HUC level."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from basin_bmp_sim.config.annual.scopes import assign_parcels_to_hucs


PARCEL_LAYER = "parcels"


def _read_parcels(path: Path, layer: str) -> gpd.GeoDataFrame:
    """Read schema-v3 parcel IDs and validate their geometries and CRS.

    Parameters
    ----------
    path : Path
        Parcel GeoPackage whose feature IDs and polygon geometry are
        required.
    layer : str
        Layer or table name selected within the input GeoPackage.

    Returns
    -------
    geopandas.GeoDataFrame
        Validated parcel geometries and recovered stable identifiers.
    """
    parcels = gpd.read_file(path, layer=layer, fid_as_index=True, engine="pyogrio")
    if parcels.empty:
        raise ValueError(f"Parcel layer {layer!r} is empty")
    if parcels.crs is None:
        raise ValueError("Parcel layer must declare a CRS")
    if parcels.geometry.isna().any() or parcels.geometry.is_empty.any():
        raise ValueError("Parcel layer contains null or empty geometry")
    if (~parcels.geometry.is_valid).any():
        raise ValueError("Parcel layer contains invalid geometry")

    # Schema-v3 uses pid itself as the GeoPackage INTEGER PRIMARY KEY. OGR
    # exposes that key as the feature ID, so fid_as_index=True recovers it.
    pids = pd.to_numeric(pd.Index(parcels.index), errors="raise")
    if not np.all(np.isfinite(pids)) or not np.all(np.equal(pids, np.floor(pids))):
        raise ValueError("Parcel feature IDs must be finite integers (schema-v3 pid)")
    parcels = parcels.copy()
    parcels["pid"] = pids.astype("int64")
    if parcels["pid"].duplicated().any():
        raise ValueError("Parcel pid values must be unique")
    return parcels[["pid", "geometry"]]



def write_parcel_huc(parcel_path: Path, assignments: pd.DataFrame) -> None:
    """Replace only the registered parcel_huc relationship table.

    Parameters
    ----------
    parcel_path : Path
        Input parcel GeoPackage path.
    assignments : pd.DataFrame
        Parcel-to-watershed relationships, with pid, watershed identifier
        and area_fraction columns.

    Raises
    ------
    sqlite3.Error
        If the relationship rows, registration or transaction cannot be written.
        Existing assignments are preserved when the transaction fails.

    Notes
    -----
    Replacement and GeoPackage registration share one explicit SQLite
    transaction. Any insert or registration error restores the previous
    relationship table and its metadata.
    """
    with sqlite3.connect(parcel_path) as con:
        # SQLite starts implicit transactions on DML, not DROP/CREATE.
        # Include the schema replacement so failed inserts restore old data.
        con.execute("BEGIN IMMEDIATE")
        con.execute("DROP TABLE IF EXISTS parcel_huc")
        con.execute(
            """CREATE TABLE parcel_huc (
                id INTEGER PRIMARY KEY,
                pid INTEGER NOT NULL UNIQUE,
                huc_id TEXT NOT NULL,
                area_fraction REAL NOT NULL CHECK(area_fraction>=0 AND area_fraction<=1),
                FOREIGN KEY(pid) REFERENCES parcels(pid)
            )"""
        )
        con.executemany(
            "INSERT INTO parcel_huc (pid, huc_id, area_fraction) VALUES (?, ?, ?)",
            [(int(r.pid), str(r.huc_id), float(r.area_fraction)) for r in assignments.itertuples()],
        )
        con.execute("DELETE FROM gpkg_contents WHERE table_name='parcel_huc'")
        con.execute(
            """INSERT INTO gpkg_contents
            (table_name, data_type, identifier, description, last_change, srs_id)
            VALUES ('parcel_huc', 'attributes', 'parcel_huc',
                    'Dominant HUC assignment and parcel overlap fraction',
                    strftime('%Y-%m-%dT%H:%M:%fZ','now'), NULL)"""
        )


def main() -> None:
    """Assign parcels to local watershed polygons and update their GeoPackage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parcels", type=Path)
    parser.add_argument("hucs", type=Path)
    parser.add_argument("--parcel-layer", default="parcels")
    parser.add_argument("--huc-layer", default="hucs")
    parser.add_argument("--huc-field", default="huc_id")
    args = parser.parse_args()
    parcels = _read_parcels(args.parcels, args.parcel_layer)
    hucs = gpd.read_file(args.hucs, layer=args.huc_layer)
    hucs = hucs.rename(columns={args.huc_field: "huc_id"})
    assignments = assign_parcels_to_hucs(parcels, hucs)
    write_parcel_huc(args.parcels, assignments)
    print(f"Wrote {len(assignments)} parcel_huc assignments to {args.parcels}")
    low = assignments[assignments.area_fraction < 0.75]
    if not low.empty:
        print(f"Warning: {len(low)} parcels have less than 75% overlap with their assigned HUC")


if __name__ == "__main__":
    main()
