"""Build explicit, local field eligibility tables for the four East Fork studies."""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3


def _read(path, query):
    """Read reference attributes without creating a missing database.

    Parameters
    ----------
    path : pathlib.Path
        Source GeoPackage.
    query : str
        Fixed query for parcel, land cover or feedlot data.

    Returns
    -------
    list of tuple
        Attribute rows from the supplied file.
    """
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute(query).fetchall()


def _write(db, name, pairs):
    """Refresh a generated GeoPackage attribute table only if its pairs changed.

    Parameters
    ----------
    db : sqlite3.Connection
        Open parcel database.
    name : str
        Fixed local table name specific to the practice set.
    pairs : list of tuple
        Ordered eligible parcel and CPS pairs.
    """
    if db.execute("SELECT 1 FROM gpkg_contents WHERE table_name=?", (name,)).fetchone():
        if db.execute(f'SELECT pid, cps FROM "{name}" ORDER BY pid, cps').fetchall() == pairs:
            return
        db.execute(f'DELETE FROM "{name}"')
        db.execute("UPDATE gpkg_contents SET last_change=strftime('%Y-%m-%dT%H:%M:%fZ','now') "
                   "WHERE table_name=?", (name,))
    else:
        db.execute(f'CREATE TABLE "{name}" (id INTEGER PRIMARY KEY, '
                   'pid INTEGER NOT NULL REFERENCES parcels(pid), cps INTEGER NOT NULL, '
                   'UNIQUE(pid, cps))')
        db.execute("INSERT INTO gpkg_contents(table_name,data_type,identifier,description) "
                   "VALUES (?,'attributes',?,?)",
                   (name, name, "East Fork field BMPs on crop-dominant parcels excluding AFO hosts"))
    db.executemany(f'INSERT INTO "{name}" (pid,cps) VALUES (?,?)', pairs)


def rebuild(root: Path) -> None:
    """Cross-check the four landscapes before updating their eligibility tables.

    Parameters
    ----------
    root : pathlib.Path
        East Fork directory with both formulations and parameterizations.
    """
    folders = [root / model / mode for model in ("plet_rusle", "statistical")
               for mode in ("deterministic", "stochastic")]
    shapes = _read(folders[0] / "parcels.gpkg", "SELECT pid, geom FROM parcels ORDER BY pid")
    ids = [pid for pid, _ in shapes]
    cover = _read(folders[0] / "parcels.gpkg", "SELECT pid, value FROM input_land_cover ORDER BY pid")
    if not ids or [pid for pid, _ in cover] != ids or any(not value for _, value in cover):
        raise ValueError("Require one explicit land-cover classification for each parcel")
    if _read(folders[1] / "parcels.gpkg", "SELECT pid, value FROM input_land_cover ORDER BY pid") != cover:
        raise ValueError("Conflicting PLET land cover between parameterizations")

    hosts = set()
    for folder in folders:
        if _read(folder / "parcels.gpkg", "SELECT pid, geom FROM parcels ORDER BY pid") != shapes:
            raise ValueError(f"Unmatched parcel IDs or geometry in {folder}")
        hosts.update(pid for pid, in _read(folder / "animal_operations.gpkg", "SELECT pid FROM afo_operations"))
    if hosts.difference(ids):
        raise ValueError("A feedlot host is missing from the parcel data")
    eligible = [pid for pid, value in cover if value == "cropland" and pid not in hosts]
    if not eligible:
        raise ValueError("No crop-dominant field sites remain")

    for folder in folders:
        with closing(sqlite3.connect(folder / "parcels.gpkg")) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN")
            _write(db, "field_eligibility_cover", [(pid, 340) for pid in eligible])
            if folder == root / "statistical" / "stochastic":
                _write(db, "field_eligibility_mixed",
                       [(pid, cps) for pid in eligible for cps in (329, 340, 590)])
    print(f"Eligible field hosts: {len(eligible)} of {len(ids)}. Excluded AFO hosts: {sorted(hosts)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="East Fork example directory to update")
    rebuild(parser.parse_args().directory)
