"""Regression checks for atomic updates to parcel–watershed relationships."""
from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from utils.create_parcel_huc import write_parcel_huc


@pytest.mark.parametrize(
    'writer,table,key,old_value,new_value',
    [
        (write_parcel_huc, 'parcel_huc', 'huc_id', 'old-huc', 'new-huc'),
    ],
)
@pytest.mark.parametrize('failure', ['insert', 'registration'])
def test_relationship_update_rolls_back_all_ddl(
    tmp_path, writer, table, key, old_value, new_value, failure
):
    """Retain the prior table and metadata if any replacement step fails.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary directory supplied by pytest.
    writer : callable
        In-place relationship-table writer under test.
    table : str
        Name of the existing GeoPackage relationship table.
    key : str
        Watershed identifier column used by the selected writer.
    old_value, new_value : str
        Existing and proposed watershed identifiers.
    failure : {'insert', 'registration'}
        Failure injected after table replacement starts.
    """
    package = tmp_path / 'parcels.gpkg'
    with sqlite3.connect(package) as connection:
        connection.execute('CREATE TABLE parcels (pid INTEGER PRIMARY KEY)')
        connection.execute('INSERT INTO parcels VALUES (1)')
        connection.execute(
            'CREATE TABLE gpkg_contents (table_name TEXT PRIMARY KEY, '
            'data_type TEXT, identifier TEXT, description TEXT, '
            'last_change TEXT, srs_id INTEGER)'
        )
        connection.execute(
            'INSERT INTO gpkg_contents VALUES (?, ?, ?, ?, ?, NULL)',
            (table, 'attributes', table, 'original registration', 'original time'),
        )
        connection.execute(
            f'CREATE TABLE {table} (id INTEGER PRIMARY KEY, pid INTEGER UNIQUE, '
            f'{key} TEXT, area_fraction REAL)'
        )
        connection.execute(f'INSERT INTO {table} VALUES (7, 1, ?, 0.75)', (old_value,))
        if failure == 'registration':
            connection.execute(
                'CREATE TRIGGER reject_registration BEFORE DELETE ON gpkg_contents '
                "BEGIN SELECT RAISE(ABORT, 'injected registration failure'); END"
            )
        before_rows = connection.execute(f'SELECT * FROM {table}').fetchall()
        before_registration = connection.execute('SELECT * FROM gpkg_contents').fetchall()
    rows = [{'pid': 1, key: new_value, 'area_fraction': 1.0}]
    if failure == 'insert':
        rows.append(dict(rows[0]))
    with pytest.raises(sqlite3.IntegrityError):
        writer(package, pd.DataFrame(rows))
    with sqlite3.connect(package) as connection:
        assert connection.execute(f'SELECT * FROM {table}').fetchall() == before_rows
        assert connection.execute('SELECT * FROM gpkg_contents').fetchall() == before_registration
