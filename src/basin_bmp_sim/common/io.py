"""Filesystem and serialization helpers for model inputs and outputs.

These helpers read data for the framework and its models. The bundled annual
formulations normalize and validate settings in
:mod:`basin_bmp_sim.config.annual.settings`.
"""

from __future__ import annotations

from contextlib import closing
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union, TYPE_CHECKING

if TYPE_CHECKING:
    import geopandas as gpd
import pandas as pd
import yaml

class MissingInputTableError(ValueError):
    """Raised when a requested GeoPackage attribute table does not exist."""


def list_geopackage_tables(path: Union[str, Path]) -> List[str]:
    """Return ordinary table names present in a GeoPackage/SQLite container.

    Parameters
    ----------
    path : str or pathlib.Path
        Existing GeoPackage or SQLite database opened read-only.

    Returns
    -------
    list of str
        Ordinary SQLite table names in lexical order.
    """
    package = Path(path)
    if not package.exists():
        raise FileNotFoundError(f"GeoPackage not found: {package}")
    with closing(sqlite3.connect(package.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
    return [str(row[0]) for row in rows]


class _UniqueConfigLoader(yaml.SafeLoader):
    """Reject ambiguous mapping keys before PyYAML can overwrite values."""

    def construct_mapping(self, node, deep=False):
        """Construct a YAML mapping while rejecting duplicate or unhashable keys.

        Parameters
        ----------
        node : yaml.MappingNode
            Parsed YAML mapping node.
        deep : bool, optional
            Whether nested objects are constructed recursively before returning.

        Returns
        -------
        dict
            Mapping with one value per unique input key.
        """
        self.flatten_mapping(node)
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            canonical = key
            try:
                duplicate = canonical in seen
                seen.add(canonical)
            except TypeError as exc:
                raise ValueError(f"Unhashable YAML configuration key at {key_node.start_mark}") from exc
            if duplicate:
                raise ValueError(f"Duplicate YAML configuration key {key!r} at {key_node.start_mark}")
        return super().construct_mapping(node, deep=deep)


def decode_yaml(raw: bytes) -> Any:
    """Decode a UTF-8 YAML snapshot, accepting a BOM and rejecting duplicate keys.

    Parameters
    ----------
    raw : bytes or str
        Serialized input to decode.

    Returns
    -------
    object
        Decoded YAML value; the caller validates the expected document schema.
    """
    return yaml.load(raw.decode("utf-8-sig"), Loader=_UniqueConfigLoader)


def read_config(path: Union[str, Path]) -> Dict[str, Any]:
    """Deserialize a YAML configuration file without applying model semantics.

        Parameters
        ----------
        path : Union[str, Path]
            Path to the YAML configuration file.

        Returns
        -------
        Dict[str, Any]
            Deserialized configuration mapping.

        Raises
        ------
        FileNotFoundError
            If the YAML configuration file does not exist.
        ValueError
            If the YAML document root is not a mapping.
        
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Input YAML file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.load(handle, Loader=_UniqueConfigLoader)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError("Configuration YAML root must be a mapping")
    return dict(loaded)


def read_csv_table(path: Union[str, Path]) -> pd.DataFrame:
    """Deserialize one CSV file without model-specific normalization.

        Parameters
        ----------
        path : Union[str, Path]
            Path to the CSV file.

        Returns
        -------
        pd.DataFrame
            Deserialized table with nullable pandas dtypes. Missing cells do not
            force integer identifier columns through floating-point conversion.
        
    """
    return pd.read_csv(path, dtype_backend="numpy_nullable")


def read_csv_tables(
    paths: Union[str, Path, Sequence[Union[str, Path]]],
) -> List[pd.DataFrame]:
    """Deserialize one or more CSV files, preserving one frame per file.

        Parameters
        ----------
        paths : Union[str, Path, Sequence[Union[str, Path]]]
            One or more input file paths.

        Returns
        -------
        List[pd.DataFrame]
            Deserialized CSV tables in input order.
        
    """
    items = [paths] if isinstance(paths, (str, Path)) else list(paths)
    return [read_csv_table(item) for item in items]


def read_geodataframe(
    path: Union[str, Path], *, layer: str | None = None, fid_as_index: bool = False
) -> gpd.GeoDataFrame:
    """Deserialize a geospatial vector dataset without domain normalization.

        Parameters
        ----------
        path : Union[str, Path]
            Path to the geospatial vector dataset.
        layer : str or None
            Optional layer/table name for multi-layer containers such as GeoPackage.
        fid_as_index : bool
            When true, preserve the vector driver's feature ID as the dataframe
            index. This is used for the parcels layer because schema v3 names
            the GeoPackage integer feature ID column ``pid``.

        Returns
        -------
        gpd.GeoDataFrame
            Deserialized geospatial dataset.
        
    """
    import geopandas as gpd

    kwargs = {"fid_as_index": True} if fid_as_index else {}
    return (
        gpd.read_file(path, layer=layer, **kwargs)
        if layer is not None
        else gpd.read_file(path, **kwargs)
    )


def read_geopackage_table(path: Union[str, Path], table: str) -> pd.DataFrame:
    """Read one non-spatial attribute table from a GeoPackage.

    Attribute tables are stored as ordinary SQLite tables inside the GeoPackage.
    Reading them with SQLite avoids imposing geospatial-layer semantics on data
    such as parcel relationships, parameter rows, and outlet statistics.

    Parameters
    ----------
    path : str or pathlib.Path
        Existing GeoPackage or SQLite input database.
    table : str
        Name of the ordinary SQLite table to read.

    Returns
    -------
    pandas.DataFrame
        Table using nullable pandas dtypes so SQL NULL does not force integer
        identifiers through floating-point representation.

    Raises
    ------
    FileNotFoundError
        The input database does not exist.
    MissingInputTableError
        The named ordinary SQLite table is absent.

    Notes
    -----
    The database is opened read-only and closed before returning. Domain
    normalization and validation remain the responsibility of the table owner.
    """
    package = Path(path)
    if not package.exists():
        raise FileNotFoundError(f"GeoPackage not found: {package}")
    safe_table = str(table).replace('"', '""')
    with closing(sqlite3.connect(package.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (str(table),)
        ).fetchone()
        if exists is None:
            raise MissingInputTableError(
                f"GeoPackage table not found: {table} in {package}"
            )
        return pd.read_sql_query(
            f'SELECT * FROM "{safe_table}"', conn, dtype_backend="numpy_nullable"
        )




def read_geopackage_integer_ids(
    path: Union[str, Path], table: str, id_column: str
) -> List[int]:
    """Read an INTEGER PRIMARY KEY column from a GeoPackage in feature-ID order.

    GeoPackage/OGR drivers commonly expose an INTEGER PRIMARY KEY as the feature
    ID rather than as an ordinary attribute.  This helper reads that identifier
    directly from SQLite so callers can recover it when a geospatial reader hides
    the field.

    Parameters
    ----------
    path : str or pathlib.Path
        Existing GeoPackage input database.
    table : str
        Name of the ordinary SQLite table to read.
    id_column : str
        INTEGER PRIMARY KEY column whose values identify features.

    Returns
    -------
    list of int
        Exact integer feature IDs sorted in ascending order.
    """
    package = Path(path)
    if not package.exists():
        raise FileNotFoundError(f"GeoPackage not found: {package}")
    safe_table = str(table).replace('"', '""')
    safe_column = str(id_column).replace('"', '""')
    with closing(sqlite3.connect(package.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        info = conn.execute(f'PRAGMA table_info("{safe_table}")').fetchall()
        if not info:
            raise MissingInputTableError(
                f"GeoPackage table not found: {table} in {package}"
            )
        match = next(
            (row for row in info if str(row[1]).lower() == str(id_column).lower()),
            None,
        )
        if match is None:
            raise ValueError(
                f"GeoPackage table '{table}' does not contain identifier column '{id_column}'"
            )
        declared_type = str(match[2] or "").upper()
        if int(match[5]) != 1 or "INT" not in declared_type:
            raise ValueError(
                f"GeoPackage table '{table}' column '{id_column}' must be an INTEGER PRIMARY KEY"
            )
        rows = conn.execute(
            f'SELECT "{safe_column}" FROM "{safe_table}" '
            f'ORDER BY "{safe_column}"'
        ).fetchall()
    return [int(row[0]) for row in rows]


def read_geopackage_table_info(path: Union[str, Path], table: str) -> List[Dict[str, Any]]:
    """Return SQLite column metadata for one GeoPackage table.

    Each row contains ``name``, declared ``type``, ``notnull``, ``default``,
    and ``pk`` fields from ``PRAGMA table_info``.

    Parameters
    ----------
    path : str or pathlib.Path
        Existing GeoPackage or SQLite input database.
    table : str
        Name of the ordinary SQLite table to read.

    Returns
    -------
    list of dict
        Column metadata including cid, name, type, notnull, default and primary-
        key position.
    """
    package = Path(path)
    if not package.exists():
        raise FileNotFoundError(f"GeoPackage not found: {package}")
    safe_table = str(table).replace('"', '""')
    with closing(sqlite3.connect(package.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        rows = conn.execute(f'PRAGMA table_info("{safe_table}")').fetchall()
    if not rows:
        raise MissingInputTableError(f"GeoPackage table not found: {table} in {package}")
    return [
        {
            "cid": int(row[0]),
            "name": str(row[1]),
            "type": str(row[2] or ""),
            "notnull": bool(row[3]),
            "default": row[4],
            "pk": int(row[5]),
        }
        for row in rows
    ]
