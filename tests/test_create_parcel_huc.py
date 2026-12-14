"""Geographic intersection and canonical HUC assignment publication checks."""
from pathlib import Path
import sqlite3

import fiona
import geopandas as gpd
import pytest
from shapely.geometry import box, mapping

from utils.create_parcel_huc import _read_parcels, assign_parcels_to_hucs, write_parcel_huc


def _write_polygon_gpkg(path: Path, layer: str, schema: dict, features: list[dict]) -> None:
    """Write polygon GeoPackage for this regression.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem location read or written by the helper.
    layer : str
        GeoPackage layer name requested by the reader or writer.
    schema : dict
        Schema supplied by the fixture or patched caller.
    features : list[dict]
        Features supplied by the fixture or patched caller.
    """
    with fiona.open(path, "w", driver="GPKG", layer=layer, schema=schema, crs="EPSG:4326") as dst:
        for feature in features:
            dst.write(feature)


def test_create_parcel_huc_uses_greatest_area_overlap(tmp_path: Path) -> None:
    """Verify create parcel HUC12 uses greatest area overlap.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    parcels = tmp_path / "parcels.gpkg"
    hucs = tmp_path / "hucs.gpkg"
    _write_polygon_gpkg(
        parcels,
        "parcels",
        {"geometry": "Polygon", "properties": {}},
        [
            {"geometry": mapping(box(0.0, 0.0, 1.0, 1.0)), "properties": {}},
            {"geometry": mapping(box(0.8, 0.0, 1.8, 1.0)), "properties": {}},
        ],
    )
    _write_polygon_gpkg(
        hucs,
        "hucs",
        {"geometry": "Polygon", "properties": {"huc_id": "str:12"}},
        [
            {"geometry": mapping(box(-1.0, -1.0, 1.0, 2.0)), "properties": {"huc_id": "050902021001"}},
            {"geometry": mapping(box(1.0, -1.0, 3.0, 2.0)), "properties": {"huc_id": "050902021002"}},
        ],
    )

    result = assign_parcels_to_hucs(_read_parcels(parcels, "parcels"), gpd.read_file(hucs, layer="hucs"))
    by_pid = result.set_index("pid")
    assert by_pid.loc[1, "huc_id"] == "050902021001"
    assert by_pid.loc[1, "area_fraction"] == pytest.approx(1.0, abs=1e-4)
    assert by_pid.loc[2, "huc_id"] == "050902021002"
    assert by_pid.loc[2, "area_fraction"] == pytest.approx(0.8, abs=0.02)

    write_parcel_huc(parcels, result)
    with sqlite3.connect(parcels) as con:
        rows = con.execute(
            "SELECT pid, huc_id, area_fraction FROM parcel_huc ORDER BY pid"
        ).fetchall()
        registered = con.execute(
            "SELECT data_type FROM gpkg_contents WHERE table_name='parcel_huc'"
        ).fetchone()
    assert rows[0][1] == "050902021001"
    assert rows[1][1] == "050902021002"
    assert registered == ("attributes",)
