"""GeoPackage primary-key / layer selection regression tests."""

from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Polygon, box

pyogrio = pytest.importorskip("pyogrio")

from utils import create_parcel_down


def _write_parcels(path: Path, *, fid_primary=True, layer="parcels"):
    """Write parcels for this regression.

    Parameters
    ----------
    path : pathlib.Path
        Filesystem location read or written by the helper.
    fid_primary : bool, optional
        Fid primary supplied by the fixture or patched caller. Defaults to ``True``.
    layer : str, optional
        GeoPackage layer name requested by the reader or writer. Defaults to
        ``'parcels'``.
    """
    parcels = gpd.GeoDataFrame(
        {"pid": [11, 33], "name": ["first", "second"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs="EPSG:4326",
    )
    kwargs = {"layer_options": {"FID": "pid"}} if fid_primary else {}
    pyogrio.write_dataframe(parcels, path, driver="GPKG", layer=layer, **kwargs)


def test_gpkg_pid_stored_as_fid_is_restored(tmp_path):
    """Verify GeoPackage PID stored as fid is restored.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "input.gpkg"
    _write_parcels(path)
    # Pyogrio hides the pid FID column when it returns attributes normally.
    raw = gpd.read_file(path, layer="parcels")
    assert "pid" not in raw.columns
    parcels = create_parcel_down.read_parcels(str(path), "pid")
    assert parcels["pid"].tolist() == [11, 33]
    assert parcels.geometry.is_valid.all()


def test_multi_layer_gpkg_picks_parcels_geometry_layer(tmp_path):
    """Verify multi layer GeoPackage picks parcels geometry layer.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "mixed.gpkg"
    _write_parcels(path)
    other = gpd.GeoDataFrame({"id": [99]}, geometry=[box(3, 0, 4, 1)], crs="EPSG:4326")
    pyogrio.write_dataframe(other, path, layer="outlets", driver="GPKG", append=False)
    parcels = create_parcel_down.read_parcels(str(path), "pid")
    assert parcels["pid"].tolist() == [11, 33]


def test_explicit_layer_for_other_named_geometry_layer(tmp_path):
    """Verify explicit layer for other named geometry layer.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "other.gpkg"
    _write_parcels(path, layer="fields")
    parcels = create_parcel_down.read_parcels(str(path), "pid", layer="fields")
    assert parcels["pid"].tolist() == [11, 33]
    with pytest.raises(ValueError, match="not found"):
        create_parcel_down.read_parcels(str(path), "pid", layer="absent")


def test_normal_pid_attribute_still_works(tmp_path):
    """Verify normal PID attribute still works.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "regular.gpkg"
    _write_parcels(path, fid_primary=False)
    parcels = create_parcel_down.read_parcels(str(path), "pid")
    assert parcels["pid"].tolist() == [11, 33]


def test_missing_id_does_not_use_row_number(tmp_path):
    """Verify missing id does not use row number.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "wrong.gpkg"
    _write_parcels(path)
    with pytest.raises(ValueError, match="not found"):
        create_parcel_down.read_parcels(str(path), "different_id")


def test_geojson_pid_attribute_still_works(tmp_path):
    """Verify geojson PID attribute still works.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "input.geojson"
    source = gpd.GeoDataFrame(
        {"pid": [11, 33]}, geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs="EPSG:4326"
    )
    source.to_file(path, driver="GeoJSON")
    assert create_parcel_down.read_parcels(str(path), "pid")["pid"].tolist() == [11, 33]


@pytest.mark.parametrize("bad_geometry", [None, Polygon()])
def test_missing_or_empty_parcel_geometry_is_rejected_with_pid(tmp_path, bad_geometry):
    """Verify missing or empty parcel geometry is rejected with PID.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    bad_geometry : None or Polygon
        Bad geometry selected by the parameterized test.
    """
    path = tmp_path / "missing_geometry.gpkg"
    parcels = gpd.GeoDataFrame(
        {"pid": [11, 22, 33]},
        geometry=[box(0, 0, 1, 1), bad_geometry, box(2, 0, 3, 1)],
        crs="EPSG:4326",
    )
    pyogrio.write_dataframe(
        parcels, path, driver="GPKG", layer="parcels",
        layer_options={"FID": "pid"},
    )
    with pytest.raises(ValueError, match=r"Missing or empty parcel geometries.*PID\(s\) 22"):
        create_parcel_down.read_parcels(str(path), "pid")


def test_invalid_geometry_is_rejected_without_repair(tmp_path):
    """Verify invalid geometry is rejected without repair.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    path = tmp_path / "collapsed_geometry.geojson"
    # A zero-area degenerate polygon is nonempty but invalid. Reject it without
    # silently running buffer(0) and altering its boundaries.
    degenerate = Polygon([(0, 0), (1, 0), (0, 0)])
    parcels = gpd.GeoDataFrame(
        {"pid": [11, 22]},
        geometry=[box(2, 0, 3, 1), degenerate],
        crs="EPSG:4326",
    )
    parcels.to_file(path, driver="GeoJSON")
    original = path.read_bytes()
    with pytest.raises(ValueError, match=r"Invalid parcel geometry.*PID 22"):
        create_parcel_down.read_parcels(str(path), "pid")
    assert path.read_bytes() == original
