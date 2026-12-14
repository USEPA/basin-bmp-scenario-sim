"""Read, project and measure spatial inputs for physical strategies and annual formulations."""
import logging
from pathlib import Path

from basin_bmp_sim.common.io import list_geopackage_tables, read_geodataframe, read_geopackage_integer_ids
from basin_bmp_sim.domain.landscape import normalize_landscape_id


def reproject_geometry(gdf, target_crs):
    """Reproject a frame, using scalar coordinates for a single point.

    Some pyproj/NumPy combinations dispatch a one-element coordinate array
    through a deprecated scalar conversion. Points need no array conversion.
    Polygon and multi-feature transformations retain the GeoPandas path.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Spatial frame with a declared CRS and geometry column.
    target_crs : object
        Target CRS accepted by pyproj; measurement operations require projected
        meter units.

    Returns
    -------
    geopandas.GeoDataFrame
        Copy of the input frame transformed into the target CRS.
    """
    if gdf.crs is None:
        raise ValueError("Spatial inputs must declare a CRS")
    from pyproj import CRS, Transformer
    target = CRS.from_user_input(target_crs)
    if gdf.crs == target:
        return gdf.copy()
    if len(gdf) == 1:
        point = gdf.geometry.iloc[0]
        if point is not None and point.geom_type == "Point" and not point.is_empty:
            from shapely.geometry import Point
            import geopandas as gpd
            project = Transformer.from_crs(gdf.crs, target, always_xy=True)
            geometry = gpd.GeoSeries([Point(project.transform(*point.coords[0]))],
                                      index=gdf.index, name=gdf.geometry.name, crs=target)
            return gdf.set_geometry(geometry, crs=target)
    return gdf.to_crs(target)


def ensure_metric_crs(gdf, logger):
    """Return geometry in a projected CRS whose linear units are meters.

    Area/perimeter values are model inputs, so merely being projected is not
    sufficient: State Plane feet, for example, must not be interpreted as
    meters.  The model therefore establishes a metric analysis CRS once from
    the domain and transforms all other spatial inputs into that CRS.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Spatial frame with a declared CRS and geometry column.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    geopandas.GeoDataFrame
        Original or reprojected spatial frame with meter-based linear units.
    """
    if gdf.crs is None:
        raise ValueError("Spatial inputs must declare a CRS; a missing CRS cannot be safely inferred")

    crs = gdf.crs
    axis_info = list(getattr(crs, "axis_info", ()) or ())
    uses_meters = bool(
        crs.is_projected
        and axis_info
        and all(
            getattr(axis, "unit_conversion_factor", None) is not None
            and abs(float(axis.unit_conversion_factor) - 1.0) < 1e-12
            for axis in axis_info[:2]
        )
    )
    if uses_meters:
        return gdf

    est = gdf.estimate_utm_crs()
    if est is None:
        raise ValueError(f"Could not determine a metric analysis CRS from input CRS {crs}")
    logger.info(f"Reprojecting analysis geometry from {crs} to metric CRS: {est}")
    return reproject_geometry(gdf, est)


def read_domain(path: Path, logger):
    """Load the domain boundary and establish a metric analysis CRS.

    Parameters
    ----------
    path : Path
        Path to the source file or GeoPackage read by this operation.
    logger : logging.Logger
        Logger receiving validation, preparation, or realization diagnostics;
        framework loggers also support the verbose level.

    Returns
    -------
    geopandas.GeoDataFrame
        Domain boundary with normalized columns in a projected metric CRS.
    """
    layer = "domain" if path.suffix.lower() == ".gpkg" and "domain" in list_geopackage_tables(path) else None
    domain = ensure_metric_crs(read_geodataframe(path, layer=layer), logger)
    return domain.rename(columns={c: c.lower() for c in domain.columns})


def prepare_parcel_geometry(parcels, domain):
    """Measure in the domain's metric CRS after the same polygon intersection.

    Parameters
    ----------
    parcels : pandas.DataFrame or geopandas.GeoDataFrame
        Parcel rows with identifiers and physical dimensions; spatial
        operations also require geometry and CRS.
    domain : geopandas.GeoDataFrame or object
        Modeled domain boundary or prepared domain used to restrict spatial
        inputs.

    Returns
    -------
    geopandas.GeoDataFrame
        Clipped parcel geometries with area in square meters/hectares and
        perimeter in meters.
    """
    import geopandas as gpd
    if parcels.crs is None:
        raise ValueError("Parcels layer must declare a CRS")
    result = gpd.overlay(parcels.to_crs(domain.crs), domain, how="intersection")
    result["area_m2"] = result.geometry.area
    result["perim_m"] = result.geometry.length
    result["area_ha"] = result["area_m2"] / 10000.0
    return result


def read_parcel_layer(parcels_path, layer, *, reader=read_geodataframe):
    """Load parcel features without substituting row positions for identifiers.

    Parameters
    ----------
    parcels_path : str or pathlib.Path
        Path to the source file or GeoPackage read by this operation.
    layer : str
        Spatial GeoPackage layer name.
    reader : callable, optional
        Reader callable used to obtain the requested spatial or attribute input
        table.

    Returns
    -------
    geopandas.GeoDataFrame
        Parcel geometries with their actual source parcel identifiers retained
        as ``pid``.
    """
    try:
        parcels = reader(
            parcels_path, layer=layer, fid_as_index=True
        )
    except TypeError:
        # Older GeoPandas/Fiona combinations may not accept ``fid_as_index``.
        parcels = reader(parcels_path, layer=layer)
    except Exception as exc:
        raise ValueError(
            f"Parcels GeoPackage must contain spatial layer '{layer}': {parcels_path}"
        ) from exc

    parcels = parcels.rename(columns={c: c.lower() for c in parcels.columns})
    if "pid" in parcels.columns:
        parcels = parcels.reset_index(drop=True)
    else:
        # In GeoPackage schema v3, ``pid`` is the layer's INTEGER PRIMARY KEY.
        # OGR/GDAL usually exposes that field as the feature ID rather than as a
        # normal attribute.  Prefer the FID index when the reader provides it.
        index_name = str(parcels.index.name or "").lower()
        if index_name in {"fid", "pid"}:
            feature_ids = parcels.index.to_numpy(copy=True)
            parcels = parcels.reset_index(drop=True)
            parcels.insert(0, "pid", feature_ids)
        else:
            # Some GeoPandas/Fiona versions ignore ``fid_as_index`` and return a
            # zero-based RangeIndex. Recover the real GeoPackage feature IDs
            # directly from SQLite instead of mistaking row numbers for parcel IDs.
            feature_ids = read_geopackage_integer_ids(
                parcels_path, layer, "pid"
            )
            if len(feature_ids) != len(parcels):
                raise ValueError(
                    "Could not recover parcel IDs from the GeoPackage: the number "
                    "of pid values does not match the number of parcel features"
                )
            parcels = parcels.reset_index(drop=True)
            parcels.insert(0, "pid", feature_ids)
    return parcels


def clipped_parcel_dimensions(path, layer, domain_path, source_ids):
    """Measure the intersection of each source parcel with the domain boundary.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the source file or GeoPackage read by this operation.
    layer : str
        Spatial GeoPackage layer name.
    domain_path : str or pathlib.Path
        Source domain boundary used for parcel clipping and its metric analysis
        CRS.
    source_ids : sequence or set of str
        Complete source parcel identifiers before domain clipping.

    Returns
    -------
    dict
        Parcel IDs mapped to ``(area_ha, perimeter_m)`` for their clipped
        geometries.
    """
    domain = read_domain(domain_path, logging.getLogger(__name__))
    parcels = read_parcel_layer(path, layer)
    parcels["pid"] = parcels["pid"].map(lambda value: normalize_landscape_id(str(value)))
    if set(parcels.pid) != source_ids or parcels.pid.duplicated().any():
        raise ValueError("Geometry and attribute parcel IDs do not match")
    result = prepare_parcel_geometry(parcels, domain)
    if result.empty or result.pid.duplicated().any() or result.geometry.is_empty.any() or not result.geometry.is_valid.all():
        raise ValueError("Invalid or duplicate parcel geometries after domain clipping")
    return {r.pid: (float(r.area_ha), float(r.perim_m)) for r in result.itertuples()}


def projected_parcel_dimensions(path, layer, target_crs, *, pid_is_fid):
    """Measure unclipped polygons after projecting into the requested metric CRS.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the source file or GeoPackage read by this operation.
    layer : str
        Spatial GeoPackage layer name.
    target_crs : object
        Target CRS accepted by pyproj; measurement operations require projected
        meter units.
    pid_is_fid : bool
        Whether the GeoPackage feature ID is the canonical parcel primary key.

    Returns
    -------
    dict
        Parcel IDs mapped to projected ``(area_ha, perimeter_m)`` without
        domain clipping.
    """
    try:
        import fiona
        from pyproj import CRS, Transformer
        from shapely.geometry import shape
        from shapely import transform
    except ImportError as exc:
        raise ValueError("Geometry-derived dimensions require Fiona, Shapely >= 2.1 and pyproj. Run `python -m pip install -e .` from the repository root.") from exc
    try:
        crs = CRS.from_user_input(target_crs)
        if not crs.is_projected or len(crs.axis_info) != 2 or any(
                axis.unit_conversion_factor != 1.0 for axis in crs.axis_info):
            raise ValueError("geometry_crs must be a two-dimensional projected CRS with metre units")
        dimensions = {}
        with fiona.open(str(path), layer=layer) as collection:
            if not collection.crs:
                raise ValueError("Parcel geometries must declare a CRS")
            project = Transformer.from_crs(collection.crs, crs, always_xy=True).transform
            for feature in collection:
                props = feature.properties
                if "pid" in props:
                    pid = normalize_landscape_id(props["pid"])
                elif pid_is_fid:
                    pid = normalize_landscape_id(feature.id)
                else:
                    raise ValueError("Cannot identify parcel geometry by pid")
                if pid in dimensions:
                    raise ValueError(f"Duplicate geometry pid {pid}")
                if feature.geometry is None:
                    raise ValueError(f"Parcel {pid}: missing geometry")
                geom = shape(feature.geometry)
                if geom.geom_type not in ("Polygon", "MultiPolygon") or geom.is_empty or not geom.is_valid:
                    raise ValueError(f"Parcel {pid}: expected valid nonempty polygon geometry")
                geom = transform(geom, project, interleaved=False)
                if geom.is_empty or not geom.is_valid:
                    raise ValueError(f"Parcel {pid}: invalid projected geometry")
                dimensions[pid] = (float(geom.area / 10000), float(geom.length))
        return dimensions
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Cannot measure GeoPackage parcel geometry: {exc}") from exc
