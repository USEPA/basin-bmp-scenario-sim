# Prepare parcel connectivity

[Repository overview](../../readme.md) | [Structural input schema](input_output_reference.md#parcel-geopackage)

`utils/create_parcel_down.py` builds one representative downstream connection
per source parcel using WhiteboxTools and a local or downloaded USGS 3DEP DEM.
The model uses these connections for upstream wetland traversal.

## Commands

The [default installation](../../readme.md#install) includes the `whitebox`
Python package. On first use it may download the WhiteboxTools executable.
For offline routing, supply a local executable with `--whitebox-exe PATH`.

```sh
python utils/create_parcel_down.py parcels.gpkg local_dem.tif
python utils/create_parcel_down.py parcels.gpkg --list-usgs-resolutions
python utils/create_parcel_down.py parcels.gpkg --usgs-resolution 30m
python utils/create_parcel_down.py parcels.gpkg local_dem.tif --no-gpkg-update --out parcel_down.csv
```

Without a DEM, the utility queries official USGS 3DEP index and TNMAccess
resources, offers resolutions, downloads tiles, projects/mosaics them and
caches available metadata. Options include `--layer`, `--id-field`,
`--dem-buffer-m`, `--max-dem-cells`, `--usgs-cache-dir` and
`--refresh-usgs-availability`.

## Representative, acyclic downstream graph

WhiteboxTools conditions the DEM with `BreachDepressionsLeastCost` by default,
then computes D8 pointers. Each rasterized parcel cell is traced to the first
different parcel downstream or the edge of the modeled parcel dataset.
Candidate shares count cells originating in the source parcel, excluding
upstream throughflow. The largest share wins even below 50%, with lower
numerical PID breaking exact ties. If the largest destination is outside the
dataset, the parcel is terminal and gets no row.

Connections that create parcel-level cycles are rejected and the next supported
candidate is considered. If none is noncyclic, no connection is written.
The chosen connection routes the entire modeled parcel, without splitting
pollutant mass among drainage branches. Review this approximation against the
site's geometry and DEM resolution.

The registered `parcel_down` table contains technical primary key `id`, unique
source `pid` and immediate recipient `pid_down`. It stores no transitive
upstream ancestry. The utility rewrites it transactionally, preserving other
inputs and removing obsolete `parcel_up` content/registration. Unrasterized,
terminal or cycle-unresolved parcels can remain unconnected. All candidate
shares are recorded in `<parcels_stem>_parcel_down_candidates.csv`.

## Geometry and DEM checks

The utility rejects missing, empty or invalid parcel polygons with PID-level
diagnostics, and overlaps exceeding `--max-overlap-m2` (default 0.01). It does
not automatically repair geometry because the routing boundaries must agree
with the retained input. Repair source geometries explicitly.

Every parcel must be fully covered by valid DEM data. Checks include Rasterio
NoData masks and finite elevations, using polygon-overlap area for partially
intersected cells. Coverage of only a parcel corner is insufficient. Full DEM
coverage still permits parcels too small to rasterize at the chosen resolution,
which appear as unresolved in candidate diagnostics.

## Publication and provenance

After graph validation, the utility stages candidate diagnostics, optional
normalized CSV and a JSON manifest beside their destinations. Staging failures
leave the GeoPackage unchanged. After successful staging, it commits the
GeoPackage update and publishes the reports. Paths must be distinct and cannot
overwrite the parcel GeoPackage, DEM or D8 raster.

The database and filesystem publications are separate transactions. If report
publication fails after commit, the command explicitly reports that
`parcel_down WAS updated` and names the failed output. Inspect those files
before rerunning because that error does not roll back the database.

`<parcels_stem>_parcel_down_manifest.json`, or `--manifest-out`, records the
sorted geometry fingerprint, DEM/D8 hashes, source metadata, Whitebox settings,
graph count, connection hash and unresolved-routing metrics. These identify
connectivity generated from outdated geometry or different processing inputs.
