# East Fork field eligibility

All seven strategies retain 2,563 parcel sources and 2,512 downstream links. Selection weights are uniform within the eligible set. Each local `parcels.gpkg` stores the eligible `pid,cps` pairs in `field_eligibility_cover` (340). The stochastic statistical package also supplies `field_eligibility_mixed` (329, 340, 590). A missing pair prevents placement. It leaves source loads and drainage intact.

| Field placement decision | Parcels | Clipped area (ha) |
|---|---:|---:|
| Eligible crop-dominant sites | 2,433 | 48,017.37 |
| Exclude crop-dominant sites with simulated feedlots | 2 | 16.40 |
| Exclude pastureland | 76 | 694.95 |
| Exclude forest | 28 | 235.14 |
| Exclude urban | 24 | 266.50 |
| Total modeled sources | 2,563 | 49,230.36 |

Both PLET `input_land_cover` tables identify 2,435 parcels with dominant 2024 NLCD class 82 (cropland). The four packages have matching parcel IDs and geometries. Hosts 1 and 3 each include an illustrative 0.05 ha feedlot, so the examples exclude both entire parcels from field BMP placement. AFO loads and manure allocation remain separate.

**Area limitation.** The stored class identifies the largest land-cover share. The source packages omit pixel fractions. The `parcel_huc.area_fraction` field measures spatial overlap with a drainage unit. It cannot identify crop acreage. The examples assume full-host treatment and pricing on the remaining crop-dominant parcels, so 48,017.37 ha is a modeled host area and may overstate cropped area. For site-specific decisions, intersect current crop and field boundaries, exclude unsuitable or mixed hosts, or subdivide parcels and reconcile their loads and connectivity before generating inventories. Overlapping practices on one host do not add new hectares.

The tables ship ready to run. To regenerate them offline from the included classifications and AFO records, run the following from the repository root. The first command updates the four local packages in place. It verifies matching land cover, parcel IDs and geometries before writing. Regenerate inventories after changes.

```bash
python utils/create_east_fork_eligibility.py examples/east_fork
python -m pytest scripts/test_east_fork_eligibility.py
```

The check covers each parcel and eligible pair, all original downstream links and all 70,210 placements in the study-selected inventories. It compares the treated host and cost quantity against the clipped parcel area. The repeated scientific evaluations of a single inventory share those placements.
