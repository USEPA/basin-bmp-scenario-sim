# East Fork PLET inputs

## Rebuild and check the distributed packages

After [installation](../../../readme.md#install), run these commands from the repository root with a new output directory.

```bash
python -m utils.rebuild_east_fork_plet outputs/rebuilt_plet
python -m pytest scripts/test_water_quality_integration.py -k effective_inputs
```

The first command writes `deterministic/huc_parameters.gpkg`, `stochastic/huc_parameters.gpkg` and `rainfall_reconstruction.csv` under the chosen directory. The second rebuilds in temporary storage and compares the actual distributed parameter tables and effective parcel chemistry. Compare scientific rows because GeoPackage creation timestamps can vary.

The [offline rebuild](../../../utils/rebuild_east_fork_plet.py) reads the retained HUC polygons and [East Fork workbook](reference/EastFork_plet_inputs.xlsx) (SHA-256 `8ae5ebb0069f3eff95f332215f96c51eb5d4b7149a162b3674ba888097b69fba`). It extracts the climate, soil group, erosion, soil nutrient and water chemistry tables afresh. The deterministic tables supply the centers for the stochastic sensitivity ranges. The HUC-specific urban category inputs remain fixed.

The original parcel and domain packages supply the landscape, assignments, class lookups, eligibility and local overrides. The rebuild leaves those files intact. HUC values take priority over generic parcel defaults. A conflicting parcel-specific concentration row triggers review. Of 2,563 parcels, 143 have less than 75% of their area inside their assigned HUC. Each inherits one HUC's forcing without spatial blending. This overlap statistic measures HUC membership only.

## Effective chemistry

Entries are TN / TP in mg/L. The new pairs give both deterministic inputs and stochastic medians. Earlier packages assigned groundwater values to surface runoff and zero to groundwater.

| Dominant class | Parcels | Earlier surface | Current surface | Current groundwater |
|---|---:|---:|---:|---:|
| Cropland | 2,435 | 1.44 / 0.063 | 1.90 / 0.30 | 1.44 / 0.063 |
| Pastureland | 76 | 1.44 / 0.063 | 4.00 / 0.30 | 1.44 / 0.063 |
| Forest | 28 | 0.11 / 0.009 | 2.42 / 0.21 | 0.11 / 0.009 |
| Urban | 24 | 1.50 / 0.063 | Nine category calculations | 1.50 / 0.063 |

Table 7 supplies the nonurban runoff concentrations and Table 7a supplies groundwater. All 18 HUCs report zero manure months on cropland and pasture. The example accounts for AFO manure separately. The 2,539 nonurban parcels use RUSLE for sediment production. Their zero surface TSS concentration placeholders do not suppress RUSLE. No parcel uses the workbook's undefined `user_defined` curve numbers.

All 24 urban parcels use soil group B. Their nine categories per HUC combine the workbook land-use shares, curve numbers, impervious fractions and event mean concentrations. Runoff is calculated separately in each category. Groundwater uses the pervious fraction of 0.4565. The urban calculation excludes the generic RUSLE fallback. This changes deterministic urban background TSS from 9,273,677.49 to 86,126.73 kg/yr at unit delivery. The [integration checks](../../../scripts/test_water_quality_integration.py) independently compute the category loads.

## Rainfall review

The workbook supplies event depth, annual precipitation and rainy days. It identifies only the ratio of the rainfall correction to the runoff-day fraction. The reconstruction searches 0.001 increments and retains the original selections. Sixteen HUCs have one matching pair on the specified grid. Two have **31 valid pairs each**, all with a ratio of 2. The nearest four HUCs with unique grid solutions inform the selected pairs through inverse-distance weighting of their centroids.

| HUC12 | Assigned parcels | Rainfall correction | Runoff-day fraction | Effective days/yr | Days/yr across valid pairs |
|---|---:|---:|---:|---:|---:|
| 050902021005 | 232 | 0.870 | 0.435 | 65.48 | 63.22–67.74 |
| 050902021101 | 281 | 0.874 | 0.437 | 66.50 | 63.91–68.48 |

Both sets of candidates range from (0.840, 0.420) to (0.900, 0.450). Effective days equal rainy days times the runoff-day fraction. The spread affects annual runoff and infiltration even with the same event depth. Independent forcing records would be needed to select the actual factors. The stochastic envelopes vary event depth, rainy days and the runoff-day fraction independently. They describe sensitivity and need not satisfy the fixed rainfall identity in every draw.
