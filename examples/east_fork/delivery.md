# East Fork source balance and delivery sensitivity

Outlet 1 represents 2,563 parcel sources covering 49,230.36 ha of a 129,457.25 ha domain (38.03%) and two illustrative animal operations. All TN reduction targets apply to this modeled subset. The remaining domain lacks a complete source budget. A whole-watershed comparison requires matching sources and monitoring locations.

## Reproduce the comparison

After [installation](../../readme.md#install), run the following from the repository root with a new output directory.

```bash
python -m scripts.east_fork_balance outputs/east_fork_balance
```

The [comparison script](../../scripts/east_fork_balance.py) uses the first inventory of the deterministic statistical [cover crop strategy](statistical/deterministic/strategies/cover_20.yaml) for every evaluation. Its 20 placements cover 393.39 modeled ha and cost $37,371.69. The generation base seed is 42. Each evaluation starts with NumPy generator seed 1234. The stochastic cases illustrate one draw. The comparison holds the inventory constant to isolate scientific responses. Each study's own inventory selection, decision budget and uncertainty experiment are separate.

- `source_balance.csv` contains six cases and three pollutant rows per case. Mass columns are kg/yr. Background surface plus subsurface equals field background after removing feedlot footprints. Add field manure export and direct feedlot runoff to obtain the untreated baseline. Subtract BMP removal to obtain the scenario export. The script reconciles both against the actual outlet and BMP records.
- The erosion columns describe TSS from sheet and rill erosion and the TN or TP attached to it. The delivered erosion and urban surface columns are **subsets** of background surface mass. Adding them again would double count. Statistical inputs provide aggregate rates, so unobserved erosion and urban components are left blank. Statistical background splits use the configured fractions after accounting for animal sources.
- `huc_delivery.csv` gives the workbook acreage, drainage area in square miles and sensitivity ratio for each of 18 HUC12s. Keep the leading zero in the HUC ID when importing the CSV. The comparison works on temporary copies and leaves study inputs unchanged.

## Transport boundary

All distributed studies use the **unit delivery control**. Internal RUSLE delivery is one wherever RUSLE applies. Field-to-stream and stream-to-outlet coefficients are also one. This exposes gross source behavior and may greatly overstate export.

The **HUC area sensitivity** treats each workbook subwatershed as a separate drainage unit. It uses the workbook's total acreage for each HUC, including unmodeled land, as an illustrative drainage scale. Parcel area, summed selected cropland and the area of the entire East Fork domain would answer different questions. The 18 workbook areas span 14.89 to 42.69 square miles. All exceed 200 acres.

For each HUC, convert the workbook total from acres to square miles by dividing by 640. The [EPA PLET User's Guide, Appendix C, equations 20–23](https://www.epa.gov/system/files/documents/2024-10/user-guide-oct-24-update_final_508-full.pdf#page=53) gives the following large-area relation, using square miles in the power law.

```text
DR = 0.417662 × area_mi2^(-0.134958) − 0.127097
```

The resulting ratios range from 0.12455 to 0.16300. Each nonurban parcel inherits its assigned HUC's ratio. In this sensitivity the internal RUSLE step represents all assumed transport loss from eroded soil to the HUC outlet. It multiplies sheet and rill erosion once. The model calculates sediment-bound TN and TP from that delivered mass, soil percentages and enrichment. Further delivery factors stay at one. No additional downstream attenuation is assumed between HUC outlets and reporting outlet 1.

This lumped calculation cannot distinguish hillslope retention from stream deposition. It leaves groundwater, runoff chemistry, [category-based urban inputs](plet_rusle/rebuild.md), feedlots and manure unchanged. The statistical formulation lacks a separate RUSLE source. No HUC sediment adjustment is imposed on its aggregate rates. Both transport cases require local evidence before use in a watershed assessment.

## Deterministic checks

Rounded annual masses in kg/yr for the same cover crops and 38.03% modeled source area follow.

| Formulation and delivery | Pollutant | Baseline export | BMP removal | Scenario export |
|---|---|---:|---:|---:|
| Statistical, unit | TN | 1,231,040 | 3,540 | 1,227,500 |
| Statistical, unit | TP | 64,072 | 90 | 63,982 |
| Statistical, unit | TSS | 12,307,565 | 59,008 | 12,248,557 |
| PLET/RUSLE, unit | TN | 960,654 | 1,208 | 959,446 |
| PLET/RUSLE, unit | TP | 259,197 | 141 | 259,056 |
| PLET/RUSLE, unit | TSS | 362,311,580 | 291,387 | 362,020,193 |
| PLET/RUSLE, HUC area | TN | 462,129 | 402 | 461,727 |
| PLET/RUSLE, HUC area | TP | 67,265 | 32 | 67,232 |
| PLET/RUSLE, HUC area | TSS | 50,733,123 | 39,305 | 50,693,818 |

### Why the numbers change

- Replacing the former zero groundwater inputs adds 208,510 kg TN/yr and 9,125 kg TP/yr to the deterministic background after footprint displacement. Updated runoff chemistry and the urban calculation change surface loads at the same time. Category-based urban TSS falls from 9,273,677 to 86,127 kg/yr. This accounts for the change in unit-delivery TSS.
- With unit delivery, 223,131 kg TP/yr is sediment-bound. The HUC sensitivity delivers 31,199 kg/yr of that component. The roughly 191,932 kg/yr difference accounts for the entire change in baseline TP export. Neither scenario constitutes calibration against monitored loads.
- For the statistical cases, shifting TSS to [surface transport](statistical/pathways.md) leaves baseline mass unchanged. The fixed cover crops remove 59,008 kg TSS/yr compared with 23,603 kg/yr under the former shared split. These rates reflect the chosen pathway efficiencies.

Regenerate physical inventories after [eligibility](eligibility.md) changes and rerun scientific evaluations after changing the source inputs. Historical target counts can reflect different hosts, rates and costs.
