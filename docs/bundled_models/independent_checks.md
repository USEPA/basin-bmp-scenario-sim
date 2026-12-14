# Independent checks of annual pollutant loads

Run the [seven synthetic cases](../../tests/test_independent_science_checks.py)
from the repository root after [installation](../../readme.md#install).

```bash
python -m pytest tests/test_independent_science_checks.py
```

The checks exercise fixed inventories through both annual evaluators. The
expected masses below come from arithmetic in physical units. The test stores
them as constants so a change in a production conversion or equation cannot
also update the expected answer. They verify the [specified annual equations](model_overview.md#annual-equations-and-units).
Agreement with an independent EPA PLET run and agreement with observations
remain open.

## Two acres of cropland

The field covers 8,093.7128448 m² (0.80937128448 ha). The hydrologic soil
group is B. An event brings 2 inches of rain. Four rainy days and a runoff-day
fraction of 0.5 give two effective events per year.

- Curve number 80 gives storage of `1000 / 80 − 10 = 2.5` inches. Set the
  initial abstraction ratio explicitly to 0.2, giving 0.5 inch of abstraction.
- Runoff per event is `(2 − 0.5)² / (2 − 0.5 + 2.5) = 0.5625` inch.
  Annual runoff is 1.125 inches. The separate infiltration estimate is
  `0.25 × 2 × 2 = 1` inch/year.
- One inch of water at 1 mg/L contributes
  `0.0254 × 8093.7128448 × 1000 × 10⁻⁶ = 0.20558030625792` kg.
  Runoff TN and TP concentrations are 4 and 1 mg/L. Groundwater TN and TP
  concentrations are 2 and 0.5 mg/L.
- Gross sheet and rill erosion is `R × K × LS × C × P = 100 × 0.2 × 1 × 0.1 × 0.5`,
  or 1 US short ton/acre/year. Applying a sediment delivery ratio of 0.25 gives
  `1 × 2 × 0.25 × 2000 × 0.45359237 = 453.59237` kg/year of sediment.
  A deliberately large runoff TSS concentration of 999 mg/L must add zero mass
  when RUSLE supplies TSS.
- Delivered sediment carries 0.2% nitrogen and 0.05% phosphorus before
  enrichment. Multiply the sediment mass by the respective fraction and an
  enrichment ratio of 2.

All columns below are field masses in kg/year before BMPs or further transport.
The surface pathway combines the first two columns.

| Pollutant | Runoff chemistry | Sediment contribution | Total surface | Subsurface |
|---|---:|---:|---:|---:|
| TN | 0.92511137816064 | 1.81436948 | 2.73948085816064 | 0.41116061251584 |
| TP | 0.23127784454016 | 0.45359237 | 0.68487021454016 | 0.10279015312896 |
| TSS | 0 | 453.59237 | 453.59237 | 0 |

The statistical input divides each of the last two columns by 0.80937128448 ha
to obtain kg/ha/year. Both formulations share treatment and routing code, so
their agreement alone would provide no independent check of those operations.

## Consecutive treatments and transport

Apply CPS 340 to the entire field, then CPS 393 to a quarter of the field.
The filter strip occupies `90 × 3.048 = 274.32` m². Its treated area is
`0.25 × 8093.7128448 = 2023.4282112` m². The following nominal fractions
are synthetic and serve to distinguish pollutant and pathway responses.

| Practice | TN surface / subsurface | TP surface / subsurface | TSS surface / subsurface |
|---|---:|---:|---:|
| 340 | 0.50 / 0.10 | 0.25 / 0.20 | 0.40 / 0 |
| 393 | 0.40 / 0 | 0.80 / 0.40 | 0.60 / 0 |

For each pathway, multiply its remaining mass by
`1 − treated fraction × performance × nominal efficiency` at each step.
Performance is 1 for normal operation and 0.5 when both practices are forced
to fail with half their efficiency retained.

The two modeled transport stages are field to stream and stream to outlet.
The case assigns distinct, additional losses at each stage. Apply
`0.8 × 0.75 = 0.60` to TN and TP, including their sediment-bound components,
and `0.5 × 0.7 = 0.35` to TSS. For instance, nominal final TN export is
`0.60 × (2.73948085816064 × 0.5 × 0.9 + 0.41116061251584 × 0.9)` kg/year.

| Outlet kg/year | Untreated | Nominal 340 | Nominal 340 + 393 | Half 340 | Half 340 + 393 |
|---|---:|---:|---:|---:|---:|
| TN | 1.890384882405888 | 1.0438709882067456 | 0.9616865624619264 | 1.4671279353063168 | 1.4054896159977024 |
| TP | 0.472596220601472 | 0.3575308700449728 | 0.29095862338616832 | 0.4150635453232224 | 0.37633252492538208 |
| TSS | 158.7573295 | 95.2543977 | 80.966238045 | 127.0058636 | 117.48042383 |

The test checks each signed change as current minus preceding outlet mass.
The corresponding positive removal at the field, multiplied by the transport
fraction, must equal the decrease at the outlet.

## Initial abstraction and zero sediment delivery

With no practices and a sediment delivery ratio of zero, vary the event depth.
At 0.25 and 0.5 inch the annual runoff is zero. At 1 inch it is
`2 × 0.5² / (0.5 + 2.5) = 1/6` inch. The corresponding annual infiltration
depths are 0.125, 0.25 and 0.5 inch. Recompute dissolved masses using the
concentrations and conversion above. Groundwater nutrients still reach the
outlet in all three cases. TSS and both sediment-bound contributions vanish,
and the empty inventory leaves each outlet mass unchanged.

## Scope of an external comparison

The [East Fork workbook](../../examples/east_fork/plet_rusle/reference/EastFork_plet_inputs.xlsx)
contains 25 input and reference sheets. It includes 18 watershed land-use rows,
a header-only `BMPs and Efficiencies` sheet and separate urban BMP inputs.
It supplies no independent pollutant load results. The retained East Fork
[run manifest](../../outputs/east_fork_evaluation/run_manifest.json) identifies
this package's annual evaluator. The [Appendix C utility](../../utils/compare_plet_appendix_c.py)
uses the production load and diagnostic functions to construct its reference.
Neither supplies an external benchmark.

Account for these choices before interpreting differences with any future EPA run.

- East Fork assigns [reconstructed rainfall and HUC inputs](../../examples/east_fork/plet_rusle/rebuild.md)
  to individual parcels. Representative-event runoff is nonlinear in event depth
  and curve number. Match the forcing, abstraction, urban mix and aggregation
  scale before comparing annual averages.
- The example covers 2,563 parcels representing 38.03% of the domain and two
  illustrative [animal operations](animal_feeding_operations.md) with mass-based
  manure allocation. It has no separate source terms for septic systems,
  illegal wastewater, gullies or streambanks. Match areas and sources explicitly.
- The examples use [unit delivery or a separate HUC sensitivity](../../examples/east_fork/delivery.md).
  Align the drainage scale and accounting point for sediment and attached
  nutrients. Applying an outlet loss again downstream would count it twice.
- Inventory order, fractions of residual pathway loads and failure draws
  affect treatment. Start with an untreated deterministic case, then compare
  a single equivalent practice before considering combined scenarios.

A reproducible comparison needs the external model version, matching inputs
and exported annual results by area, source and pollutant. Compare runoff,
infiltration, dissolved loads, soil loss, delivered sediment, attached nutrients
and BMP reductions separately wherever those outputs exist. Convert all masses
to kg/year at the same accounting point. Report unresolved differences and
unavailable components. A monitoring comparison also needs coincident source
coverage, reporting location, period and defensible observed annual loads.
