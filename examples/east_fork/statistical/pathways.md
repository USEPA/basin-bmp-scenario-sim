# East Fork statistical background pathways

Both statistical parameterizations draw a single annual background load
rate for each parcel and pollutant. The two `formulation.yaml` files
partition those rates using [pollutant-specific fractions](../../../docs/bundled_models/input_output_reference.md#statistical-background-pathways).

| Constituent | Surface | Shallow subsurface | Deep subsurface | Fixed total (kg/ha/yr) |
|---|---:|---:|---:|---:|
| TN | 30% | 40% | 30% | 25 |
| TP | 30% | 40% | 30% | 1.3 |
| TSS | 100% | 0% | 0% | 250 |

The nutrient splits remain illustrative assumptions. The sediment case
assigns all background TSS to surface transport. A subsurface sediment
case would require evidence for a mechanism such as preferential flow
into drains and a defensible fraction for that pathway. These percentages
partition parcel loads before BMP treatment. Delivery from the field to
the stream and from the stream to the outlet is separate. Feedlot and
manure sources enter through the animal operation model.

For a fully treated hectare, the deterministic cover crop TSS efficiencies
are 60%, 15% and 0% in table order. With the former common split, removal
was 75 × 0.60 + 100 × 0.15 + 75 × 0 = 60 kg/yr. With the surface-only
case, removal is 250 × 0.60 = 150 kg/yr. Each calculation starts with
250 kg/yr. The change in response comes from the pathway assignment.
Subsurface efficiency rows remain in the input table for coverage and
multiply zero background TSS in this case.

Run the following from the repository root to check both parameterizations.

```bash
python -m pytest scripts/test_east_fork_pathways.py
```

The check isolates background loads on all 2,563 parcels at scientific
seed 42. It compares each nutrient pathway with the original shared split
and checks that each TSS surface rate equals the prior total within
floating-point precision. The original aggregate load distributions and
random stream identities remain in use.
