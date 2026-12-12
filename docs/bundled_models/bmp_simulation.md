# BMP simulation

[Repository overview](../../readme.md) | [Annual formulations](model_overview.md)

Both bundled formulations apply BMP responses to the current parcel/pathway
loads. The evaluator takes the inventory's supplied placements and physical
designs in their recorded order. [Inventory generation](../standalone_generation.md)
defines how those designs and placements were selected; the scientific model
then calculates their consequences.

## Response, treatment and failure

For current pathway load rate `L`, treated fraction `f` and sampled efficiency
`e`, the response is

```text
L_new = L_old × (1 - f × e)
```

Efficiency is signed, so negative values increase loading. Statistical mode
requires an efficiency for every active CPS/pollutant/pathway combination.
PLET requires correctly labeled `surface` efficiencies. Missing or unusable
correctly labeled `subsurface` efficiencies become zero and are logged.

Treated fractions follow the practice's physical geometry and contributing
area. In-field practices, grassed waterways and wetlands therefore need not
act on the same fraction of a parcel's load. The inventory explicitly records
their dimensions and treated fractions. Scientific evaluation validates those
meanings and uses them without new physical design draws.

Optional failure uses a placement-level draw. For example,
`bmp_fail_rate: 0.25` gives each placement a 25% failure probability, and
`bmp_fail_reduction: 0.25` makes a failed BMP retain 25% of its sampled
efficiency. The multiplier applies to all pathways for that placement.

## Serial stacking

Each BMP acts on the load remaining after previous BMPs. Two fully applied
50% reductions leave `100 × 0.5 × 0.5 = 25`, giving a 75% total reduction.
This interaction assumption must agree with how the efficiency inputs were
estimated. The model evaluates scientific response and outlet changes at each placement
before proceeding to the next; costs remain the inventory's recorded values.

## Parcel connectivity and wetlands

The acyclic `parcel_down(pid, pid_down)` graph gives at most one immediate
recipient per source. Its reverse adjacency identifies the full upstream
catchment. This is whole-parcel connectivity, without split routing. See
[connectivity preparation](create_parcel_down.md) and the
[structural schema](input_output_reference.md#parcel-geopackage).

During physical wetland design, treatment starts with the host and proceeds
through every reachable upstream parcel by increasing graph distance, with
ascending PID order for ties. Each parcel contributes once. Traversal ends
when the treatment area is filled or the network is exhausted, preserving
partial treatment of the last parcel. The hydrologic universe includes
parcels excluded from random BMP placement. The resulting inventory records
exactly which parcels and fractions the evaluator must treat.

### BMP removal and outlet-delivered reductions

The wetland host determines **where** treatment can affect a measured
load. Each contributing parcel determines **how much** of its load reaches
that gauge. Both annual formulations use the same rules.

- For a treated source `p` and wetland host `h`, apply the wetland only
  at outlets shared by `p` and `h`. A gauge listed for the source alone
  keeps the source's load before that wetland.
- A local field practice affects all mapped outlets of its host. At each
  outlet it acts on the remaining mass in each pathway, even when a
  downstream wetland has already removed the entire load there.
- Wetlands in series each act on remaining mass at and below their own
  locations. Their effects can differ at an intermediate gauge. The
  treatment fractions, efficiencies and failure outcomes come from the
  same realization at every gauge.
- Direct feedlot discharge remains separate from field treatment. Changes in
  manure collection affect the receiving field's eligible load at each gauge.
  A downstream wetland can fully intercept the increment while an upstream
  gauge still measures it.

For example, two one-hectare parcels each generate 12.50 kg TN/year and
delivery is 100%. An upper gauge receives only the upstream parcel. A
wetland on the downstream parcel removes 30% of both parcels' total TN.
The lower gauge receives both parcels after treatment.

| Gauge | Baseline (kg TN/year) | Signed change (kg TN/year) | Scenario (kg TN/year) |
|---|---:|---:|---:|
| Above the wetland | 12.50 | 0.00 | 12.50 |
| At or below the wetland | 25.00 | −7.50 | 17.50 |

The evaluator retains separate pathway rates only for source–outlet pairs
that bypass a downstream wetland. For parcel `p`, outlet `o` and pollutant
`k`, let `L[p,o,k]` be the source load rate after the treatments applicable
at that gauge. For the annual timestep `Δt = 1 year`,

```text
ΔM[p,o,k] = (L_before[p,o,k] - L_after[p,o,k]) × area_ha[p] × Δt
ΔM_delivered[o,k] = Σ[p with (p,o) in parcel_outlets] ΔM[p,o,k] × D[p,o,k]
```

`D` is the source parcel's `sdr_f_to_s × sdr_s_to_o` for TSS and
`ndr_f_to_s × ndr_s_to_o` for other pollutants. Positive delivered removal
appears as a negative signed change in placement impacts. Baseline plus the
sum of signed changes reproduces each outlet's final load. The same
source–outlet rates supply the scenario and each point in the trajectory.

Parcel diagnostics and `removed_mass_{pollutant}_kg` describe mass before
delivery with all applicable treatments along the complete flow path.
Each source counts once in that accounting. Use the outlet results and
trajectory for intermediate gauges. Summing parcel diagnostics at an
upstream gauge would incorrectly include downstream treatment.

The cumulative outlet reduction is the negative of the scenario-minus-baseline
change. Curve reporting may divide it by a positive modeled baseline, supplied
outlet mean or requested reduction target. Those denominators answer different
questions and are labeled separately. They do not change the delivery calculation.

Wetland response is attributed to contributing parcels and then passed through
their delivery coefficients. This accounting does not explicitly simulate
transport into a wetland, treatment there and transport to an outlet. The graph
selects eligible contributing parcels and complements the delivery factors.

## Physical costs and stopping conditions

The physical strategy samples each additive cost component, scales it by its
realized area, length or project quantity, and saves the total in the inventory.
Feature-based facilities use their own supplied footprint and length. Generation
also applies the selected placement-count and budget limits before scientific
evaluation. See the [generation contract](../standalone_generation.md#strategy-configuration).

The evaluator accepts the completed inventory and preserves its costs, including
unknown costs. It applies every supplied placement; it does not stop the
scientific calculation when a reporting budget is reached. Budget curves
summarize the original inventory prefix or specified attribution. A different
budget-constrained or reordered plan requires its own physical inventory.

Predicted reductions remain conditional on baseline loads, response
distributions, treatment geometry, failure, placement order and delivery
assumptions. They do not mechanistically resolve BMP biogeochemistry or
hydraulic behavior through time.
