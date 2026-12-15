# How much load follows each pathway?

The statistical annual formulation can vary the pathway allocation of a
parcel's **aggregate background load**. The model draws the total once.
It then partitions that mass before any BMP is applied. Contributions
from animal operations retain their own accounting.

## Configure a sensitivity case

Add the following settings to the formulation YAML for a study with
aggregate rates and three pathways in the BMP efficiency table. This
illustration assumes the domain includes parcel 42. Omit `by_pid` to
sample all parcels.

```yaml
pollutant_load_rate_pathway_fractions:
  TN: {surface: 0.30, shallow subsurface: 0.40, deep subsurface: 0.30}
  TP: {surface: 0.30, shallow subsurface: 0.40, deep subsurface: 0.30}
  TSS: {surface: 1.0, shallow subsurface: 0.0, deep subsurface: 0.0}

pathway_uncertainty:
  TN:
    surface_concentration: 20
    shallow_given_subsurface_concentration: 12
    by_pid:
      "42": {surface: 0.20, shallow_given_subsurface: 0.60}
  TP:
    surface_concentration: 8
```

- The existing fractions supply the means. A shared control map also
  works. Omit `pathway_uncertainty` to retain the original fixed splits.
- Each **concentration** is the sum of two beta distribution shape
  parameters. It must be positive and finite. A larger value produces
  less variation. Here the concentrations are illustrative assumptions.
- Omit either concentration to hold its conditional fraction fixed.
  TP above keeps a 4 to 3 shallow-to-deep ratio on the subsurface mass.
  The omitted TSS entry retains the original surface-only allocation.
- A `by_pid` entry fixes both fractions for that pollutant and parcel,
  overriding stochastic draws. Parcel 42 receives 20% surface TN, 48%
  shallow and 32% deep. The two input values must each be in [0, 1].
  Overrides cannot direct mass into a pathway with a zero control share.
- Declare these settings only for aggregate statistical rates with
  surface, shallow subsurface and deep subsurface pathways. Explicit
  pathway rates and PLET/RUSLE already determine pathway loads separately.

## How the draws work

Let `s` denote the surface share and `q` the shallow share **of subsurface
mass**. For the TN controls above, the means are 0.30 and 4/7. For a
mean `m` and concentration `k`, draw from `Beta(m × k, (1 − m) × k)`.
Endpoints 0 and 1 stay fixed. The model uses independent streams for
the two draws. For an aggregate load of 100 kg/yr the pathway masses are

| Pathway | kg/yr |
|---|---:|
| Surface | 100 × s |
| Shallow subsurface | 100 × (1 − s) × q |
| Deep subsurface | 100 × (1 − s) × (1 − q) |

These sum to 100 for every draw. Independence preserves the control
means across draws. A finite map or fixed parcel overrides can change
the realized mass-weighted shares.

The landscape seed, parcel ID, pollutant and component identify each
random draw. With no landscape seed the annual evaluation seed controls
the split. Reusing a landscape seed across inventories holds the fractions
fixed even when BMP effectiveness is resampled. Fields sharing a total
load through `sample_group` still draw independent pathway allocations.

With diagnostics enabled, inspect the `background_pathways` table for
the actual parcel rates, annual masses and mass fractions before BMPs
and manure additions. Zero totals have an undefined mass fraction.

The fractions describe pollutant mass. A mapped drained area, share of
water flow, treatment contact and downstream delivery each have different
denominators. Verify field-level pathway assumptions with appropriate
measurements before interpreting a targeting comparison.
