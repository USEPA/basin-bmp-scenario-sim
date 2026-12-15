# How much pollutant mass can a BMP affect?

Use the optional `bmp_exposure` list in the annual formulation YAML when the
efficiency is conditional on the mass that reaches or responds to a BMP.
Omitting the list preserves the original response calculation. Unmatched
sources, practices, pollutants and pathways keep their original coefficients
with no extra multiplier. Neither case establishes that all mass contacted
a practice.

## Define the denominator before sampling

| Practice | Required `efficiency_basis` | Meaning of `fraction` |
|---|---|---|
| Filter strip, grassed waterway or wetland | `conditional_on_contact` | Share of the contributing pathway mass that passes through the treatment. |
| In-field practice | `conditional_on_susceptible_mass` | Share of the contributing pathway mass that can respond to this management change. |

For example, a nutrient management change might affect recently applied
phosphorus while leaving legacy phosphorus unaffected. A whole-field
reduction measured across both sources already includes that limitation.
Only apply an additional fraction when the coefficient describes the
susceptible portion. The same reasoning applies to hydraulic bypass.
A single net reduction estimate cannot identify both exposure and efficiency.

The following settings illustrate the syntax. The values are hypothetical.

```yaml
bmp_exposure:
  - cps: 412
    pollutant: TN
    pathway: surface
    efficiency_basis: conditional_on_contact
    fraction: 0.25
  - cps: 340
    pollutant: TN
    pathway: surface
    efficiency_basis: conditional_on_susceptible_mass
    fraction:
      zero_probability: 0.2
      mean_when_positive: 0.6
      concentration: 12
```

Each rule names an active CPS, pollutant and pathway. Direct feedlot
practices have their own source accounting and cannot use these rules.
The formulation determines the available pathways. PLET/RUSLE retains
its native surface and subsurface calculations.

## Specify a fixed fraction or a distribution

A number from 0 through 1 sets the exposed mass fraction directly. A
mapping instead specifies a probability of zero exposure and a beta
distribution for the positive fraction.

- `zero_probability` ranges from 0 to 1. It describes no hydraulic contact
  or no susceptible mass. Keep establishment failure in `bmp_fail_rate`
  and apply it only to coefficients conditional on successful operation.
- `mean_when_positive` is strictly between 0 and 1. In the example, the
  unconditional expected fraction is `(1 − 0.2) × 0.6 = 0.48`.
- `concentration` is positive. For mean μ and concentration κ, the two
  beta shapes are μκ and (1 − μ)κ. Larger κ reduces conditional spread.

With a fixed `landscape_seed`, each source, host and pathway retains its
exposure draw across inventories, response settings and replicates. With
no landscape seed, draws use the current scientific realization. Hydraulic
rules share the zero-event uniform and positive-fraction random stream
across constituents and interception practices on the same route. Equal
parameters give equal contact fractions there. Susceptibility also depends
on the practice and pollutant. Neither input order nor placement order
enters the draw. A placement's incoming mass can still change after
earlier treatments.

## Override individual contributions

The optional `source_pid` identifies the parcel exporting the mass and
`host_pid` identifies the BMP location. Quote IDs to preserve leading zeros.
For a local practice the two IDs refer to the same parcel. Wetlands can
also treat modeled upstream sources. A source-specific rule cannot add a
parcel to a wetland's physical contributing area.

```yaml
bmp_exposure:
  - cps: 656
    pollutant: TP
    pathway: surface
    efficiency_basis: conditional_on_contact
    fraction: 0.8
  - cps: 656
    pollutant: TP
    pathway: surface
    source_pid: "P2"
    host_pid: "P1"
    efficiency_basis: conditional_on_contact
    fraction: 0
```

Here P2 must drain to P1. The exact pair takes precedence over a rule
with only one ID, which takes precedence over the general rule. Duplicate
rules and ambiguous source-only and host-only matches are errors. Supply
a specific pair to resolve an overlap. Use a general rule and overrides
when a whole group of fields shares a conditional efficiency.

## Reconcile the mass

For 100 kg/yr on a pathway and a physical design covering 60%, the design
mass is 60 kg/yr. A contact fraction of 0.25 exposes 15 kg/yr and bypasses
45 kg/yr. The 40 kg/yr outside the design stays separate. A conditional
efficiency of 0.4 at full performance removes 6 kg/yr, leaving 94 kg/yr on
the original pathway. A negative efficiency increases export. Changing
exposure leaves enrollment, design, costs and downstream delivery factors
unchanged.

With diagnostics enabled, the `bmp_exposure` table records configured
contributions by placement, source, host, pollutant and pathway. All
masses below are annual source masses before downstream delivery.

- `eligible_kg_yr = outside_design_kg_yr + design_kg_yr`
- `design_kg_yr = exposed_kg_yr + bypassed_kg_yr` for contact.
  Susceptibility uses `unaffected_kg_yr` in place of bypass.
- `removed_kg_yr = exposed_kg_yr × efficiency_after_failure`
- `residual_kg_yr = eligible_kg_yr − removed_kg_yr`

Use the ratio of summed exposed mass to summed design mass for a
mass-weighted fraction when the denominator is positive. Existing treated
mass and treatment exposure summaries continue to describe design
coverage. Keep each placement's balance separate when stacking practices,
since later placements receive the remaining mass.
