# Reusing field loads across inventories

The statistical and PLET/RUSLE formulations support two optional seeds. Each must be an integer from 0 through 18446744073709551615. Supply fixed values in the formulation YAML or via the evaluator's parameters. The evaluator parameters override the formulation. Omit both to reproduce the existing per-evaluation streams.

```yaml
# In evaluation.yaml, alongside the factory and metrics
parameters:
  landscape_seed: 712
  response_seed: 91
```

For multiple maps, use the [crossed parameter design](../crossed_parameters.md) instead of fixing the same names in evaluation parameters. The runner records each map and response seed in the sampled parameter table. The model derives the same field values by key on every evaluation. It never reuses a field's remaining mass after treatment in another inventory.

| Setting | Shared across the run for each seed | Still specific to each evaluation |
|---|---|---|
| `landscape_seed` | Statistical parcel loads, or native PLET/RUSLE environmental, runoff, erosion and concentration draws | Animal populations, management, allocation and manure additions |
| `response_seed` | One efficiency profile per practice and pollutant, including its pathway effects, shared over installations | Failure and recovery events on individual placements |

For a field selection comparison, change the inventory with both seeds fixed. If a full baseline includes animal sources it can still vary. To isolate placement, also fix those inputs and disable transient failures or estimate their conditional mean. An unknown landscape is a possible spatial pattern of long-term rates. It has no calendar-year meaning.

## Which parcels share one value?

The location of the input distribution controls **spatial sharing**. The landscape seed controls **persistence across evaluations**. For statistical load rates a wildcard row in the parcel package gives each parcel an independent draw from the same distribution. A domain default can share one draw over the domain. A HUC-level default can share one draw within the HUC. Explicit parcel overrides and existing sample groups keep their original scope. Use named groups to compare independent, grouped and regional patterns. These groups do not estimate a continuous distance correlation.

To audit the map, request `diagnostics: true` and detailed retention. When a landscape seed is set, `background_pathways` records the pre-manure, pre-treatment parcel, pollutant, pathway, seed, rate (kg/ha/yr), mass (kg/yr) and mass fraction. A zero total has no defined mass fraction. Compare records by parcel, pollutant and pathway, excluding the inventory ID. Record the input package and software versions alongside seeds for replay.

## Sensitivity to within-group variation

For statistical loads, `load_group_probability` in the formulation YAML can relax the assumption that every member of an existing sampling group has exactly the same rate. It applies to grouped background load rows only. Unlabelled parcel rows still draw independently. Use the existing HUC input scope to represent neighborhoods if the selected hydrologic units are appropriate.

- Omit the option or use `1` to preserve the declared shared draws. Use `0` for independent draws from those same distributions.
- With `load_group_probability: 0.7`, each parcel uses its group draw with probability 0.7 and an independent local draw otherwise. For a given pollutant and pathway, two members of the same group both use the common draw with probability 0.49. When the group has a common distribution with positive finite variance, the resulting pairwise correlation over maps is 0.49.
- The choice is keyed separately for each parcel and load variable and persists with the landscape seed. The method preserves the original marginal distribution and can produce exact ties. It is a sensitivity test for group sharing. It does not infer proximity, generate a smooth spatial surface or estimate a correlation length.
