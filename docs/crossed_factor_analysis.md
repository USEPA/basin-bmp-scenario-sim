# How much does placement matter on a given landscape?

With a crossed parameter such as `landscape_seed`, evaluate every inventory on
every landscape and reuse the same ordered set of shared response draws on each
landscape. The framework also supports other integer-valued factors. Each level
receives the same weight in the finite grid.

For example, this block requests three landscapes and two response draws for
each. With ten inventories it gives 10 × 3 × 2 × 4 = 240 evaluations. It belongs
in an evaluation definition whose model accepts both parameters.

```yaml
experiment:
  parameter_sets: 6
  replicates: 4
  parameter_draws:
    landscape_seed:
      classification: epistemic
      distribution: crossed
      values: [41, 53, 67]
    response_seed:
      classification: epistemic
      distribution: seed
```

Parameter sets 1–2 use landscape 41, sets 3–4 use 53, and sets 5–6 use 67.
The first response draw recurs in sets 1, 3 and 5. The second recurs in sets
2, 4 and 6. Inspect `sampled_parameters` in the run manifest to verify pairings.
The evaluator defines which processes use each seed. Other processes can still
vary across individual evaluations.

## Read the results

For each metric, location and quantity, look for `crossed_factor_variance` next
to the [four-component partition](uncertainty_analysis.md). The online summary
places it under `metrics`, including for summary-only retention. In a decision
report, use each strategy's `metrics` for summary analysis or
`uncertainty_metrics` for retained-record analysis. A variance plot for a crossed
factor displays the finer partition.

- **Inventory** measures differences between plans after averaging all shared
  draws and conditional replicates.
- **Factor, response set and their interaction** split the variation between
  parameter sets. The response set groups all remaining outer parameters.
- **Factor × inventory, response × inventory and the three-way interaction**
  split the original parameter-set × inventory interaction. For example, a
  large factor × inventory share suggests that the relative performance of
  plans varies with the assumed landscape.
- **Within combination** measures variation among replicates at fixed inventory,
  factor and response set.

These eight population variances sum to the original total, up to rounding.
Shares are undefined for a constant grid. An axis with one observed level
cannot reveal variation along that axis.

## Compare plans while holding the map fixed

For each map, average each inventory's outcomes over response sets and
replicates. Compute the variance of those averages across inventories using
the number of inventories as the divisor. The arithmetic mean of those
variances across maps is `mean_within_factor_inventory_variance`. It equals
the sum of the inventory and factor × inventory components.
`rms_within_factor_inventory_sd` takes the square root, restoring the metric's
units. This number summarizes two components that are already counted.

These calculations describe the simulated grid. With few replicates,
conditional variation can inflate apparent differences between cell means.
Compare larger runs and independent repeats before interpreting the shares.
Treat uncalibrated scenarios separately when equal weighting has no scientific
basis.
