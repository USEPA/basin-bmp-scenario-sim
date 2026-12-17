# Independent study replications

Use an independent replication to estimate how much the answer would vary if you repeated the whole experiment with fresh random draws. The framework calls the whole experiment once per replication. An inner `experiment.replicates` draw keeps the same physical inventory and parameter set.

## Try the two-parcel recharge example

From the repository root, run the [replicated study](../examples/independent/replicated_study.yaml) with the [reference evaluator](../examples/independent/readme.md).

```bash
basin-bmp-run examples/independent/replicated_study.yaml outputs/replicated_study
basin-bmp-report outputs/replicated_study
```

The two strategies allow up to two placements or up to one. Both use the same parcels, practice and starting seed. In each replication, each strategy draws three inventories and evaluates them with three parameter sets and four conditional responses per combination. This gives 36 evaluations per strategy per replication. Four replications across both strategies give **288 evaluations and four independent observations for estimating precision**. Four repeats give only a rough estimate of precision.

Open `outputs/replicated_study/report/replication_estimates.csv`. Look for the row with `left=up_to_two`, `right=up_to_one`, metric `recharge_volume`, location `basin` and quantity `change`. A positive mean indicates that allowing two placements increased simulated recharge more on average. Both the mean and its Monte Carlo standard error (MCSE) are in m³. The recharge calculation is illustrative.

## Configure a study

Set the following at the top level of `study.yaml`. Only `count` is required. Use the strategy names declared in that study.

```yaml
independent_replications:
  count: 4
  comparisons:
    - left: up_to_two
      right: up_to_one
```

Omit the entire section to keep the ordinary study layout. A positive integer count fixes the number of complete repeats. An explicit count of one uses the replicated layout and leaves sample standard deviation and MCSE undefined. The report always includes each strategy separately. An optional comparison estimates **left minus right** within each replication. Both strategies must select the same inventory IDs. Omit `comparisons` for individual strategy estimates only. These estimates and standard errors describe sampling precision. The report does not perform a significance test.

For a crossed factor that contains random map seeds, add `redraw_crossed_seed: landscape_seed` inside `independent_replications`. Use the name of the existing `distribution: crossed` entry in the evaluation's `experiment.parameter_draws`. This setting preserves the number and crossing of levels while drawing fresh seeds. Leave it out for a fixed set of maps or categories. A draw with `distribution: seed` already varies with the evaluation seed.

| Input | Behavior across independent replications |
|---|---|
| Generated strategy, inline or file-backed | Draws new inventories. Strategies sharing a base seed keep a common inventory stream within each repeat. Different placement rules can produce different installations. |
| Saved `inventory_source` | Reuses the original inventory IDs, placements, designs and costs. Precision is conditional on those inventories. |
| Evaluation seed | Changes parameter draws and conditional response seeds while preserving the same design and shared scientific streams across strategies. |
| Fixed parameters, model inputs and unselected crossed factors | Remain fixed. External evaluators must use the supplied seeds for their own random draws. |

The first replication retains the original seeds. Later seeds depend on the original root, stream and one-based replication number. Changing the worker count or requesting more repeats in a fresh output directory preserves the initial sequence. The study checks for repeated random streams before starting.

If you want to include uncertainty in placement, use a generated strategy. Repeating a study that points to a saved inventory ensemble measures the variability that remains after fixing those placements.

## Interpret precision

For each metric, location and quantity, the framework computes one mean per complete replication. For a comparison it subtracts the two means within each replication, preserving their covariance. Let these differences be $d_1,\ldots,d_B$ for $B$ independent replications. For $B\ge2$,

$$
\bar d = \frac{1}{B}\sum_{b=1}^{B} d_b, \qquad
\mathrm{MCSE}(\bar d) = \sqrt{\frac{\sum_{b=1}^{B}(d_b-\bar d)^2}{B(B-1)}}.
$$

The same calculation applies to a single strategy using its replication means. Reusing a map, inventory or parameter set creates dependence among evaluations within a replication. Duplicating those evaluations cannot improve this estimate of precision. MCSE describes numerical sampling error under the modeled assumptions. A small MCSE gives no assurance that local cost, loading or performance assumptions are correct. A zero observed spread can occur with few repeats or fixed inputs.

## Results and recovery

- `study_plan.json` records the seed schedule, settings and source identities. `study_manifest.json` binds every completed replication. The parent publishes completion only after all repeats finish.
- `inputs/1/` contains the first resolved study and its configuration files. `replications/1/` is an ordinary completed study with its own runs and analysis settings. Subsequent directories use consecutive numbers.
- `report/replication_summary.json` contains each replication mean, the aggregate, sample standard deviation, MCSE, fixed inventory sources and seeds. It also records the total evaluation count and each strategy’s inventories, parameter sets, inner replicates and evaluations per replication. The CSV contains one row per estimate. A blank right strategy identifies a single-strategy estimate.
- Parent reports use verified scalar summaries at every retention level. For decision figures, targets, budget analyses or supported diagnostics, report a child study individually. For example, run `basin-bmp-report outputs/replicated_study/replications/1`. Reporting does not rerun the model.
- To continue an interruption, repeat the original run command with `--resume`, unchanged inputs and the same framework version. Changing the design or count requires a fresh output directory. Use `--output-dir` with a new directory to repeat reporting.

When the parent checkpoint is valid, `--resume` can finish setting up a replication interrupted before its `study_plan.json` was published. It verifies existing snapshots and replaces only the staging file for the next expected write. Changed snapshots, unexpected files, links or run data without a child plan cause recovery to stop. Once a child has a plan, normal checkpoint verification applies.

The runner executes the configured count. It does not change the run size or stop early based on interim estimates.
