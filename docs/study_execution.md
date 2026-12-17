# Run, retain and report studies

[README](../readme.md) · [Inventory generation](standalone_generation.md) · [Model integration](model_integration.md) · [Ensemble analysis](ensemble_analysis.md)

A study compares named collections of BMP inventories under one scientific evaluation definition. An inventory is one physical implementation: its practices, locations, designs and costs. Each collection can be generated from a strategy or read from saved inventories. One execution engine evaluates the inventories, with the chosen parameter sets and replicates. The reporter reads the completed results and writes summaries and figures.

```bash
basin-bmp-run examples/independent/study.yaml outputs/independent_study
basin-bmp-report outputs/independent_study
```

Use a new or empty run directory. The [default installation](../readme.md#install) includes figures, annual formulations and GIS preparation. The [independent tutorial](../examples/independent/readme.md) and [East Fork examples](../examples/east_fork/readme.md) provide runnable studies. All commands offer `--help`.

## Configuration roles

| Configuration | Scope |
|---|---|
| `study.yaml` | Names the inventory collections to compare and their shared evaluation, execution, retention, analysis settings and plots. |
| Strategy YAML | Parcel/feature domain, eligibility, selection, designs, costs, inventory count and physical RNG seed. |
| Saved inventory directory | Completed inventory records, their original IDs/seeds/designs/costs, resolved physical domain and verified manifest. |
| `evaluation.yaml` | Evaluator, scientific inputs, metrics, parameter sets, response replicates, targets and optional BMP attribution. |
| Bundled `formulation.yaml` | Scientific equations and input parameterization, referenced through `input_files.model_config`. Custom evaluators define their own assets. |

A study requires `schema_version: 1`, `evaluation` and a nonempty `strategies` list. Each item in that list names one inventory collection and says how to obtain it. Optional fields are `strategy_defaults`, `execution`, `analysis`, `plots` and [`independent_replications`](independent_replications.md). Paths resolve relative to the file declaring them. Strategies written directly in the study use the study directory. CLI paths resolve from the working directory.

The following complete study uses a separate strategy file. Its scientific evaluation YAML supplies the parameter sets, replicate count and metrics.

```yaml
schema_version: 1
evaluation: evaluation.yaml
strategies:
  - name: cover_crops
    strategy: strategies/cover.yaml
execution:
  workers: 2
  batch_size: 16
  retention: compact
analysis:
  analysis_mode: records
```

`execution` controls how the work runs and what results are saved. `analysis_mode: records` requests exact analysis of saved individual responses; omit it to use the published summaries. See [analysis after execution](ensemble_analysis.md#choose-summary-or-record-analysis) for the difference.

### Inline and file-backed strategies

An **inline strategy** means its settings are written directly in `study.yaml` rather than in a separate strategy file. Use `strategy_defaults` for shared physical inputs and replace whole fields within each named strategy. This excerpt assumes the remaining required inputs appear in the defaults.

```yaml
strategy_defaults:
  cost_table: bmp_cost.csv
strategies:
  - name: mixed_300
    max_placements: 300
    practices: [340, 329, 590]
  - name: cover_300
    max_placements: 300
    practices: [340]
```

Overrides replace complete lists/mappings without recursive merging. Integer practice codes receive equal weights. Within an inline parcel source, `default_eligible_cps: selected_practices` explicitly assigns uniform eligibility to the selected codes. The runner saves expanded definitions with resolved paths in `strategy_configs/<name>.yaml`.

File-backed entries contain only `name` and `strategy`, for example `{name: cover, strategy: strategies/cover.yaml}`. They supply complete independent definitions and can coexist with inline entries. Names become output directories and must be unique ignoring case. They start with an alphanumeric character, contain only alphanumeric characters, `_` or `-`, and cannot be Windows reserved device names. See the [strategy schema](standalone_generation.md#strategy-configuration).

### Saved inventory entries

Use `{name: cover, inventory_source: inventories/cover}` to evaluate an existing ensemble through the same engine. The path resolves relative to the study YAML and must identify a completed standalone inventory directory or a completed run that retained full inventories. It cannot be combined with `strategy` or generation settings in the same list item. `strategy_defaults` applies only to strategies written directly in the study. Generated and saved entries may coexist.

The runner reads the saved placements, designs, costs and original IDs. It never regenerates them or requires their original GIS/cost files. Those files are still required when independently declared as scientific evaluator assets. Detailed streaming retention saves every evaluated inventory; summary/compact runs can supply only the inventories explicitly retained with `detail_ids`. A directory without retained inventories is not an inventory source.

By default, every available saved inventory is evaluated. IDs can have gaps and are never renumbered. An explicit `experiment.inventory_ids` must be available in every selected source; an absent ID is an error. See the [complete reuse example](#reuse-identical-inventories).

### Analysis settings before execution

All strategies share the evaluation's metrics, experiment and targets. Set environmental thresholds in `evaluation.yaml` under `targets`. The runner copies them to the generated `analysis.yaml`. Physical `budget_usd` controls accepted placements. Study `analysis.budget_usd` assesses affordability of completed inventories.

Set `analysis.cost_effectiveness` for a declared metric, location, quantity and direction. Multiple `analysis.objectives` support Pareto comparisons when at least two strategies are present and `scientific_comparability_confirmed: true` records an explicit compatibility check. `pareto_significant_digits` optionally sets comparison precision from 1 to 17. See [ensemble analysis](ensemble_analysis.md) for interpretation and full schemas.

Set `plots.kinds`, `plots.metric` and `plots.location` to select figures. With the default `analysis_mode: summary`, targets, budget and cost-effectiveness must match the published summary. Pooled distribution plots then require positive `execution.quantile_sample_size`. With `analysis_mode: records`, complete retained responses support new analysis criteria and exact distributions without that sample. New criteria belong in a separate analysis YAML; do not edit a completed study's saved configuration. In records mode, an optional `trajectory` analysis block can also select new curve grids and history settings when full inventories and impacts or actual sequence states were retained.

Within records mode, omitting `analysis.trajectory` or setting it to `null` keeps the evaluation's saved trajectory settings; it does not request additional BMP impacts.

### Independent replications

Set `independent_replications: {count: 8}` in the study to repeat the complete design eight times with separate random streams. The same run and report commands produce a summary of means and Monte Carlo standard errors across repeats. The [replication guide](independent_replications.md) includes a runnable two-parcel recharge example, paired comparisons, crossed seed settings and the interpretation of fixed saved inventories.

## Source, execution and retention

Choose three things independently: how to obtain inventories, how to execute their scientific evaluations, and which results to retain. A strategy defines how to generate inventories; a saved source supplies existing inventories. The common engine processes either source in batches, saves checkpoints and optionally uses several worker processes. This incremental processing is called **streaming** in module and command names. It is the usual execution mechanism, not a different scientific methodology.

Named collections execute sequentially. `basin-bmp-run ... --workers N` overrides `execution.workers` within each collection.

| Mode | Retained results |
|---|---|
| `summary` | Aggregates, configured trajectory history and optional samples. Supports the questions included in the saved summary. |
| `compact` (default) | Aggregates and scalar evaluation records. Supports new scalar analysis criteria and exact distributions; `retain_metrics` may restrict the available metrics. |
| `detailed` | Aggregates, inventories and full evaluation records in SQLite, including requested scientific diagnostics. Supports inventory reuse and reconstruction of requested curves from retained impacts or actual modeled sequence states. |

With summary or compact retention, `execution.detail_ids` preserves full details for selected inventory IDs. Compact `retain_metrics` affects saved scalar records, not computed summaries. Set `diagnostics: true` in the evaluation definition to request supported scientific tables and modeled sequence states; the run requires detailed retention or selected `detail_ids` to save them. See [annual diagnostics](bundled_models/annual_execution.md#scientific-diagnostics). A partial set of detailed records is useful for inspection or inventory reuse; it is not a complete record of the original evaluated population.

Trajectory history is a separate retention choice. The default `trajectory.history: sample` bounds stored paths and response-grid samples. Setting `history: all` retains every path and response-grid vector in the accumulator and saved summary, including with summary retention and no `detail_ids`. Its memory and checkpoint storage grow with the evaluation count and path sizes. Use sampled history for bounded trajectory storage; see [trajectory histories](ensemble_analysis.md#attributed-trajectories-and-budget-curves).

Study preparation checks records-mode analysis against the actual inventory IDs selected for each strategy. Summary retention must preserve full details for every selected ID. Compact retention must preserve the required metrics for every evaluation; partial `detail_ids` cannot supply a metric omitted from the other records. If full details supply an omitted metric, they must cover every selected ID, including nonconsecutive IDs from a saved source. Rebuilding trajectory curves also requires complete physical inventories and the requested BMP impacts or actual model sequence states. Incompatible retention settings are rejected before scientific execution.

If `experiment.inventory_ids` selects a subset, streaming generates or reads only those inventories for evaluation and uses them as the physical denominator; the saved source is still integrity-checked as a whole. Every selected inventory is evaluated for every parameter set and replicate. Costs and implementation count once per inventory, while scientific and joint outcome summaries count evaluations. Saving only summaries in the new run does not remove or modify its saved input ensemble.

## Streaming storage and recovery

A streaming run contains `strategy.yaml`, `evaluation.yaml`, self-contained `resolved_strategy.yaml`, and `stream.sqlite`. For a saved source, the physical configuration snapshots come from that source; its records remain authoritative. Completion publishes `summary.json` and `run_manifest.json`, including sampled parameters, source/software fingerprints, seed policies, retention and output hashes. Saved-source runs also bind the input ensemble identity and selected original IDs. SQLite keeps checkpoint state and optional scalar/inventory records in separate tables.

Online summaries include means, sample standard deviations, extrema, practice counts, stop reasons, spatial implementation/treatment frequencies including zeros, target attainment, joint budget/target attainment, and requested cost-effectiveness. Unknown costs remain unknown, with lower/upper budget-attainment bounds. Balanced crossed designs also support conditional statistics and four descriptive finite-grid variance components. Per-inventory scientific summaries are not stored. These components do not provide population variance estimates or dependence-aware confidence intervals.

Pooled 5th/50th/95th percentiles use a bounded reproducible reservoir independent of scientific RNG. They are exact when all observations fit and approximate otherwise. Method and sample size are recorded. Conditional and cost quantiles are not computed online. Results reduce in inventory-ID order, with possible minor floating-point differences from array-based summaries.

By default, the analyzer reads the verified published summary, so its targets, budget and cost-effectiveness must match the run. Set `analysis_mode: records` in an analysis YAML to recompute those statistics from complete compact or detailed records. This exact analysis loads retained scalar responses into memory; it is a deliberate alternative to the smaller published summary. Metrics that were not retained cannot be recovered. The [analysis guide](ensemble_analysis.md#choose-summary-or-record-analysis) gives examples and explains attribution limits.

### Read saved results from Python

Summary readers, record iterators and inventory reuse share one completed-run verification boundary. It checks the saved manifest, summary, configuration snapshots and database checkpoint, reads SQLite through a read-only connection, and rechecks artifact identities when reading finishes. These operations do not prepare a scientific evaluator or open the original landscape and scientific input files.

Evaluation rows are ordered by inventory, parameter set and replicate; physical inventories are ordered by their original IDs. The iterators expose only retained information: summary retention with selected `detail_ids` yields those detailed evaluations, while summary retention without details yields no individual records. Use `closing` when a loop may stop early; it releases the database connection and completes the final integrity checks when the block exits.

```python
from contextlib import closing
from basin_bmp_sim.outputs.streaming import (
    iter_retained_evaluations, iter_retained_inventories,
)

with closing(iter_retained_evaluations("outputs/stream")) as records:
    for row in records:
        print(row["realization_id"], row["values"])
        break  # Inspect one retained evaluation.

with closing(iter_retained_inventories("outputs/stream")) as inventories:
    for inventory in inventories:
        print(inventory["realization_id"], inventory["bmp_count"])
```

Check the manifest for metric/inventory subsets before treating retained records as a complete ensemble. The records analyzer checks that every expected inventory, parameter set and replicate is present before calculating a full-ensemble report.

### Parallel execution and checkpoints

Each worker receives the physical source and prepares one evaluator per parameter set. An evaluator is the callable scientific model that accepts one inventory and returns declared responses. Its preparation function, called a factory, loads the parameter values and scientific inputs. Generated sources also prepare a strategy; saved sources read verified inventories. Evaluators must reset changing scientific state for each call, use the supplied random-number generator, and be safe in independent worker sessions. Factories must be importable. Parallel Python entry points require an `if __name__ == "__main__":` guard.

The parent commits accumulators and retained rows together once per batch. Inventory seeds are addressed directly, and the parent reduces results in ID order. Failed/uncommitted batches are recomputed with their original seeds. Configuration, landscape, scientific assets and discoverable software are checked at batch boundaries. A detected change invalidates the checkpoint even if inputs are later restored.

Resume the original streaming study with unchanged sources and matching software. A saved-source run requires its saved ensemble to remain available; it does not require the earlier GIS/cost files used to generate that ensemble.

```bash
basin-bmp-run study.yaml outputs/study --resume --workers 1
```

The optional `--workers` override changes the worker count without editing the study. Resume checks the exact submitted study YAML and prepared plan, so keep the file unchanged, including `execution.batch_size`, retention and analysis settings. To change a study's batch size, use a new run directory. For a direct `basin-bmp-stream` run, repeat the original command with `--resume`; its `--workers` and `--batch-size` flags may change while all other run settings remain the same.

Use one writer per directory. Resume verifies completed strategies and restarts incomplete ones at committed boundaries. If computation completed but manifest publication failed, it verifies the checkpoint and finishes publication. Already published runs are checked against database identity, counts, configuration snapshots and summary. A top-level study interrupted before it publishes its plan needs a fresh directory. A verified parent can [finish initializing an interrupted replication](independent_replications.md#results-and-recovery).

With sampled trajectory history, memory scales with prepared strategy/model state per worker and parameter set, metric/spatial support, reservoirs and one batch of results. Each inventory's complete parameter-set and replicate grid is returned together. Smaller batches reduce buffered results and recomputation but increase repeated asset-hashing overhead. Compact/detailed storage grows with retained records. Summary retention without selected details or full trajectory history avoids per-evaluation record storage; selected inventory IDs still occupy metadata proportional to inventory count. Exact external-storage quantiles remain outside the implemented workflow. The [benchmark command](development.md#measure-study-execution) measures actual execution, reporting and storage for a chosen study.

## Reporting completed studies

`basin-bmp-report OUTPUT_DIR` requires the completed `study_manifest.json`. It verifies saved configuration, child manifests and retained results, then publishes a report after analysis and plotting succeed. You can also report from a copy of the entire completed study.

| Path within the study | Purpose |
|---|---|
| `study.yaml`, `study_plan.json`, `analysis.yaml` | Submitted configuration, resolved execution plan and generated analysis configuration. |
| `runs/<strategy>/` | Run manifest, published summary, configuration snapshots and SQLite records. |
| `report/decision_report.json` | Implementation/scientific summaries, target/budget attainment and requested objective comparisons. |
| `report/figures/plot_index.json` | Figure filenames, supports and reasons for skipped plots. |
| `report/report_manifest.json` | Report completion and hashes of the study manifest, decision report and plot index. |

For a second report or an interrupted reporting attempt, use `basin-bmp-report OUTPUT_DIR --output-dir NEW_REPORT_DIR`. That directory must not exist. The reporter uses saved study settings. Use the individual plot command below for a different figure selection. With records analysis and complete retained diagnostics, add `--diagnostics` to export scientific tables into the report directory; see [diagnostic exports](ensemble_analysis.md#scientific-diagnostic-exports).

## Individual commands

These commands expose the same generation, evaluation and analysis stages used by study orchestration. Manual runs publish stage manifests, so analyze them directly rather than passing them to the study reporter.

### Generate a reusable inventory ensemble

```bash
basin-bmp-generate examples/independent/strategy.yaml outputs/manual/inventories
```

Generation can run alone. Add `--gis-tables` for normalized CSV exports. This writes 12 physical inventories without evaluating a scientific model. Evaluate them through the same batch engine used for inventories generated during a study.

### Reuse identical inventories

The streaming runner can reuse the inventory directory generated above while retaining its parallelism, checkpointing and summary options.

```bash
basin-bmp-stream outputs/manual/inventories examples/independent/experiment.yaml outputs/manual/reused_stream --source-kind inventory --retention summary --workers 2 --quantile-sample-size 144
```

To orchestrate the same operation as a study, save the following as `reuse_study.yaml` in the repository root after running the generation command above:

```yaml
schema_version: 1
evaluation: examples/independent/experiment.yaml
strategies:
  - name: fixed_inventory_ensemble
    inventory_source: outputs/manual/inventories
execution:
  retention: summary
  workers: 2
  batch_size: 4
  quantile_sample_size: 144
plots:
  kinds: [distribution, variance]
  metric: recharge_volume
  location: basin
```

```bash
basin-bmp-run reuse_study.yaml outputs/reused_study
basin-bmp-report outputs/reused_study
```

The study evaluates the same 12 inventories with three parameter sets and four replicates, yielding 144 evaluations. To use a completed streaming source, set `inventory_source` to its run directory, such as `outputs/earlier_study/runs/cover`. Only its retained full inventories are available, with their original IDs; compact scalar evaluation records alone cannot reconstruct them. Preserve each source directory for verification and resume.

For structural comparisons, repeat the saved-source evaluation with another formulation's YAML and a new output directory. Align metrics, units, spatial and temporal supports, baselines and relevant forcing. Parameters remain formulation-specific. Paired response comparisons also require defensible scientific pairing and matching evaluation identifiers. Equal seeds alone do not establish shared forcing.

### Single-strategy streaming

```bash
basin-bmp-stream examples/independent/strategy.yaml examples/independent/experiment.yaml outputs/manual/stream --retention detailed --workers 2 --quantile-sample-size 144 --budget-usd 1500 --cost-effectiveness recharge_volume basin increase
```

This command retains full results for the separate [analysis example](../examples/independent/analysis.yaml). An expanded `strategy_configs/<name>.yaml` from a prepared study can also serve as the physical input. Append `--resume` to recover a single-strategy streaming run under the same rules described above.

| Study setting | Command flag |
|---|---|
| Strategy source / `inventory_source` | `--source-kind strategy` (default) / `--source-kind inventory` |
| `execution.retention` | `--retention summary`, `compact` or `detailed` |
| `execution.workers` | `--workers N` |
| `execution.batch_size` | `--batch-size N` |
| `execution.quantile_sample_size` | `--quantile-sample-size N` |
| `execution.spatial: false` | `--no-spatial` |
| `execution.retain_metrics` | Repeat `--retain-metric NAME` (compact only). |
| `execution.detail_ids` | Repeat `--detail-id ID`. |
| `analysis.budget_usd` | `--budget-usd AMOUNT` |
| `analysis.cost_effectiveness` | `--cost-effectiveness METRIC LOCATION DIRECTION` for paired change. |


### Analysis and figures

For an orchestrated study, use its generated analysis configuration.

```bash
basin-bmp-analyze outputs/study/analysis.yaml outputs/manual_report/decision_report.json
basin-bmp-plot outputs/manual_report/decision_report.json outputs/manual_report/figures
```

For the direct independent example above, run `basin-bmp-analyze examples/independent/analysis.yaml outputs/manual_records/decision_report.json` to analyze its retained records. To use its published summary instead, save the following as `outputs/manual/analysis_summary.yaml`. The `results_dir: stream` entry resolves to `outputs/manual/stream` because result paths are relative to the analysis YAML. Its decision settings match the single-strategy command above.

```yaml
schema_version: 1
analysis_mode: summary
strategies:
  - {name: illustrative_strategy, results_dir: stream}
budget_usd: 1500
cost_effectiveness:
  metric: recharge_volume
  location: basin
  quantity: change
  direction: increase
targets:
  - name: recharge_goal
    metric: recharge_volume
    location: basin
    quantity: change
    operator: '>='
    threshold: 100
```

```bash
basin-bmp-analyze outputs/manual/analysis_summary.yaml outputs/manual_summary/decision_report.json
basin-bmp-plot outputs/manual_summary/decision_report.json outputs/manual_summary/figures
```

Summary-mode comparisons must use exactly the targets used during evaluation, including names, supports and thresholds. Records-mode comparisons can use new criteria when the required responses were retained. Keep report destinations outside input directories. Plot selections map to the study's `plots` fields.

```bash
basin-bmp-plot outputs/manual_report/decision_report.json outputs/manual_report/selected --metric recharge_volume --location basin --kind distribution --kind variance
```

Individual commands verify their inputs but do not publish a study report manifest. See [ensemble analysis](ensemble_analysis.md) for result interpretation and attribution assumptions.

Stage commands also run as `python -m basin_bmp_sim.execution.generate_inventory`, `stream_inventory`, `analyze_inventory`, or `plot_inventory`. Study wrappers run as `python -m basin_bmp_sim.execution.study run ...` or `report ...`.

## Run integrity and provenance

Keep input configurations, saved inventory sources, GIS identifiers, scientific assets, software and seeds immutable throughout execution. Output paths must not overlap inputs or protected source/SQLite-companion paths. Generation records strategy, source and inventory hashes. Saved-source execution verifies the completed source and its inventories before evaluation and checks for changes during the run; it uses the source's resolved physical snapshot rather than reopening original generation dependencies. Evaluation records its own configuration, assets, factory identity when discoverable, software, seeds and output hashes. GeoPackage preparation rejects active journals and saves the resolved physical strategy.

Analyze only runs marked complete and verify hashes after transfer or archival. Preserve manifests with results, original input layouts, model versions, external executables and dependency/environment information. External evaluators must declare assets in `input_files`. Bundled annual evaluators also discover inputs from their formulation YAML. Hashing does not cover undeclared dependencies or changes made and reversed between checks and is not a filesystem snapshot.

Record scientific assumptions, metric definitions, parameter classifications and sampling scopes. Reusing physical inventories holds implementation fixed. Common seeds alone do not align scientific forcing across changed code or RNG policies. More evaluations reduce Monte Carlo estimation error without automatically reducing uncertainty about the real system.
