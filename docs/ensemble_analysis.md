# Ensemble analysis and graphical reporting

[Repository overview](../readme.md) · [Uncertainty methods and figures](uncertainty_analysis.md) · [Execution](study_execution.md)

Analyze a completed study with `basin-bmp-report OUTPUT_DIR`. The default report contains `report/decision_report.json` and `report/figures/plot_index.json`. This guide defines those summaries and the optional trajectory calculations. The [conceptual figures](uncertainty_analysis.md#ensemble-analysis-figure) explain their scientific interpretation using a hypothetical experiment.

## Analyze completed runs

For manual runs or another report configuration, save `analysis.yaml` in the repository root and run the following from that directory. Use a new report path outside the input directories:

```bash
basin-bmp-analyze analysis.yaml outputs/comparison/decision_report.json
basin-bmp-plot outputs/comparison/decision_report.json outputs/comparison/figures
```

The analyzer reads verified completed results without rerunning the scientific model. It can use summaries saved during execution or recompute statistics from retained individual responses. YAML paths are relative to the YAML file. Each `strategies` entry supplies a report label and the completed run's `results_dir`. For a study, use its `runs/<strategy>/` child directory for each entry; `basin-bmp-report` accepts the study root.

This example requests analysis from complete retained responses so its targets and budget can differ from those used during execution:

```yaml
schema_version: 1
analysis_mode: records
strategies:
  - name: cover_crops
    results_dir: outputs/study/runs/cover_crops
  - name: mixed_practices
    results_dir: outputs/study/runs/mixed_practices
budget_usd: 100000
targets:
  - name: nitrogen_goal
    metric: TN_export
    location: outlet-A
    quantity: scenario
    operator: '<='
    threshold: 9500
cost_effectiveness:
  metric: TN_export
  location: outlet-A
  quantity: change
  direction: decrease
objectives:
  - metric: TN_export
    location: outlet-A
    quantity: scenario
    direction: decrease
  - metric: TP_export
    location: outlet-A
    quantity: scenario
    direction: decrease
scientific_comparability_confirmed: true
```

Use the exact metric/location declarations from the completed runs. The values above are illustrative. Metrics must have matching units and spatial/temporal supports, and costs must have comparable accounting periods and dollar bases. A report budget tests affordability of the recorded inventories; it does not change their placements or costs.

### Choose summary or record analysis

Set `analysis_mode` in the analysis YAML, or inside a study's `analysis` block:

| Setting | Data used and questions supported |
|---|---|
| `summary` (default) | Reads the small published summaries. Targets, budget and cost-effectiveness must match the run. New mean-based objectives may use declared metrics. Distribution plots use the sample retained during execution. |
| `records` | Reads complete saved scalar responses and recomputes statistics. Supports new targets, whole-inventory budgets, cost-effectiveness criteria, exact distributions and conditional summaries without running science. Loads the retained responses into memory. |

A standalone analysis YAML does not inherit decision settings from its result sources. In summary mode, supply the original `targets`, `budget_usd` and `cost_effectiveness` when they were configured; omitting a previously configured setting causes a mismatch. An unchanged study's generated `analysis.yaml` already includes these settings. Use records mode to replace them when complete responses are available.

Both modes use the same target, affordability and cost-per-benefit definitions. For the same evaluated records and criteria, their attainment counts and unknown-cost bounds agree. Running and record-based cost-per-benefit statistics use the same contributing evaluations, with possible floating-point differences in their means and standard deviations. Distribution summaries still use the retained sample or complete records according to the selected mode; sharing decision rules does not make omitted responses available for new analysis criteria.

For example, save this as **`revised_analysis.yaml` in the repository root**, outside the completed study, to ask a different target and budget question:

```yaml
schema_version: 1
analysis_mode: records
strategies:
  - name: cover_crops
    results_dir: outputs/study/runs/cover_crops
budget_usd: 120000
targets:
  - name: revised_nitrogen_goal
    metric: TN_export
    location: outlet-A
    quantity: scenario
    operator: '<='
    threshold: 9000
```

Use paths, metric names and locations from your actual run, then run from the repository root:

```bash
basin-bmp-analyze revised_analysis.yaml outputs/revised_comparison/decision_report.json
basin-bmp-plot outputs/revised_comparison/decision_report.json outputs/revised_comparison/figures
```

Do not edit a completed study's saved `analysis.yaml`, because that file is part of its recorded identity. `basin-bmp-report --output-dir` repeats the saved analysis settings in a new destination; a separate analysis YAML supplies revised criteria.

Record analysis requires every evaluated inventory × parameter set × replicate combination. Compact retention normally supplies these scalar records; detailed retention also saves physical inventories and requested individual BMP impacts. A few retained `detail_ids` from a summary run are not a complete ensemble. If compact retention omitted some metrics, the report identifies those omissions and analysis can only request retained metrics. Missing values are never reconstructed from means or samples.

The report records each strategy's `analysis_method` as `published_summary` or `retained_records`. Runs can be compared when their metric declarations, evaluated populations and scientific assumptions are compatible.

Summary and record analysis share the same completed-run reader. It verifies the manifest, summary, saved configurations and database checkpoint together, and rechecks artifact identities after reading. Record analysis additionally checks the complete experiment grid, metric schemas, paired changes, costs/counts, identifiers, seeds and physical identities across repeated evaluations. Original scientific models and input landscapes need not be reopened. These checks establish that saved files are internally consistent; scientific validity requires evidence appropriate to the application.

The [Python record iterators](study_execution.md#read-saved-results-from-python) use the same completed-run verification but can expose a retained subset for inspection. A readable subset is not sufficient for a full-ensemble records report. For example, a summary run with `detail_ids: [3, 7]` exposes those two inventories' evaluations; records analysis still requires every combination originally evaluated by the run.

## Response distributions and target attainment

Use recorded scenario values for saved placement steps and the actual evaluated endpoint for the complete inventory. An attributed intermediate response without a saved state is reconstructed from the baseline and accumulated changes. This distinction matters when subtracting and adding a baseline could change a value at a boundary.

Inclusive scientific targets and percentage grids allow roundoff of up to four units in the last place of the binary64 threshold, measured in the target's own units. Zero thresholds remain exact. For example, a change from 100 to 71 meets both a 29-unit reduction and a 29% reduction. This allowance applies only to target attainment. It leaves reported values, budget comparisons, objective ordering and dominance unchanged.

For each metric/location, record analysis reports count, mean, sample standard deviation and exact empirical 5th, 50th and 95th percentiles for `scenario` and, where paired, `baseline` and `change`. Change is **scenario minus baseline**. Aggregating spatial values requires a meaningful scientific rule; matching numeric units alone is insufficient.

Targets declare metric, location, quantity, inclusive `<=` or `>=`, and a threshold in the metric's units. Reports include individual targets, their intersection and conditional fractions by parameter set. Fractions describe the configured sample and assumptions. The [finite-grid variance partition](uncertainty_analysis.md#summaries-and-finite-grid-variance-partition) describes variation among inventories, parameter sets, their interaction and within-combination replicates. Shared inputs make evaluations dependent; pooled sample size is not a basis for independent-draw confidence intervals.

For example, a paired decline from 120 to 100 kg/yr gives `change = -20`; `change <= -20` is attained exactly. With `direction: decrease`, the beneficial change is 20 kg/yr. An unknown implementation cost still permits environmental attainment, but contributes only to the upper affordability bound and produces no cost-per-benefit ratio.

### Physical implementation and GIS

`evaluated_implementation` describes the distinct inventories actually evaluated,
including empty inventories. Each physical inventory contributes once to BMP
counts and costs regardless of scientific repetitions. Costs are summarized
over known values; unknown is not zero. A generated source may evaluate only
selected inventory IDs, so the denominator is the evaluated population.

| Table | Interpretation |
|---|---|
| `parcels` | All declared parcels, including zero occurrences. `host` records the count/fraction with any BMP hosted there; `treated` records the count/fraction with strictly positive treatment there, regardless of host. |
| `eligible_pairs` | All eligible parcel/practice pairs, including zero occurrences. `fraction` records the occurrence in an inventory. A zero selection weight can prevent an eligible pair from being selected. |
| `practices` | Placement counts per inventory and the fraction of inventories containing the practice. |
| `features`, `feature_pairs` | Occurrence by feature and feature/practice for feature-backed strategies, including eligible features with zero installations. |

Repeated installations at a parcel/practice count once in its occurrence frequency but separately in placement counts and costs. A feature installation alone does not imply parcel treatment. Treatment occurrence is neither the fraction of parcel area treated nor a union of overlapping footprints. Frequencies describe simulated implementation under the strategy assumptions.

Export report implementation tables for a GIS join as follows, preserving parcel IDs as text when needed. `json_normalize` expands nested count/fraction fields:

```python
import json
import pandas as pd

with open('report.json', encoding='utf-8') as stream:
    report = json.load(stream)
physical = report['strategies'][0]['evaluated_implementation']
pd.json_normalize(physical['parcels']).to_csv('parcel_frequencies.csv', index=False)
pd.json_normalize(physical['eligible_pairs']).to_csv('practice_frequencies.csv', index=False)
```

Spatial tables may be disabled; absence does not mean zero implementation. Exact record-analysis quantiles use all retained observations. Check the recorded analysis method and denominators when comparing summaries. See [physical and GIS inputs](standalone_generation.md).

### Budgets and cost effectiveness

[Placement prices and budgets](standalone_generation.md) use whole cents with half cents rounded up. Compare the sum of booked placements to the inclusive budget. A budget curve uses the last affordable prefix, including any free placements at that cost. Means, ratios and other derived statistics can retain fractional cents.

For older detailed records, verify the original amounts, then round each recorded placement for new calculations. If only an aggregate cost is available, the only recoverable amount is the rounded aggregate. These two results can differ. Published summaries keep their original decisions. For comparisons across versions, regenerate and reevaluate strategies with spending limits because an earlier stop can change the inventory itself.

`decisions` counts scientific evaluation records with equal weight across the complete balanced experiment. `joint_budget_targets` and `joint_budget_all_targets` count evaluations satisfying both the environmental and economic conditions. Unknown costs produce lower bounds from confirmed successes and upper bounds that additionally include otherwise successful outcomes with unknown affordability. These are missing-information bounds, not confidence intervals. Costs and physical counts in `evaluated_implementation` instead count each distinct inventory once.

Cost effectiveness divides cost by favorable paired change. Set `direction` to `increase` or `decrease`. Ratios require known cost and strictly positive benefit; counts of nonpositive benefits and unknown costs remain visible. Zero cost with positive benefit gives zero. The mean of individual ratios differs from the ratio of mean cost to mean benefit.

### Strategy trade-offs and formulation comparisons

`objectives` specifies environmental quantities to minimize or maximize, with cost always minimized. Comparisons use mean cost across distinct evaluated inventories and mean environmental response across the balanced grid. A strategy is nondominated when no other listed strategy is at least as good on all objectives and strictly better on one. Equal vectors do not dominate. This comparison requires at least two strategies, complete costs and explicit `scientific_comparability_confirmed: true`. The analyst must establish compatible forcing, model assumptions, economic definitions and sampled populations.

Objective vectors default to 12 significant digits for dominance comparisons,
so small reduction-order differences do not create different comparisons.
Optional `pareto_significant_digits` accepts 1–17. The report records the
comparison precision and retains unrounded means; it is not a scientific
equivalence tolerance.

`decisions_by_parameter_set` contains conditional decision summaries. Sampled parameter values accompany them in `sampled_parameters`. Inspect these alongside pooled summaries to assess whether conclusions persist across parameter assumptions. Formulation comparisons use separate evaluations of identical physical inventories with compatible responses.

For matched contrasts, `basin_bmp_sim.analysis.experiment_analysis.compare_matched_evaluations` accepts two lists of verified records and metric declarations parsed with `parse_metrics`. It checks matching metric definitions, experiment IDs, inventory hashes and seeds, then summarizes right-minus-left responses. The caller verifies manifests and result hashes and establishes meaningful scientific pairing. Different strategies generally produce different inventories; matching numeric IDs alone does not pair their implementations.

## Plot families and the plot index

Install `.[reporting]`, or `.[annual]` for the bundled models and graphics. The plot index records SVG paths, families, titles, relevant metric/location/strategy information and the decision-report hash. Its `skipped` entries explain omitted plots, including constant retained distributions. A family also requires its configured inputs.

By default the report generates every applicable family. Select `plots.kinds`, `plots.metric` and `plots.location` in a study, or render a subset into a new directory:

```bash
basin-bmp-plot outputs/comparison/decision_report.json outputs/comparison/selected --metric TN_export --location outlet-A --kind distribution --kind variance
```

| Family | Information |
|---|---|
| `trajectory` | Actual original-order model states when supplied, otherwise accumulated BMP contributions; signed change versus count and known cost, with semantics recorded. |
| `budget` | Target attainment at the last affordable prefix for each predefined budget. Matching targets are compared across strategies. |
| `distribution` | Scenario, baseline and paired-change distributions with target thresholds. Small samples show observations/frequencies. |
| `envelope` | Median, 25–75% and 5–95% response bands at fixed count or cost grid points, in absolute or explicitly normalized units. |
| `threshold` | Attainment versus required percentage change from the paired baseline at selected budgets. |
| `heatmap` | Attainment across the full budget × percentage-threshold grid. |
| `variance` | Descriptive shares for inventory, parameter set, interaction and within-combination variation. |
| `conditional` | Target attainment by sampled parameter set. |
| `tradeoff` | Mean cost versus target attainment or objectives; objective plots mark strategies nondominated in the full objective space. |
| `effectiveness` | Mean cost per beneficial unit, conditional on known costs and positive benefit, with contributing counts. |

Summary-mode distributions require a positive `execution.quantile_sample_size` before execution. Histograms record the sample count and whether it includes the full ensemble; target counts use all evaluations. Records-mode distributions use all retained responses and require no execution-time reservoir sample. Percentile bands describe outcome variation, not confidence in an estimated mean.

## Attributed trajectories and budget curves

A trajectory relates the number or cumulative cost of installed BMPs to an
outlet response in the inventory's recorded order. The report labels its
scientific meaning explicitly:

| `semantics` | Meaning of an intermediate point |
|---|---|
| `sequential_model_states` | The evaluator supplied its actual modeled state after that original-order prefix. The bundled annual evaluator does this when `diagnostics: true`. |
| `attributed_changes` | The sum of per-BMP contributions assigned to that prefix by an attribution method. It need not equal an independently simulated partial inventory. |

The final point reconciles to the actual overall result. Interactions can make
marginal effects depend on order; an adverse contribution can decrease a
benefit. Neither form predicts arbitrary reordered or selected subsets. To
answer those questions, prepare the corresponding physical inventories and
evaluate them under appropriate matched scientific conditions. Generation order
does not itself imply an installation schedule.

Request trajectories in the evaluation YAML:

```yaml
trajectory:
  budgets_usd: [0, 5000, 10000, 20000]
  history: sample
  sample_size: 20
```

`budgets_usd` must be strictly increasing and nonnegative. Budget curves require
paired `change`/`scenario` targets or response grids. In default
`history: sample`, `sample_size` (0–1000, default 20) retains the earliest
lexicographic evaluation IDs as illustrative paths; this is not a random
sample. Zero omits individual paths but retains the other requested counters.
`history: all` instead retains every path and every response-grid vector,
producing exact envelope quantiles. Its memory and storage use grows with the
number of evaluations, placements and grid points, even when scalar retention
is `summary`.

At each budget, the affordable prefix stops before the first unaffordable
placement. Zero-cost placements can be affordable at zero budget. The final
prefix uses the actual paired endpoint. Unknown costs produce conservative
attainment bounds. These curves describe prefixes of existing inventories;
they differ from whole-inventory affordability and from separately generated
budget-constrained strategies.

Use `diagnostics: true` for an evaluator that exposes actual states, or the
[optional BMP-impact contract](model_integration.md#optional-individual-bmp-impacts)
for attributed paths. Other plot families remain available without either
capability. Detailed retention or `execution.detail_ids` saves the requested
individual scientific detail.

### Rebuild curves after execution

Records analysis requires full retained inventories and impacts or actual model
sequences for **every** evaluated combination. It rebuilds curves rather than
copying aggregate scientific curves into a new report. Without sufficient
detail, `trajectory_analysis` explains why curves are unavailable; retained
scalar responses still support the other applicable analyses.

By default, records analysis uses the evaluation's original `trajectory`
settings with the new analysis targets. Supply a `trajectory` block in a new
records-analysis YAML to choose different budgets, count grids, references or
history retention. This also permits diagnostic runs without an original
trajectory request to build curves later. Set `analysis.trajectory` in a study
for the initial records report. Summary mode uses the original published
curves and does not accept a trajectory override.

## Normalized grids and ensemble envelopes

Declare `response_grids` inside `trajectory`, either during evaluation or in a
later records analysis. If a target is named, define a favorable, nonzero paired
change target with that name in the corresponding configuration:

```yaml
# Evaluation YAML: obtain actual sequences and observed references.
diagnostics: true
trajectory:
  history: sample
  budgets_usd: [0, 50000, 100000, 200000]
  sample_size: 20
  envelope_sample_size: 1000
  response_grids:
    - metric: TN_export
      location: '1'
      direction: decrease
      bmp_counts: [0, 25, 50, 100]
      thresholds_percent: [0, 0.5, 1, 2, 3]
      target: nitrogen_reduction
      reference: outlet_mean
```

Declare `direction` explicitly. Favorable change is positive and adverse change
negative. The report distinguishes the following response scales:

| Scale | Denominator and interpretation |
|---|---|
| Absolute response | Favorable change in the declared metric unit. |
| `percent_baseline` | Each evaluation's positive paired modeled baseline. |
| `percent_target` | Magnitude of the named fixed change target. |
| `percent_reference` | Positive supplied `outlet_mean`, labeled “% of supplied outlet mean.” Requires diagnostic reference values. |

Percentages multiply the ratio by 100 before aggregation. A supplied outlet
mean does not replace the paired modeled baseline. A nonpositive modeled
baseline makes its percentage undefined; absolute response and other available
normalizations remain separate. Omit `reference` if the evaluator supplies no
such positive reference. The bundled evaluator obtains it from scientific
`outlet_stats.mean`; it must refer to the same metric, outlet and annual units.

Counts and thresholds increase strictly. Thresholds use percentage of the
paired modeled baseline, require budgets, and can be negative when deterioration
is meaningful. A count point uses the first requested placements or the full
inventory if shorter; a budget point uses its affordable prefix. Unknown costs
or undefined baselines contribute to lower/upper attainment bounds. Every
evaluation contributes to those counts independently of path sampling.

With `history: sample`, `envelope_sample_size` (1–10,000, default 1,000) keeps a
deterministic hash-priority sample of complete grid vectors, independent of
processing order and scientific random draws. Quantiles are exact when all
vectors fit and sample-based otherwise; each point records valid and sampled
denominators. With `history: all`, every vector is retained and quantiles are
exact. Percentile bands describe variation in modeled outcomes, not confidence
in an estimated mean. Heatmaps show all configured budget–threshold cells;
threshold curves show up to six budgets for legibility.

## Scientific diagnostic exports

A full retained record can contain scientific tables in addition to its declared
scalar responses. These are useful for inspecting parcel load calculations,
BMP efficiencies and animal/manure mass accounting. The [bundled annual guide](bundled_models/annual_execution.md#scientific-diagnostics)
lists its table definitions.

```bash
basin-bmp-analyze analysis.yaml outputs/analysis/decision_report.json --diagnostics-dir outputs/analysis/diagnostics
```

Use `analysis_mode: records` and `results_dir` sources. The destination must be
new, and every evaluated record must contain diagnostics; a selected sample
cannot represent a complete diagnostic export. The analyzer writes named table
CSVs and `index.json` with source identities and row counts. CSV headers keep
`evaluation.inventory_id`, `evaluation.parameter_set_id`,
`evaluation.replicate_id`, model and table-row identity separate from
`diagnostic.<column>` fields. Nested diagnostic cells use JSON text.

For a completed study configured for record analysis, `basin-bmp-report
OUTPUT_DIR --diagnostics` also requests the diagnostic export in its new report
directory. Diagnostic tables do not infer missing scientific detail or alter the
physical inventory. Check both the table's scientific units and the enclosing
evaluation identities before joining or pooling rows.
