# Evaluate inventories and integrate models

[README](../readme.md) · [Inventory generation](standalone_generation.md) · [Study execution](study_execution.md)

An **evaluator** is a Python function, or an object called like a function, that runs a scientific model for one complete physical BMP inventory and returns numerical environmental responses. It can use Python calculations, an external program or another model implementation. Each returned quantity has declared units, locations and a time period, such as annual nitrogen export at a watershed outlet. The model determines how designs, overlapping treatments, stochastic performance and environmental conditions affect those quantities.

A preparation function, called a **factory**, reads the scientific inputs and parameters and returns the configured evaluator. Preparing once allows many evaluations to reuse the same input arrays. The interface accepts whole inventories and requires no framework-specific parent class or step-by-step BMP operation. Each study uses one evaluation definition. Generate or retain inventories once and evaluate them under other formulations and their parameter sets; see [inventory reuse](study_execution.md#reuse-identical-inventories) and [uncertainty analysis](uncertainty_analysis.md).

## Evaluation configuration

The [independent tutorial](../examples/independent/readme.md) uses an illustrative recharge proxy. The following configuration matches the two parcels in the inventory-generation example.

```yaml
schema_version: 1
evaluation_base_seed: 901
factory: reference_backend.inventory_demo:create_evaluator
parameters:
  parcel_area_ha: {field-A: 8.2, field-B: 4.1}
  baseline_recharge_mm: 100
  increment_mm: 10
  increment_sd_mm: 2
metrics:
  - name: recharge_volume
    unit: m3
    spatial_support: study_area
    location_ids: [basin]
    temporal_support: illustrative year
    paired_baseline: true
  - name: treated_area_proxy
    unit: ha
    spatial_support: parcel
    location_ids: [field-A, field-B]
    temporal_support: implementation snapshot
```

The demonstration converts area and depth to volume (1 mm over 1 ha = 10 m³). Its treated-area proxy uses each parcel's maximum treatment fraction. A nonnegative, clamped normal increment is sampled once per realization when `increment_sd_mm` is positive. Setting it to zero makes the calculation deterministic. These assumptions demonstrate the interface and do not constitute a calibrated hydrologic model or a geometric union of treatment footprints.

The tutorial's [comparison of scientific modes](../examples/independent/readme.md#compare-scientific-modes-with-fixed-inventories) runs deterministic evaluations with fixed or perturbed parameters and a stochastic experiment on the same saved inventories.

Required fields are `schema_version: 1`, uint64 `evaluation_base_seed`, importable `factory` in `module:callable` form, and nonempty `metrics`. Optional fields are `parameters`, `input_files`, `experiment`, `targets`, `trajectory` and `diagnostics`. Parameters pass unchanged as a mapping. Input labels resolve to file/directory `Path` objects relative to the evaluation YAML. Unknown keys and duplicate YAML keys are rejected. Generic keys, IDs and parameter names are case-sensitive. Use trusted factories because importing them executes Python in the current process.

Configure [scientific experiments and targets](uncertainty_analysis.md#configure-a-crossed-and-nested-experiment) under `experiment` and `targets`, and optional [BMP attribution](ensemble_analysis.md#attributed-trajectories-and-budget-curves) under `trajectory`. Include the evaluation YAML in a [study](study_execution.md) with generated strategies or saved `inventory_source` entries. To evaluate saved inventories directly through the common batch engine, use `basin-bmp-stream INVENTORY_DIR EVALUATION_YAML OUTPUT_DIR --source-kind inventory`; this accepts completed standalone ensembles or completed runs with retained full inventories. A study's `execution` settings select workers, batch size and retention independently of the source.

### Metric declarations

| Field | Contract |
|---|---|
| `name` | Unique response identifier. |
| `unit` | Explicit string, including quoted `'1'` for dimensionless quantities. |
| `spatial_support` | Description such as `study_area`, `parcel` or `outlet`. |
| `location_ids` | Nonempty distinct string IDs shared across evaluations. |
| `temporal_support` | Description such as `annual total`, `event peak` or `30-year mean`. |
| `paired_baseline` | Boolean, default false. Requests matched baseline and scenario values. |

The prepared evaluator must expose a nonempty list/tuple `metric_specs` of matching metric dictionaries or `basin_bmp_sim.contracts.evaluation.MetricSpec` objects. Names, units, supports, locations and paired-baseline flags must agree exactly with configuration. Metric and location ordering may differ. The framework performs no implicit unit conversion, spatial aggregation or inference about favorable direction.

Each declared metric/location returns exactly one finite real scenario value, potentially negative, and a baseline when requested. Missing or undeclared values are errors. Use distinct metrics/locations for different scalar time summaries. The underlying model may produce time series or fields, but the generic result contract retains declared scalar summaries. The evaluator owns dimensional meaning, geometry and scientific compatibility.

## Implement an evaluator

```text
factory(parameters, input_files) -> evaluator
evaluator(inventory, rng) -> metric_values
```

A minimal implementation counts physical installations.

```python
def create_evaluator(parameters, input_files):
    if parameters or input_files:
        raise ValueError("This evaluator takes no parameters or input files")

    def evaluate(inventory, rng):
        return {"project_count": {
            "basin": {"scenario": len(inventory["placements"])}
        }}

    evaluate.metric_specs = [{
        "name": "project_count",
        "unit": "projects",
        "spatial_support": "study_area",
        "location_ids": ["basin"],
        "temporal_support": "implementation snapshot",
    }]
    return evaluate
```

Declare the same metric in the evaluation YAML. A deterministic evaluator may ignore the supplied NumPy `Generator`. A stochastic evaluator uses it for the random processes specified by its formulation. Optional `rng_policy` is a nonempty string identifying the sampling policy and must agree across parameter sets within a run.

The evaluator must validate its parameters, assets, domain coverage, supported practices and design meanings. It must reject unsupported BMP interpretations. Physical designs and costs remain inventory-owned. The runner validates the inventory schema, IDs, fractions, cost consistency and JSON data, then passes a fresh copy to the evaluator. These checks do not establish engineering feasibility or model suitability.

### Paired baseline and scenario

A paired return value has the following form.

```python
{"recharge_volume": {"basin": {"baseline": 100.0, "scenario": 125.0}}}
```

The framework computes `change = scenario - baseline`. It infers neither percentage change nor a beneficial direction. Specify assessment period, aggregation and baseline meaning. Unless the experiment defines another comparison, use matched forcing, uncertain parameters and appropriate initial conditions for baseline and scenario. Equal seeds alone cannot guarantee matched draws when branches consume random numbers differently. External programs may use seeds derived from the supplied RNG, with the translation documented in the sampling policy.

### Resource ownership and state

The shared `execution.evaluation.open_evaluator` context manager prepares, validates and closes evaluator resources. The common execution engine prepares one evaluator per parameter set in each worker process and reuses them across batches. All of those evaluators can coexist, so prepared-input memory scales with both parameter-set count and worker count. Each call must start with fresh mutable scientific state, such as the remaining loads being updated during BMP treatment; unchanged input arrays may be reused. Factories must be importable, and external model runs need isolated working directories for safe parallel use.

Resource-owning evaluators should provide `close()`. The framework calls it after success or failure, including failed validation after a factory returns. A factory that raises before returning must release its own partial allocations. Cleanup should tolerate a failed evaluation. If evaluation and cleanup both fail, the evaluation error is preserved and the cleanup error reported separately. Cleanup failure after successful evaluation fails the run. Normally exiting worker sessions close before completion is published.

For external executables, use argument lists, private working directories and explicit status/output checks. Integrations may implement process timeouts. Arbitrary in-process calculations cannot be assumed safely interruptible. Abrupt termination may require external resource recovery, and an uncommitted streaming batch may be recomputed after interruption.

### Python API and planner-defined inventories

```python
from basin_bmp_sim.contracts.evaluation import parse_metrics
from basin_bmp_sim.execution.evaluation import evaluate_inventory, open_evaluator

metrics = parse_metrics(declarations)
with open_evaluator(create_evaluator, parameters, input_files, metrics) as evaluator:
    result = evaluate_inventory(
        inventory, evaluator, metrics, evaluation_base_seed=901
    )
```

Here `declarations` contains metric dictionaries and `inventory` is a version-1 physical inventory. The lower-level `evaluate_inventory` function does not close a caller-owned evaluator. Use the context manager for its full lifetime.

For a plan selected with producers, GIS planning tools or an optimizer, translate placements into the [inventory schema](standalone_generation.md#inventory-format-and-provenance). Preserve host/feature identities, practice codes, designs, treated fractions, order and known costs. The [validator](../src/basin_bmp_sim/domain/inventory.py) defines consistency checks. Prepare each formulation/parameter set and evaluate distinct reproducible replicates while keeping the inventory fixed. The Python API accepts `seed_override` for an explicit uint64 evaluation seed. Repeating an ordinary call with unchanged base seed and inventory ID reproduces the same evaluation. The saved-source command requires a completed ensemble directory with its manifest and hashes.

### Optional individual BMP impacts

An evaluator can expose `evaluate_with_impacts(inventory, rng)`, returning `(metric_values, impacts)`. The ordered `impacts` list contains one record per placement, including every paired metric and declared location:

```python
{
    "placement_id": 1,
    "changes": {"TN_export": {"1": -12.5}, "TP_export": {"1": -0.8}}
}
```

Contributions are finite scenario-minus-baseline changes in canonical metric units and must sum to overall change within the cancellation-aware numerical tolerance. Ordinary and attributed calls should use the same scientific assumptions and RNG policy. The framework validates reconciliation and rejects unsupported requests; the evaluator author establishes the attribution's scientific meaning. Aggregate responses alone cannot identify individual effects.

An attribution method may use valid incremental calculations or evaluate a baseline and every cumulative BMP prefix, requiring up to `N + 1` model simulations for `N` placements. Document the method and ordering because interacting BMPs may change their marginal contributions with order. Order does not imply an installation schedule. Attributed cumulative changes need not equal independently simulated partial-inventory responses. See [ensemble analysis and figures](ensemble_analysis.md).

### Optional scientific diagnostics

Set `diagnostics: true` in the evaluation YAML when the evaluator supports `evaluate_with_diagnostics(inventory, rng)`. This method returns `(metric_values, impacts, diagnostics)` from the same scientific evaluation. It must preserve the ordinary call's scientific assumptions and random-number policy. The runner still validates the declared responses and signed BMP contributions.

Diagnostics can contain scientific tables, actual modeled outlet states after each original-order BMP, and positive reference values for interpreting responses. They do not replace the declared scalar metric contract. The bundled annual implementation returns parcel and BMP tables, PLET loading parameters where applicable, and AFO accounting tables when available. See its [diagnostic contents and interpretation](bundled_models/annual_execution.md#scientific-diagnostics).

The required diagnostic envelope is `{"schema_version": 1, "model": "model_name", "tables": {...}}`. Each named table contains a list of mapping rows with finite JSON values; use null for undefined cells. Optional `reference_values` maps metric, location and a reference name to a positive value in the metric's units. For example, `{"TN_export": {"O1": {"outlet_mean": 10000.0}}}` supplies an annual outlet reference.

An optional `sequence` contains exactly one `{"placement_id": id, "scenario": {metric: {location: value}}}` entry for each original-order placement, covering every declared metric/location. Its endpoint must equal the final response, and paired increments must agree with the returned BMP impacts. The evaluator author establishes that these are actual modeled intermediate states; merely relabeling a partition of the final change does not create that scientific capability. The framework validates numerical consistency and records the stated semantics.

When diagnostics are enabled, execution requires `execution.retention: detailed` or a nonempty `execution.detail_ids` selection. Summary and compact scalar retention alone cannot preserve these tables. Diagnostic detail can be large, particularly when every evaluation includes parcel tables. Request it for the evaluations needed for inspection or subsequent analysis.

## Inputs and reproducibility

Declare scientific files, directories, external executable assets and relevant additional source files in `input_files`. The runner hashes declared assets and discoverable factory source. Custom integrations must enumerate their own dependencies. The bundled factory also discovers scientific assets referenced by its formulation YAML.

```yaml
factory: basin_bmp_sim.science.annual.evaluator:create_evaluator
input_files:
  model_config: formulation.yaml
```

See [bundled model compatibility](bundled_models/model_overview.md) and [AFO restrictions](bundled_models/animal_feeding_operations.md). Archive source layout, software versions and required transitive dependencies. Copied configuration files preserve their original relative paths.

For ordinary evaluations, RNG seeds derive from `evaluation_base_seed` and inventory realization ID, independently of inventory seed and evaluation order. The physical/design, cost and evaluation streams are separate. [Experiments](uncertainty_analysis.md#configure-a-crossed-and-nested-experiment) add parameter-set and replicate dimensions. Document the meaning, scope and dependence of each draw. RNG separation supports reproducibility but does not establish physical independence or identify variance sources. Equal seeds across formulations do not guarantee shared forcing.

## Output contract

Outputs must be new or empty and must not overlap known inputs. Every scientific run uses a SQLite database with the [configured retention policy](study_execution.md#streaming-storage-and-recovery).

| Artifact | Contents |
|---|---|
| `strategy.yaml`, `resolved_strategy.yaml` | Submitted physical specification and resolved physical domain; saved sources preserve their original definitions. |
| `evaluation.yaml` | Exact submitted scientific configuration. |
| `run_manifest.json` | Completion status, input identities, configuration/assets/software hashes, factory, metrics, seed policy, retention and output hashes. |
| `stream.sqlite` | Transactional checkpoint state and optional retained inventories and evaluations. Each evaluation identifies its inventory, parameter set, replicate and seeds; full records also hold requested impacts and diagnostics. |
| `summary.json` | Online implementation, scientific, target and cost summaries, plus requested distribution samples and trajectories. |

Cost summaries condition on known costs. Means, sample standard deviations and target frequencies summarize the evaluated population; standard deviation is null for one observation. Online percentiles use a recorded bounded sample and are approximate if observations exceed its capacity. Crossed experiments add the conditional and finite-grid summaries described in [uncertainty analysis](uncertainty_analysis.md#summaries-and-finite-grid-variance-partition).

For later analysis, set `analysis_mode: records` and a `results_dir` in a new analysis YAML. This calculates new targets, whole-inventory budget attainment and cost-effectiveness without running the evaluator again. Every originally selected inventory/parameter-set/replicate combination must be present. A uniformly retained metric subset is usable, but requesting an omitted metric is an error. Detailed records support reconstruction of requested curves when they include the required inventories and impacts or actual sequence states. Exact record analysis materializes records in memory. Default summary analysis uses the saved aggregates and original decision settings. See [completed-run analysis](ensemble_analysis.md#analyze-completed-runs).

Only completed, verified ensembles enter evaluation and analysis. Strategies, manifests, records, assets and discoverable software are checked for persistent changes. Failures leave incomplete manifests. Undeclared dependencies and changes reversed between checks are outside this protection. See [run integrity](study_execution.md#run-integrity-and-provenance) and the [architecture guide](development.md).
