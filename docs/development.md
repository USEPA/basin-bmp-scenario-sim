# Framework architecture and development

[README](../readme.md) | [Model integration](model_integration.md) | [Study execution](study_execution.md) | [Uncertainty analysis](uncertainty_analysis.md)

This guide explains how the framework turns descriptions of possible BMP
implementation into scientific evaluations and ensemble analyses. It introduces
the responsibilities shown in the architecture figure, then identifies the
source files and checks relevant to changing them.

## Read the figure as one experiment

An **inventory** is one collection of BMPs, including their types, locations,
designs, treated parcels and costs. An **implementation strategy** supplies the
rules for generating inventories: which practices are eligible where, how to
choose among them, how to specify their designs and when to stop adding them.
An **ensemble** is a collection of these alternative inventories or their
scientific results; specify which is being counted.

A scientific model calculates an inventory's environmental effects. The
framework calls that model through an **evaluator**: a Python function or
callable object that accepts an inventory and returns declared quantities such
as annual nitrogen export at a watershed outlet. It can run calculations in
Python or invoke another model. The framework handles the experiment's
organization; the evaluator supplies its scientific meaning.

A **study** connects named inventory ensembles to one scientific evaluation
definition and the settings for execution and reporting. For example, a study
could generate 12 inventories from a mixed-practice strategy, evaluate each
with three scientific parameter sets and four replicates, and summarize 144
responses. A **parameter set** fixes a particular set of model assumptions. A
**replicate** repeats the calculation while the inventory, formulation and
parameter set stay fixed, drawing new values for the stochastic quantities
represented by the evaluator. Comparing formulations uses separate evaluation
definitions with the same saved inventories.

![Framework architecture: A shows inventory preparation, scientific evaluation, saved results and analysis; B explains the model implementation and diagnostics; C shows common validation and reproducibility services.](figures/framework-architecture.svg)

[Open the full-size architecture figure](figures/framework-architecture.svg).
Read panel **A** as the main experiment, from input preparation through report
publication. Panel **B** explains the scientific implementation and its optional
diagnostics inside A4. Panel **C** identifies services used by the same engine. The letters
and node IDs match the sections below. Arrows describe data transfers and calls;
the figure does not attempt to show every Python import. The scientific
experimental design has its own [framework summary figure](uncertainty_analysis.md#framework-summary-figure).

## A. Generic inventory and evaluation workflow

### A1–A2. Prepare inputs and obtain physical inventories

#### What the user supplies

The main configuration files are readable YAML text files. Each has a distinct
job; the filenames below are conventional examples.

| Input | What it specifies | Detailed instructions |
|---|---|---|
| `study.yaml` | Which named ensembles to evaluate, the shared evaluation definition, execution settings and requested reports. | [Study configuration](study_execution.md#configuration-roles) |
| Strategy YAML | Eligible practices/sites, selection weights, designs, costs, inventory count and stopping conditions. | [Strategy configuration](standalone_generation.md#strategy-configuration) |
| Saved inventory directory | Previously recorded physical inventories to evaluate again. | [Inventory reuse](study_execution.md#reuse-identical-inventories) |
| `evaluation.yaml` | Which model implementation to prepare, scientific input files, parameters, response quantities, replicates and targets. | [Evaluation configuration](model_integration.md#evaluation-configuration) and [experiment settings](uncertainty_analysis.md#configure-a-crossed-and-nested-experiment) |
| `formulation.yaml` | For a bundled annual model, its scientific methods and input datasets. Custom models can use their own input formats. | [Bundled configuration](bundled_models/input_output_reference.md#configuration) |
| Analysis settings | Target and budget comparisons, cost effectiveness, strategy objectives and figures requested from completed results. | [Study analysis settings](study_execution.md#analysis-settings-before-execution) and [analysis configuration](ensemble_analysis.md#analyze-completed-runs) |

The `strategies` list in a study contains a named entry for each inventory
ensemble. For example, this part of a study selects one strategy file and one
saved ensemble:

```yaml
strategies:
  - name: cover_crop_ensemble
    strategy: strategies/cover_crops.yaml
  - name: saved_mixed_ensemble
    inventory_source: inventories/mixed
```

A strategy's settings can also be written directly inside its named study entry
instead of in a separate file. The configuration reference calls this an
*inline strategy* and explains the shared `strategy_defaults` settings in
[inline and file-backed strategies](study_execution.md#inline-and-file-backed-strategies).
Choosing whether to generate inventories or read saved ones determines where
the physical descriptions come from. The evaluation definition separately
selects the model that will calculate their environmental effects.

[Study preparation](../src/basin_bmp_sim/config/study.py) checks these settings,
resolves relative filenames and records the inputs before execution. It records
content **hashes**: fingerprints calculated from file contents to detect later
changes. This input identity is more than the study's name or a unique label;
it describes the configurations, datasets and discoverable software associated
with the run. It supports reproducibility checks without establishing that the
scientific assumptions are correct.

Optional utilities such as [PLET input preparation](../utils/create_plet_model_inputs.py)
and [parcel-connectivity preparation](../utils/create_parcel_down.py) produce
input datasets before a study. Applications that already have the required
inputs do not need these preparation steps.

#### How physical inventories are obtained

[`BMPStrategy`](../src/basin_bmp_sim/bmp_generation/strategy.py) reads the physical
selection, design and cost settings. Each new inventory starts with fresh
bookkeeping: eligible site/practice pairs, the placements accepted so far and
the accumulated cost. The source code calls this **placement state**. It is
updated as BMPs are accepted and discarded when that inventory is complete.
Scientific performance, such as a realized failure or pollutant-removal rate,
is calculated later by the evaluator.

The **inventory format**, also called its schema, specifies the fields that
generation, evaluation and storage agree to use. These include practice and
parcel identifiers, dimensions, treatment fractions and costs.
[`domain.inventory`](../src/basin_bmp_sim/domain/inventory.py) checks those rules.
Other domain checks validate parcel IDs and drainage connections. The
**landscape domain** is the complete collection of represented parcels,
including parcels where no BMP can be placed. Such parcels can still contribute
loads or upstream area to a wetland. Eligibility restricts placement while the
full landscape remains available for the relevant scientific calculations.
See [complete landscapes](standalone_generation.md#polygon-measurements-and-complete-landscapes)
and the [inventory format](standalone_generation.md#inventory-format-and-provenance).

[`SavedInventorySource`](../src/basin_bmp_sim/outputs/inventory_sources.py) reads
existing inventories from a completed standalone ensemble or a completed run
that retained them. It verifies the saved configuration, record contents and
landscape description. Each worker receives filenames and verified metadata,
then opens its own files or database connections. It reads the original IDs,
seeds, designs, costs and recorded hashes. The original generation GIS and cost
files need not be reopened; the new evaluator still needs its own scientific
inputs.

A saved source can contain a retained subset, such as inventory IDs 3 and 7.
The new run evaluates those original IDs without renumbering them. It rejects a
requested ID that is absent. Planner- or optimizer-defined BMP collections can
also be translated into the same format; see [externally specified inventories](model_integration.md#python-api-and-planner-defined-inventories).

### A3–A4. Evaluate inventories across parameter sets and replicates

A **factory** is the preparation function that creates a configured evaluator.
It can validate scientific parameters, read input tables and prepare reusable
arrays before any inventory is evaluated. In the evaluation YAML,
`factory: package.module:create_evaluator` gives Python the module and function
to load. The model-integration guide provides a [complete configuration example](model_integration.md#evaluation-configuration)
and explains [how to implement the preparation function and evaluator](model_integration.md#implement-an-evaluator).

The two calls have different purposes:

```python
factory(parameters, input_files) -> evaluator
evaluator(inventory, rng) -> metric_values
```

The first prepares the model for one parameter set. The second calculates one
inventory's response. Here `rng` is a NumPy **random-number generator** initialized
from an evaluation seed. The evaluator uses it for the stochastic processes it
represents. A deterministic evaluator can ignore it. The framework supplies a
fresh inventory copy to each call, so a model cannot change the inventory used
by later evaluations.

An optional **experiment** specifies how many parameter sets and replicates to
run, which parameters vary between sets and which inventory IDs to include. For
a complete design, the number of evaluations is selected inventories × parameter
sets × replicates. Each sampled parameter set is shared across all selected
inventories. The [experiment configuration](uncertainty_analysis.md#configure-a-crossed-and-nested-experiment)
includes a worked YAML example and explains which distributions are supported.

[Evaluation configuration](../src/basin_bmp_sim/config/evaluation.py) turns the
validated settings into an `EvaluationPlan` used by execution. The shared
[`iter_evaluation_replicates`](../src/basin_bmp_sim/execution/experiments.py)
constructs the seeds and identifiers for each replicate. The
[evaluation functions](../src/basin_bmp_sim/execution/evaluation.py) prepare the
evaluator and check each returned result. This is the specific connection
between general framework execution and model-specific science.

The evaluator declares **metrics**: response names, units, locations and the
spatial and time periods each value represents. These declarations form the
[public evaluation rules](../src/basin_bmp_sim/contracts/evaluation.py). Every
result must contain the declared finite values. A paired response supplies both
the condition with the inventory and its corresponding reference condition;
the framework calculates **change = scenario − baseline**. The analysis settings
specify whether an increase or decrease is beneficial. Optional individual-BMP
contributions must sum to the overall change. See [metric declarations](model_integration.md#metric-declarations)
and [paired baselines](model_integration.md#paired-baseline-and-scenario).

Each study uses one evaluation definition. Reevaluate retained inventories in
another run to compare a different formulation, using compatible response
quantities and scientific conditions. A matching metric name or seed alone
does not establish that two models represent the same experiment.

### A5–A6. Summarize responses and save results and progress

Summary calculations consume the validated responses; they do not execute the
scientific model. [Streaming summaries](../src/basin_bmp_sim/analysis/streaming_summary.py)
update statistics as each inventory finishes. [Evaluation summaries](../src/basin_bmp_sim/analysis/evaluation_summaries.py)
and [experiment analysis](../src/basin_bmp_sim/analysis/experiment_analysis.py)
provide calculations over retained results.

[`config.analysis`](../src/basin_bmp_sim/config/analysis.py) parses targets,
objectives, trajectory settings and response grids. It checks basic structure
and values before checking metric-dependent choices against the declared
responses. Study planning and standalone analysis use the same rules for
analysis settings; the analysis modules calculate results from the validated settings.

Both paths use [`decision_support`](../src/basin_bmp_sim/analysis/decision_support.py)
for target attainment, whole-inventory affordability and cost effectiveness.
It applies the same rules to each evaluation, including unknown-cost status,
and produces counts and fractions for all evaluations or a particular parameter
set. Live summaries update those counts as results arrive; record analysis
calculates them from saved responses under its requested criteria. Physical
cost and implementation summaries count each inventory once, independently of
those repeated scientific evaluations.

Optional
[attributed trajectories](../src/basin_bmp_sim/analysis/attributed_trajectories.py)
summarize actual modeled sequence states when supplied, or accumulate the
reported individual BMP contributions in the inventory's specified order. The
report labels those scientific meanings separately.

The `outputs` modules write standalone [inventories](../src/basin_bmp_sim/outputs/inventories.py),
[studies](../src/basin_bmp_sim/outputs/studies.py) and the
[streaming store](../src/basin_bmp_sim/outputs/stream_store.py).
**Retention** means which information remains on disk after execution: summaries,
individual response records, or full inventory and response details. Summaries
cannot reconstruct individual records that were not retained.

A **manifest** is saved run metadata describing completion status, inputs,
requested and completed counts, and recorded file hashes. A **checkpoint** is
saved progress used to resume interrupted work. For streaming execution, a
SQLite database transaction saves one completed batch's response records,
summary state and inventory progress together. If the batch fails, those
partial changes are rolled back. Resume starts from the last committed batch
and recalculates the unfinished inventories with their original seeds. Changed
inputs invalidate the checkpoint. See [storage and recovery](study_execution.md#streaming-storage-and-recovery).

Completion metadata is published only after the required checks and worker
cleanup succeed. This distinguishes a completed ensemble from the partial files
an unsuccessful run may leave behind.

### A7–A8. Analyze completed runs and create figures

[`analyze_strategies`](../src/basin_bmp_sim/execution/analyze_inventory.py) reads
verified completed results and combines [strategy comparisons](../src/basin_bmp_sim/analysis/strategy_comparison.py),
metric objectives and ensemble summaries into a report. It can describe
response distributions, target attainment, costs and spatial implementation
without repeating the scientific evaluations.

[`outputs.streaming`](../src/basin_bmp_sim/outputs/streaming.py) owns the shared
completed-result reader. Its read session checks the manifest, published
summary, saved configurations and SQLite checkpoint as parts of the same run.
It opens the database read-only and rechecks artifact identities when reading
finishes. Summary access, retained-record inspection, inventory reuse and exact
analysis use this same verification boundary. Reading completed results does
not prepare an evaluator or reopen its original scientific assets.

The record iterators expose the rows that were actually retained, including
partial details selected with `detail_ids`. They do not establish complete
scientific coverage. The records analyzer adds checks for the expected
inventory × parameter-set × replicate grid and the contents of each record.
Code that stops iterating early must explicitly close the iterator so its
database connection and final checks are completed; see the
[Python reading example](study_execution.md#read-saved-results-from-python).

For a standard database run, the default analysis reads the summaries saved
during execution and uses their original target, budget and cost-effectiveness
settings. Selecting
`analysis_mode: records` asks it to calculate summaries again from the completed
individual response records. This supports new targets, budgets and
cost-effectiveness settings, and exact empirical statistics for retained responses.
For a completed run, write those new criteria in a separate analysis YAML;
the original saved study configuration stays unchanged. A study's `analysis`
settings can select records for its initial report before execution.
The complete originally selected evaluation grid must be present. Uniformly
retained metric subsets can be analyzed; an omitted metric cannot be requested.
Compact records support scalar response analyses; detailed records
also preserve inventories and any individual-BMP contributions requested during
evaluation. Records-mode attributed curves are always rebuilt from complete
inventories and impacts or actual modeled sequence states. The new analysis
can reuse the saved trajectory settings or specify its own budgets, count grids
and history retention.
Otherwise the report omits the curves and explains the missing or incompatible
information; it does not reuse the original summary's curves. Exact analysis
holds retained records in memory.
Records omitted by the retention settings cannot be reconstructed. Missing
required records or requested metrics cause an explicit error.
See [ensemble analysis](ensemble_analysis.md#analyze-completed-runs) for the
configuration, retained-information requirements and interpretation.

Comparisons requiring explicitly paired scientific evaluations use
[`compare_matched_evaluations`](../src/basin_bmp_sim/analysis/experiment_analysis.py)
with matching retained records. General strategy reports do not assume that
coincident inventory IDs establish scientific pairing. These analyses describe
the evaluated implementations; they do not optimize a new implementation plan.

[`inventory_figures`](../src/basin_bmp_sim/analysis/reporting/inventory_figures.py)
creates the plots and a plot index listing their filenames and any unavailable
figures. [`report_study`](../src/basin_bmp_sim/execution/study.py) coordinates
analysis and plotting, then publishes a report manifest tied to the completed
study. Result hashes are checked before publication. With complete retained
diagnostic records, the same analysis can export scientific tables to CSV;
[diagnostic export](ensemble_analysis.md#scientific-diagnostic-exports) preserves
the inventory, parameter-set and replicate identities beside every table row.

### A9. Coordinate execution

[`run_study`](../src/basin_bmp_sim/execution/study.py) processes the named
inventory ensembles in sequence. Within one ensemble, a **worker** is a process
that owns prepared model inputs and performs assigned evaluations. With one
worker, evaluation runs in the calling process. With multiple workers, separate
Python processes perform calculations concurrently. The parent process owns
summary updates and output writes.

The streaming runner [reads or generates inventories](../src/basin_bmp_sim/execution/stream_inventory.py)
and sends bounded batches to [worker sessions](../src/basin_bmp_sim/execution/stream_workers.py).
Each worker prepares one evaluator per parameter set and evaluates an inventory's
complete parameter-set/replicate grid. Results are combined in requested
inventory order. A **batch** is the group of inventories whose results are
committed together; its size affects temporary memory, checkpoint frequency and
how much work must be repeated after interruption.

There is one scientific ensemble execution engine. The word **streaming**
describes how it processes bounded batches and updates summaries as results
arrive. The study's `execution` section selects workers, batch size and
retention. Whether inventories are generated or read from saved files is a
separate input choice.

The runner checks input identities at batch boundaries and before completion.
Normally exiting worker sessions close before a completed manifest is published.
[Study execution](study_execution.md#individual-commands) describes the commands
and current configuration.

## B. Inside a selected scientific implementation

### B1–B2. Prepare once, reuse the evaluator

The bundled preparation function is
[`science.annual.evaluator:create_evaluator`](../src/basin_bmp_sim/science/annual/evaluator.py).
It reads the scientific settings named by `input_files.model_config`, applies
supported parameter overrides and prepares input arrays through
[annual configuration](../src/basin_bmp_sim/config/annual/inputs.py) and
[`PreparedAnnualInputs`](../src/basin_bmp_sim/science/annual/inputs.py).
It does not regenerate BMP placements or costs. Files referenced by the bundled
formulation are discovered through [`config.annual.assets`](../src/basin_bmp_sim/config/annual/assets.py);
other model integrations must declare their own scientific input dependencies.

The current bundled preparation function supports outer parameter overrides for
`bmp_fail_rate` and `bmp_fail_reduction`, plus the explicit
`feedlot_practice_codes` declaration. Other scientific settings and distributions
come from the formulation configuration and input tables. Both bundled
formulations can sample those distributions within a replicate. The scientific
meaning of the draw determines whether it represents variability, incomplete
knowledge or a mixture; its position in the execution loop does not establish
that interpretation.

The combined [distribution validator](../src/basin_bmp_sim/config/input_distributions.py)
parses each input row and converts its units once, then uses the same canonical
statistics for numeric-schema and physical-domain checks. Numeric and unit
errors anywhere in the table take priority over physical-bound errors. To keep
that reporting order, the validator retains the first physical-error message
while completing the remaining numeric checks. It retains no table-wide
statistics cache and does not change the input frame. The standalone numeric
and physical validators keep their separate contracts; a physical-only check
skips rows without an applicable domain.

Each prepared annual evaluator keeps a `PreparedAnnualInputs` snapshot for
its parameter set. Its tables and lookup values are read-only by convention and
reused across that evaluator's calls, avoiding repeated input processing.
**Mutable scientific state** is the working information that a calculation
changes, such as remaining pollutant loads after a BMP is applied. It starts
fresh for every evaluation; reusing prepared inputs must not carry one
inventory's changes into the next evaluation.

`open_evaluator` manages the lifetime of prepared resources and calls an optional
`close()` method after success or failure. A preparation function that fails
before returning must release any resources it already allocated. See
[resource ownership and state](model_integration.md#resource-ownership-and-state).

### B3–B4. Initialize a fresh realization and apply scientific methods

Every bundled inventory evaluation creates an
[`AnnualScientificContext`](../src/basin_bmp_sim/science/annual/context.py).
The context links the prepared snapshot through `inputs` to that evaluation's
configuration, logger, supplied random-number generator and scientific seed.
A separate
[`AnnualModelRealization`](../src/basin_bmp_sim/science/annual/realization.py)
owns the sampled baseline, changing loads, BMP responses and animal feeding
operation (AFO) accounting. Both the context and mutable realization belong to
one evaluation. The evaluator checks that the physical inventory's landscape,
geometry and practices are compatible with the selected model.

For PLET/RUSLE, each validation or sampling pass indexes its input rows before
processing parcels. Parameter and concentration lookups preserve NULL-PID
defaults, exact overrides and the surviving row order; hydrology retains its
strict classification and parcel matching. The temporary indexes avoid repeated
full-table scans and do not modify the prepared snapshot. Parameter and
concentration row access reuses a temporary values matrix for each input table,
preserving pandas' row coercion without rebuilding a selected DataFrame for
every parcel. Returned row values and metadata are isolated from the source
table and later selections. Parameter
rows keep their canonical-name column; concentration rows keep their original
column set because numeric coercion can affect identifier and group strings.
Statistics remain parsed after selection and the shared-draw cache check, so
unused or overridden rows and rows covered by a cached draw are not eagerly
interpreted. Matrix storage scales with its source table and is released with
the current pass. Numeric parcel matching does not change the original parcel
identifiers used for random streams, and
`sample_group` still controls shared draws. Indexes and sampled-value caches
belong to the current pass, so they cannot carry sampled values between
evaluations.

[The formulation registry](../src/basin_bmp_sim/science/formulations/registry.py)
owns the supported definitions and configuration selection. It can be inspected
without importing executable scientific methods. The
[builder](../src/basin_bmp_sim/science/formulations/builder.py) owns
`validate_formulation_selection`: it selects a definition, verifies its process
and BMP-response implementations, and returns the validated definition. Annual
configuration validation and input preparation call this builder entry point.
The builder also constructs the method plan used by each realization. This
dependency runs from the builder to the registry; the registry does not import
the builder or its scientific implementations.

[BMP-response methods](../src/basin_bmp_sim/science/bmp_response/registry.py),
AFO processes, hydrology, sediment calculations, mass accounting and outlet
delivery update that evaluation's state. Loads, efficiency, failure and other
supported scientific draws can vary between replicates while the inventory
remains fixed. For each ordered placement, the realization applies its response,
reconciles signed parcel mass changes and accounts for delivery to outlets in
one operation that returns the completed scientific BMP record. The evaluator
returns the completed calculations as the declared metrics and any requested
individual-BMP impacts. [Bundled formulations](bundled_models/model_overview.md)
and [BMP simulation](bundled_models/bmp_simulation.md) explain the science and units.

Set `diagnostics: true` in the evaluation YAML to request scientific detail in
addition to declared response metrics. The bundled annual evaluator can return
parcel and BMP tables, PLET/RUSLE calculation inputs, AFO accounting tables, and
the actual modeled outlet state after each ordered placement. These diagnostics
belong to that evaluation's scientific state. They are stored with detailed
records or the inventories selected by `execution.detail_ids`, and remain
separate from the immutable physical inventory. See [annual diagnostics](bundled_models/annual_execution.md#scientific-diagnostics).

### B5. Integrate another scientific model

A custom evaluator can use statistical equations, another watershed model or an
external program. It owns conversion of the inventory into model inputs,
scientific execution, state reset and aggregation to the declared responses.
It follows the same preparation and evaluation calls as B1–B2 while supplying
its own calculations in place of B3–B4's annual classes. It declares its input
files and uses the supplied random-number generator according to its documented
sampling policy.
[`reference_backend.inventory_demo`](../src/reference_backend/inventory_demo.py)
provides a small working example. Follow [model integration](model_integration.md)
for the complete interface.

## C. Shared contracts, reproducibility and verification

### C1–C3. Preserve meaning across scientific evaluations

A software **contract** is the set of required fields, units and behavior that
two components agree to use. The framework checks these rules when it reads an
inventory or accepts a model result. **Provenance** records where the inputs,
software and results came from, including their content fingerprints.

| Support | Contributor responsibility |
|---|---|
| C1 — Random-number streams | [`common.random_streams`](../src/basin_bmp_sim/common/random_streams.py) assigns reproducible seeds to parameter-set, inventory and replicate IDs. [`config.experiments`](../src/basin_bmp_sim/config/experiments.py) draws named parameter sets for execution. Completed-result reading checks the recorded parameter-set structure, finite values and distribution support, and uses those saved values without rerunning the sampler. Physical generation separates placement and cost draws. [`science.random_streams`](../src/basin_bmp_sim/science/random_streams.py) provides named streams inside bundled science. Preserve the intended sharing and separation when adding draws; reproducible seeds alone do not establish statistical independence. |
| C2 — Inventory and metric rules | Keep physical record definitions in `domain` and response declarations in `contracts.evaluation`. Check supported designs, units, spatial mapping and baseline/scenario meanings where those data enter their owning component. |
| C3 — Input integrity and completed outputs | [`common.paths`](../src/basin_bmp_sim/common/paths.py) prevents outputs from overwriting inputs. [`common.provenance`](../src/basin_bmp_sim/common/provenance.py) fingerprints declared inputs and discoverable software. [`common.json_io`](../src/basin_bmp_sim/common/json_io.py) provides finite JSON encoding and safe file publication. Output modules determine when a run qualifies as complete. |

These checks detect persistent changes to declared inputs. They cannot discover
every undeclared dependency or detect a change made and reversed between checks.
See [run integrity](study_execution.md#run-integrity-and-provenance).

[`artifact_json_bytes`](../src/basin_bmp_sim/common/json_io.py) supplies the same
indented JSON encoding for standalone inventories and hashes of inventories
generated during execution. It preserves the platform's newline convention.
When reading saved inventories, the framework retains the original artifact's
recorded hash rather than changing its identity to match a new serialization
or host's line endings.

### C4. Exercise the production paths

[Acceptance checks](../src/basin_bmp_sim/verification/acceptance.py) exercise the
evaluator's declared interface, repeated calculations, isolation of inventory
copies and resource cleanup. [Portability checks](../src/basin_bmp_sim/verification/portability.py)
compare serial and separate-process studies, completed resume and reporting.
Regression tests cover further failures, including interrupted batches and
abrupt worker exits. These checks establish software behavior under their test
conditions; scientific calibration and empirical predictive evaluation remain
separate work.

Choose regression coverage around the responsibility being changed:

- **A2:** check eligibility, physical dimensions, costs and inventory validity
  independently of the scientific evaluator.
- **B3–B4:** check units, conservation or accounting relationships, paired
  baselines and repeated evaluation of the same inventory before revising
  expected results.
- **A5/A7:** check the meaning of each statistic and agreement between retained
  records and incremental summaries for the quantities they share.
- **A6/A9:** exercise failed publication and cleanup as well as successful runs;
  confirm that failed work cannot acquire a completed manifest.

The [package architecture tests](../tests/test_package_architecture.py) check
dependency direction using resolved absolute and relative imports, including
names imported from parent packages. Completed-output readers and numerical
analysis stay independent of execution. Formulation definitions stay independent
of their implementations, and the formulation modules have no explicit import
cycles. These static checks complement the runtime tests of model-independent
execution; dynamically constructed import names still require runtime coverage.

## Contributor checks

Install the scientific, plotting and test dependencies and run the regression
suite from the repository root.

```bash
python -m pip install -e ".[annual,dev]"
python -m pytest tests
python scripts/check_docstrings.py
```

[Package metadata](../pyproject.toml) defines the dependencies for every
installation. The core supports inventory generation and independent model
execution. The `annual` extra adds the bundled scientific models, GIS and
workbook input utilities, and plotting; `reporting` adds plotting alone.
The `dev` extra supplies pytest, PyArrow and XlsxWriter for the regression
suite, including Arrow string and Excel workbook cases, and psutil for process
measurements. The `hydrology` extra adds WhiteboxTools for parcel connectivity
preparation.

From the repository root, `python -m pip install -r requirements.txt` is an
equivalent convenience command for the editable `.[annual,dev]` installation.
[The requirements file](../requirements.txt) delegates to the package metadata
so dependency declarations have one owner.

Every maintained Python module and named function needs a NumPy-style
docstring, including private and nested helpers, methods, scripts and tests.
Use a concise purpose statement, document arguments under `Parameters`, and
describe returned or yielded values under `Returns` or `Yields`. Record units,
array dimensions, side effects and raised exceptions where they are part of
the contract. Methods can omit `self` and `cls`; standalone functions should
document explicit context arguments.

The docstring checker reads source without importing it. It checks coverage,
parameter names against signatures, and the structure of parameter/result
entries; reviewers still need to verify scientific meaning and prose accuracy.
It also runs through `tests/test_docstring_coverage.py`. To check a subset, use
`python scripts/check_docstrings.py src/basin_bmp_sim/science`.

For changes confined to the model-independent workflow, a lighter environment
supports these focused checks.

```bash
python -m pip install -e ".[dev,reporting]"
python -m pytest tests/test_standalone_generation.py tests/test_streaming_ensemble.py tests/test_study.py tests/test_model_independent_core.py tests/test_independent_model_modes.py tests/test_independent_model_analysis.py
```

The independent-model checks exercise fixed deterministic, parameter-perturbed
deterministic and stochastic calculations. They compare serial execution with
actual spawned participants while blocking the bundled annual stack, and check
both analysis paths against independently calculated numerical expectations.

With `.[annual,dev]`, check shipped documentation/examples and water-quality
integration explicitly.

```bash
python -m pytest scripts/test_documentation.py
python -m pytest scripts/test_water_quality_integration.py
```

Set `BASIN_BMP_PORTABILITY_STUDY` to a study YAML before invoking the
two-worker configuration test. A skipped test leaves that study unverified.

```bash
python -m pytest tests_cfg/test_study_spawn_integration.py
```

Changes to predictions also need review of scientific assumptions, units and
calibration.

### Measure study execution

With the development dependencies installed, the
[benchmark script](../scripts/benchmark_study.py) runs the normal study and
report commands in separate fresh processes. It uses the supplied study
unchanged. Start with a small representative workload, then compare runs while
changing one setting at a time; keep seeds, formulations, inventories,
parameter sets, retention and batch size fixed when comparing worker counts.

```bash
python scripts/benchmark_study.py study.yaml outputs/benchmark --workers 2
```

The destination must be new. It contains `run/`, streamed command logs in
`logs/`, and `measurement.json`. Measurements include separate execution and
reporting times, sampled process-tree RSS, actual completed counts, software
and input identities, SQLite row counts and checkpoint sizes, and output bytes
before and after reporting. The script checks that reporting preserves the
completed run files. Use `--no-report` to measure execution alone, or
`--sample-interval 0.1` to sample every tenth of a second. Failed commands keep
their logs, partial outputs and a failed measurement, and return a nonzero code.

Aggregate RSS sums the command and its observed descendants simultaneously;
shared pages count in each process, so this is not unique physical memory.
Sampling can miss brief peaks, and an unknown peak is recorded as `null`.
The benchmark process and its preflight and artifact inspection are outside
the measured phases. Output sizes are logical file bytes, with logs measured
separately. These measurements describe the selected workload and host;
compare larger ensembles before concluding that memory has reached its bound.

## Package verification

Build one wheel (an installable Python package archive) and create a fresh
virtual environment without system site packages. Run these commands from the
repository root; choose new environment and evidence directories.

```bash
python -m pip wheel --no-deps -w dist .
python -m venv ../basin-bmp-wheel-env
```

Activate that environment so `python` selects its interpreter:

| Shell | Activation command from the repository root |
|---|---|
| Bash | `source ../basin-bmp-wheel-env/bin/activate` |
| Windows Command Prompt | `..\basin-bmp-wheel-env\Scripts\activate.bat` |
| Windows PowerShell | `..\basin-bmp-wheel-env\Scripts\Activate.ps1` |

The [installed-distribution helper](../scripts/verify_installed_distribution.py)
copies the independent examples and runs the installed commands in an external
workspace. It rejects editable installations, inherited system packages and
project imports outside the new environment. Use the actual wheel filename if
the project version differs from this example. Complete the core stage before
installing reporting dependencies:

```bash
python -I -m pip install dist/basin_bmp_sim-0.1.0-py3-none-any.whl
python -I scripts/verify_installed_distribution.py core examples/independent ../installed-wheel-evidence --wheel dist/basin_bmp_sim-0.1.0-py3-none-any.whl
python -I -m pip install "dist/basin_bmp_sim-0.1.0-py3-none-any.whl[reporting]"
python -I scripts/verify_installed_distribution.py reporting examples/independent ../installed-wheel-evidence --wheel dist/basin_bmp_sim-0.1.0-py3-none-any.whl
```

Each stage runs `pip check`, verifies installed wheel member bytes and metadata,
and preserves command logs. The core stage checks all three scientific modes,
generated and saved inventory sources, and numerical analysis without plotting
or annual-model dependencies. The reporting stage runs the original summary
study, creates figures and collects the actual host's acceptance/portability
evidence. Its verification copy changes only `execution.retention` to `detailed`
and `execution.batch_size` to 2, preserving the 144-evaluation scientific grid.
This makes the serial/spawn comparison include all individual responses as well
as summaries. The original example files remain unchanged.

`core.json` and `reporting.json` identify successful stages. `logs/` retains
command output, `workspace/` retains the copied inputs and run artifacts, and
`evidence/` contains evaluator acceptance and the actual host's portability
report. Reporting requires the same wheel, helper, interpreter and completed
core artifacts. A failed stage keeps its logs. For a complete retry, use a fresh
environment and evidence directory, starting with core dependencies. Reports remain unsigned local
observations, and absent platform evidence remains absent.

### Automated Windows and Linux checks

Run the manually triggered
[Dependency verification workflow](../.github/workflows/dependency-verification.yml)
from GitHub Actions on the branch being reviewed. It builds one wheel and gives
that same artifact, helper and example inputs to fresh Linux and Windows jobs.
The installed-wheel jobs operate outside a checkout. They publish separate host
artifacts, and a final job validates both completed stage receipts before
submitting scientific evidence to the existing release gate. A missing or
unfinished host remains pending; mismatched or changed complete evidence fails.

Inspect `installed-wheel-Linux`, `installed-wheel-Windows` and
`architecture-release-readiness` alongside the regression-matrix artifacts.
The matrix checks three Python/pandas combinations on both hosts, including
the complete script suite, water-quality integration and docstrings.
The readiness JSON covers evaluator
evidence; acceptance of the whole change also requires the regression jobs to
succeed. Workflow configuration alone does not establish a Windows or Linux
result; inspect the actual completed run and its artifacts.

## Release evidence

Collect evidence on actual Windows and Linux hosts using matching framework,
evaluator and study inputs. The independent example requires `.[dev,reporting]`;
other evaluators also require their scientific dependencies.

```bash
python -m basin_bmp_sim.verification.local_verification examples/independent/study.yaml evidence --workers 2
```

The collector writes `acceptance.json` and the current host's `windows.json` or
`linux.json`. It does not silently reduce the configured workload. Use a small
streaming study with at least two selected inventories per strategy,
`batch_size >= 2` and 2–64 workers for portability checks. Acceptance probes the
first two selected inventories for every strategy/parameter set using replicate
1, including repeated and fresh-instance evaluations and a caller-failure
cleanup case. Portability compares serial/spawned scientific summaries and all
retained records, then checks completed resume and reporting.

The shipped independent study uses summary retention, so that direct command
compares summaries and zero individual response records. Use the installed
helper above for a separate detailed fixture, or explicitly set detailed
retention in matching verification studies on both hosts when complete
individual-response comparison is required.

Place both hosts' reports together and review them:

```bash
python -m basin_bmp_sim.verification.release_gate --acceptance evidence/acceptance.json --windows evidence/windows.json --linux evidence/linux.json --report evidence/readiness.json --require-ready
```

A complete review returns `ready_for_architecture_release_review`; missing
evidence produces `pending_evidence`. `--require-ready` makes a pending review
exit nonzero. Invalid or incompatible supplied evidence fails validation.

The [evidence contract](../src/basin_bmp_sim/verification/report_contract.py)
binds reports to configuration, declared scientific inputs, the evaluator
contract, framework source and the selected factory's entrypoint source.
[Identity construction](../src/basin_bmp_sim/verification/release_evidence.py)
normalizes text line endings and excludes checkout locations; absolute paths
written into configuration remain content. Scientific assets retain byte
identity. Each operating system compares against its own serial run;
cross-platform floating-point byte equality is not required.

Reports are unsigned local evidence. Confirm their origins, regenerate stale
reports and review the recorded limitations. Report publication is atomic per
file, not for the whole bundle. A completed-resume check does not establish
recovery from every interrupted external model. Place programmatic spawning
calls inside an `if __name__ == "__main__":` guard in an importable script.

## Reproducibility expectations

Record the framework revision, evaluator implementation, configuration, input
files and random seeds for each scientific analysis. Source contents contribute
to execution fingerprints. Finish partial work in its original environment or
start a new output directory after changing code or inputs. Preserve completed
records and their hashes; reporting reads the verified saved results without
repeating the scientific model.

Reproducible calculations do not establish that uncertain inputs or model
assumptions are empirically valid. Review scientific units, parameterization,
process coverage, uncertainty interpretation and observations independently of
software checks.
