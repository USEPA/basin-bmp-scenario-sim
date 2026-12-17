# Uncertainty analysis and experimental design

[Repository overview](../readme.md) · [Execution](study_execution.md) · [Analysis and figures](ensemble_analysis.md)

The framework separates uncertainty in **what is implemented** from uncertainty in **the response to that implementation**. This guide explains the experimental units, the two conceptual figures and the configuration of controlled experiments. The figures describe a hypothetical watershed; their locations, costs and responses are illustrative.

## Dimensions of watershed uncertainty

Watershed BMP outcomes depend on the practices installed, the loads they intercept and their performance under local conditions. The same treated area or expenditure can produce different outcomes when practices occupy different positions in a drainage network. Adoption, installed dimensions and costs can vary. Loading, transport, maintenance and failure can also vary even when the physical inventory is fixed. Limited observations and alternative process representations add uncertainty about how to predict those effects.

An experiment makes selected dimensions explicit, assigns scientifically justified values or distributions, and propagates them to common response metrics. Separate the source of uncertainty from its interpretation.

| Dimension | Examples of what can vary | How it enters an experiment |
|---|---|---|
| Implementation and design | Practice types, sites, sizes and treatment relationships | Different physical inventories or implementation strategies |
| Economics | Installation and maintenance cost assumptions | Inventory costs; binding budgets can also change which practices are installed |
| Model formulation | Loading equations, treatment mechanisms, pathways and connectivity representations | Separate evaluations of the same inventories with compatible formulations |
| Scientific parameters | Load-rate coefficients, efficiency distributions, failure probabilities | Alternative parameter sets within a formulation |
| Conditional scientific response | Realized loading, treatment performance or failure events | Replicate evaluations with inventory, formulation and parameter set held fixed |

**Aleatory** describes variability conditional on the specified model and parameters. **Epistemic** describes incomplete knowledge. **Structural** uncertainty concerns the representation of the system and is commonly epistemic; **mixed** is useful when available evidence does not separate these interpretations. For example, an uncertain failure probability and a failure event drawn conditional on that probability occupy different levels of an experiment. A distribution or RNG stream does not establish the classification or independence of its draws.

The modeled dimensions define the scope of the results. More simulations improve Monte Carlo precision but do not supply missing processes, observations or defensible distributions. A decision to compare two strategies is itself part of the experimental design, not necessarily a random variable.

## Experimental units and terminology

| Term | Meaning |
|---|---|
| Implementation strategy | Rules for eligible sites and practices, relative selection weights, physical designs, optional costs and stopping conditions. |
| Physical inventory / inventory realization | One ordered collection of installed practices, with host and optional feature IDs, designs, treatment fractions and optional realized costs. |
| Model formulation | Equations, process representations and assumptions used to calculate environmental responses. Model structure describes the represented processes, states and connections; the terms overlap. |
| Parameterization | Specification of parameter values, distributions, dependencies and spatial assignments for a formulation. |
| Parameter set | A particular set of scientific parameter values used across the selected inventories and their replicates. Parameters may define a conditional response distribution. |
| Replicate | One scientific evaluation at a fixed inventory, formulation and parameter set, with a new draw of the scientific conditions the evaluator samples. |
| [Independent replication](independent_replications.md) | A complete repeat of the study with fresh random streams. Variation among repeat means estimates Monte Carlo error. |
| Ensemble | A collection of inventories, parameter sets or scientific responses. Specify which members are being counted. |
| Scientific evaluator | A callable model implementation that accepts an inventory and returns numerical responses with declared units, locations and time periods. Its preparation function is called a factory. |
| Study | Named generated or saved inventory ensembles sharing one scientific evaluation definition and execution/report settings. |

Forcing, observed domain attributes, initial conditions and execution settings have separate input roles. Changing a removal coefficient changes a parameter; replacing fractional removal with a contact-time relationship changes the formulation. Moving a BMP changes the inventory. Reorganizing Python modules without changing the calculations changes the software organization.

The response schema uses `scenario` for the evaluated condition, `baseline` for its reference and `change` for scenario minus baseline. Optional scientific diagnostics preserve model-specific tables and the evaluated sequence of BMP effects; see [annual evaluation](bundled_models/annual_execution.md).

## Framework summary figure

![Two hypothetical strategies generate three inventories each. Every inventory is evaluated with both model formulations, their formulation-specific parameter sets and nested replicate sets.](figures/framework-overview.svg)

*Figure 1. BMP simulation framework overview.* The maps retain recognizable cover crops, wetlands and grassed waterways so the inventory ensemble represents variation in practice mix and location. They are schematic implementations in a hypothetical watershed.

Each of the two strategies produces three inventories. Every inventory passes through **both** formulations. The statistical formulation uses two parameter sets with four replicates per set, and PLET/RUSLE uses four sets with two replicates per set. Parameter sets are specific to their formulation and shared across inventories. Replicates are nested within an inventory–formulation–parameter-set combination.

For this balanced design, the evaluation count is the number of inventories multiplied by the sum of the parameter-set × replicate counts for the formulations:

\[
N_{\mathrm{evaluations}} = \sum_s I_s\sum_f P_f R_f
  = (3+3)\bigl[(2\times4)+(4\times2)\bigr] = 96.
\]

There are six physical inventories, 16 evaluations per inventory and 48 evaluations per strategy. Scientific repetitions do not create additional installations or costs. A study can choose different numbers of sets and replicates, including one of either.

### Parameter sets versus replicates

For a statistical formulation, one parameter set might specify the mean and dispersion of loading or efficiency distributions and a BMP failure probability. A replicate then draws conditional loads, performance and failure outcomes. For PLET/RUSLE, a parameter set might specify uncertain runoff, erosion or nutrient coefficients. Replicates can still sample environmental inputs or BMP performance if those processes are stochastic. The current [annual evaluator](bundled_models/annual_execution.md) documents which parameters its outer experiment exposes; other scientific inputs are specified in the formulation's input tables.

Neither formulation inherently assigns most uncertainty to one level. The allocation depends on what is fixed, what is sampled and the meaning of those draws. Input-table sampling inside a replicate may represent incomplete knowledge as well as variability. Describe it accordingly. With every input fixed, a deterministic evaluator needs only one replicate; repeating it reproduces the same response.

Use matched forcing for the paired baseline and implemented condition when estimating an implementation effect. Identical seeds across different formulations do not guarantee matched forcing if the models consume their streams differently.

### Voluntary implementation and fixed plans

Where participation is voluntary, candidate sites do not uniquely determine the implemented inventory. Ensembles can represent plausible combinations of uptake, practice choice, location and design. Their realism depends on the eligibility rules, selection weights and constraints, which should reflect the available evidence. The generator's weights are relative conditional selection weights, not independent probabilities of adoption. See [inventory generation](standalone_generation.md).

Observed inventories, producer-developed plans and optimizer-selected layouts can also be evaluated as fixed benchmarks. Planning outputs such as Agricultural Conservation Planning Framework candidate sites can inform eligibility or a specified inventory after conversion to the framework's physical schema. A finite random sample is not guaranteed to contain an optimized layout, and an incompatible layout cannot occur under the specified generator. Replicates of a fixed plan describe performance conditional on implementing it; keep that benchmark separate from draws representing voluntary adoption. See [externally specified inventories](model_integration.md).

## Ensemble analysis figure

![Four panels compare inventory costs, modeled nitrogen reductions, conditional response replicates and whole-inventory target attainment across budgets for the same hypothetical experiment.](figures/ensemble-analysis.svg)

*Figure 2. Ensemble analysis of BMP strategies.* The four panels follow the six inventories and 96 evaluations in Figure 1. All numerical outcomes are invented to demonstrate interpretation.

| Panel | What is summarized | What it can reveal |
|---|---|---|
| A. Inventory cost | One cost per physical inventory. Mixed-practice inventory I2 costs $60,000 under every scientific evaluation. | Variation in economic requirements associated with implementation. |
| B. Outlet response | 24 evaluations per strategy–formulation group, eight per inventory. Nitrogen reduction is `100 × (baseline − scenario) / baseline`, with a positive paired baseline. | Outcome spread and differences among strategies or formulations. The line marks at least 10% reduction. |
| C. Conditional replicates | The same mixed-practice inventory I2 under statistical parameter sets A1 and A2. Four of four A1 replicates and two of four A2 replicates meet the target. | How conditional variability and parameter assumptions affect apparent reliability. Four replicates give limited sampling precision. |
| D. Budget and target | The fraction of all 24 evaluations in a group that both meet the target and have an affordable complete inventory. | How conclusions depend jointly on resources, implementation and formulation. |

At $60,000, panel D gives 11/24 for mixed practices and 7/24 for cover crops under the statistical formulation. PLET/RUSLE gives 7/24 and 10/24 respectively. The strategy ordering changes across formulations even though the physical inventories are unchanged. Evaluations of unaffordable inventories remain in the denominator. This is a joint fraction, not the fraction meeting the target conditional on affordability.

The illustration weights inventories and parameter sets equally within each formulation. Keep formulation-specific results visible; pooling formulations requires justified weights and comparable responses. Variation among parameter sets, inventories, their interaction and replicates can be examined with the partition below. Target fractions remain conditional on the sampled implementation and scientific assumptions.

Panel D evaluates **complete inventories**. The software also supports budget curves for **affordable prefixes** along a specified implementation order using actual modeled sequence states when supplied, or attributed BMP impacts. The report identifies which meaning applies; see [attributed trajectories](ensemble_analysis.md#attributed-trajectories-and-budget-curves).

## Configure a crossed and nested experiment

Generate inventories once, then reuse them across scientific assumptions. Standalone generation produces reusable inventory files; a study with `execution.retention: detailed` retains every evaluated inventory in its database. Saved `inventory_source` entries in another study, or `basin-bmp-stream --source-kind inventory`, use those inventories with the same parallel execution and checkpoints while holding recorded placements, designs and costs fixed. Source choice is independent of the new run's retention choice; see the [reuse example](study_execution.md#reuse-identical-inventories).

For the illustrative stochastic recharge calculation below, copy the [independent example directory](../examples/independent/readme.md) to a working location and edit its [experiment.yaml](../examples/independent/experiment.yaml). Replace that file's existing `experiment` and `targets` blocks with the following blocks; keep its factory, metrics, base seed and fixed parameters, including `increment_sd_mm: 2`. Its sampled `increment_mm` is already absent from fixed `parameters`.

```yaml
experiment:
  parameter_sets: 20
  replicates: 10
  inventory_ids: [1, 2, 3]
  parameter_draws:
    increment_mm:
      classification: epistemic
      distribution: uniform
      low: 5
      high: 15
  sources:
    - name: response_variation
      classification: aleatory
      scope: realization
      description: Conditional variation around the sampled mean recharge increment
targets:
  - name: recharge_goal
    metric: recharge_volume
    location: basin
    quantity: change
    operator: '>='
    threshold: 100
```

Three inventories × 20 parameter sets × ten replicates gives 600 evaluations. Each outer draw is shared across all selected inventories. The common engine calls the model's preparation function once per parameter set in each worker process, with that set's fixed and sampled parameters. The prepared evaluators coexist and are reused across inventory batches; each call must reset its mutable scientific state. The run records all sampled outer values.

The positive `increment_sd_mm` enables conditional response variation in this evaluator. Adding replicates or an `aleatory` source label does not make a deterministic calculation stochastic. For deterministic calculations under uncertain parameters, use [parameter_perturbation.yaml](../examples/independent/parameter_perturbation.yaml), which sets `increment_sd_mm: 0` and one replicate. The [three-mode comparison](../examples/independent/readme.md#compare-scientific-modes-with-fixed-inventories) holds the saved inventories fixed across both choices and the fixed-parameter calculation.

`parameter_sets` and `replicates` must be positive integers. Omit `inventory_ids` to evaluate all available inventories, or supply unique positive IDs forming a nonempty subset. A saved streaming source may retain only selected inventory IDs; those IDs keep their original values even when there are gaps, and a requested missing ID is an error. The complete source ensemble is still integrity-checked. Multiple parameter sets require at least one `parameter_draws` entry. Each draw must be explicitly `epistemic` and absent from fixed `parameters`.

| Numeric outer distribution | Fields and constraints |
|---|---|
| `uniform` | Finite `low` and `high`, with increasing bounds. |
| `normal` | Finite `mean`, positive finite `sd`; the distribution is unbounded. |
| `discrete` | At least two distinct finite numeric `values`, with equal probability. |
| `seed` | A named, full-precision unsigned 64-bit integer. |
| `crossed` | An ordered list of distinct unsigned integer `values` repeated across the other draws. |

A [crossed parameter](crossed_parameters.md) lets each map or other factor level face the same set of remaining parameter draws. The [crossed variance analysis](crossed_factor_analysis.md) separates variation among inventories on the same map from variation between maps. Without this factor, the runner makes independent named marginal draws. The runner does not infer correlations, physical bounds or posterior distributions, and does not automatically reject and resample invalid physical values. Use a scientific workflow with a joint sampler for correlated or constrained parameters.

Optional `sources` entries document a unique `name`, `classification`, `scope` and `description`. Classifications are `aleatory`, `epistemic`, `structural` and `mixed`; scopes are `ensemble`, `parameter_set`, `realization`, `region`, `parcel` and `bmp`. This metadata does not execute sampling. The evaluator implements the scientific effects and dependence.

One study uses one evaluation definition. Formulation comparisons use separate evaluations of retained inventories or separate studies, with compatible metrics and scientific conditions. The crossed runner keeps inventories fixed across parameter sets. To vary adoption or design assumptions, generate additional inventory ensembles. Changing costs under a binding generation budget can also change the physical inventory, so that experiment combines economic and implementation effects.

## Random streams and reproducibility

Outer draws are keyed by base seed, parameter-set ID and parameter name. When a factor is crossed, its level comes from the ordered list and other draws use the within-level response index in place of the full parameter-set ID. Evaluation streams are keyed by base seed, parameter-set ID, inventory ID and replicate ID. They are independent of iteration order and generator/cost streams. A configuration without `experiment` evaluates each selected inventory once using the single-evaluation seed policy.

Evaluators can use the public helper for finer sampling scopes:

```python
from basin_bmp_sim.common.random_streams import scoped_rng

# Draw at a stable, documented point in this evaluation.
root = int(rng.bit_generator.random_raw())
regional_rng = scoped_rng(root, "region", "region-A", "rainfall")
parcel_rng = scoped_rng(root, "parcel", "field-A", "soil_parameter")
bmp_rng = scoped_rng(root, "bmp", "field-A", 1, "failure")
```

Use stable IDs and process names. Reusing a key recreates the stream; retain the generator for successive draws. A realization-specific root shares draws only within that evaluation. Sharing across a parameter set or ensemble requires an appropriate shared root or outer parameter values. A scope label does not choose that root or establish physical independence. The evaluator owns correlations, state resets and baseline/scenario pairing.

## Summaries and finite-grid variance partition

The manifest is the saved record of completion, experiment design, sampled parameters, selected inventories, targets and seed policy. Standard execution stores retained records in `stream.sqlite`. Individual database records retain inventory, parameter-set and replicate IDs, the evaluation seed and the original inventory hash. Counts distinguish physical inventories from scientific evaluations. Costs and BMP counts are summarized once per physical inventory.

For a standard run, summary analysis uses the statistics and decision settings saved during execution. Explicit `analysis_mode: records` recalculates descriptive statistics and can apply new targets, comparison budgets and cost-effectiveness settings to the same scientific evaluations. It requires the complete original inventory × parameter-set × replicate grid for the metrics being analyzed. Uniformly retained metric subsets are supported; omitted responses cannot be reconstructed. Exact record analysis uses memory proportional to the retained data. Changing the analysis criteria does not generate new realizations or alter the scientific assumptions. A new formulation or parameterization requires another scientific evaluation of the inventories. See [retained-result analysis](ensemble_analysis.md#analyze-completed-runs).

For each metric/location/quantity, the experiment reports pooled and conditional statistics and a descriptive partition of its balanced response grid. Let \(Y_{oir}\) be the response for parameter set \(o\), inventory \(i\) and replicate \(r\); \(M_{oi}\) its replicate mean; \(A_o\) and \(B_i\) the respective parameter-set and inventory marginal means; and \(G\) the grand mean. With equal weights, the four terms are:

| Observed component | Mean squared deviation |
|---|---|
| Between parameter sets | \(\operatorname{mean}_o (A_o-G)^2\) |
| Between inventories | \(\operatorname{mean}_i (B_i-G)^2\) |
| Interaction | \(\operatorname{mean}_{o,i}(M_{oi}-A_o-B_i+G)^2\) |
| Within combination | \(\operatorname{mean}_{o,i,r}(Y_{oir}-M_{oi})^2\) |

Their sum is the empirical population variance of the finite grid, up to floating-point error. Units are squared response units; fractions are null when total variance is zero. A singleton axis has zero observed variation, which says nothing about unrepresented real-world uncertainty.

The decomposition describes this experiment. It is not an unbiased estimator of population variance components, causal attribution or Sobol analysis. Finite replicate noise affects the cell and marginal means. Within-combination variation is aleatory only when its draws represent aleatory sources. Shared inventories and parameter sets also make pooled evaluations dependent; pooled counts do not justify independent-draw confidence intervals.

Targets specify a declared metric/location, `scenario` or paired `baseline`/`change`, inclusive `<=` or `>=`, and a finite threshold in the metric's units. Attainment counts and empirical fractions are reported overall and by parameter set. Use conditional results to assess whether a pooled conclusion persists across assumptions. See [ensemble analysis](ensemble_analysis.md) for cost comparisons, matched formulation contrasts, output schemas and plotting commands.
