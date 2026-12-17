# Basin BMP Simulation Framework

`basin-bmp-sim` is a **model-agnostic framework for uncertainty analysis in watershed best management practice (BMP) planning**. It generates spatially explicit collections of BMPs, evaluates their environmental effects using a selected scientific model, and analyzes the resulting ensembles. It separates **what is implemented** from **how its effects are calculated**, so the same BMP inventories can be evaluated under different model formulations, parameter assumptions and stochastic response replicates.

The framework provides inventory generation, scientific experiment execution, reproducible random sampling, result storage, ensemble analysis and figures. A scientific model supplies the calculations of environmental response through a small Python interface. The repository includes annual statistical and PLET/RUSLE water-quality formulations and an illustrative recharge model; other models can implement the same interface.

## Uncertainty in watershed BMP planning

Watershed outcomes depend on which BMPs are installed, where they are placed, their designs and their costs. These quantities are often uncertain when planning begins, particularly where implementation depends on voluntary participation. Once installed, the practices may experience different pollutant loads, operating conditions, maintenance and failures. Their effects also depend on drainage connections and the transport of pollutants through the watershed. Incomplete observations, uncertain parameters and alternative representations of those processes add uncertainty to predictions.

The framework is intended to help **make important dimensions of uncertainty explicit, propagate them through scientific calculations, and understand their consequences for BMP planning**. It supports investigation of response distributions, target attainment and the sensitivity of conclusions to implementation and scientific assumptions. The resulting target-attainment fractions describe the configured experiment; their relevance depends on the evidence supporting its inputs and assumptions.

## Ensemble analysis

The framework distinguishes four elements of an uncertainty experiment:

| Element | Meaning |
|---|---|
| **BMP inventory** | One collection of practices with specified locations, physical designs, treatment relationships and costs. An inventory ensemble contains alternative implementations. |
| **Model formulation** | The equations and process assumptions used to predict an inventory's environmental effects. |
| **Parameter set** | One set of scientific assumptions for that formulation, including values that can define distributions or failure probabilities. |
| **Replicate** | Another scientific evaluation with the inventory, formulation and parameter set held fixed. The evaluator draws new values for the stochastic quantities it represents. |

For each formulation, selected inventories are evaluated across parameter sets and their replicate sets. For example, 12 inventories evaluated with three parameter sets and four replicates yield **144 scientific evaluations**, while still representing only 12 physical implementations. Physical cost summaries and implementation frequencies count each inventory once. Response summaries describe the scientific evaluations and their conditional variation; cost-per-benefit summaries use evaluations with known costs and positive benefit.

Ensemble analysis includes environmental response distributions, changes from paired baselines, costs, target attainment, conditional summaries and a descriptive variance partition. Reusing the same inventories under different formulations helps examine whether conclusions depend on the scientific representation. An observed, planned or optimized inventory can also be evaluated as a fixed benchmark. Each study currently uses one scientific evaluation definition; formulation comparisons use separate evaluations of shared inventories.

To compare many inventories on the same possible landscape, [cross a map seed with shared parameter draws](docs/crossed_parameters.md) and [inspect the contributions to variation](docs/crossed_factor_analysis.md). The annual formulations support [persistent background loads](docs/bundled_models/persistent_landscapes.md) and [partial treatment exposure](docs/bundled_models/bmp_exposure.md). The statistical formulation also supports [uncertain pathway fractions](docs/bundled_models/pathway_uncertainty.md).

Two figures in the [uncertainty analysis and experimental design guide](docs/uncertainty_analysis.md) illustrate the approach:

- **[Framework summary](docs/uncertainty_analysis.md#framework-summary-figure).** Hypothetical implementation strategies produce inventories with different practice mixes and locations. Each inventory is evaluated with multiple formulations, their own parameter sets and nested replicate sets.
- **[Ensemble analysis](docs/uncertainty_analysis.md#ensemble-analysis-figure).** Illustrative costs, pollutant reductions, conditional replicate distributions and budget–target relationships show what the resulting ensembles can reveal.

Both bundled water-quality formulations can use fixed or stochastic scientific inputs. Neither formulation inherently assigns uncertainty only to parameters or only to replicates. The experiment defines what varies at each level; the guide explains that distinction and the interpretation of the resulting statistics.

## Quick start

### Install

Activate a Python 3.10 or later environment and run this command from the repository root.

```bash
python -m pip install -e .
```

This installs all six commands and the Python dependencies for both annual models, inventory generation, GIS and workbook preparation, analysis, figures, benchmarking and tests. The editable install picks up source changes in this checkout. Rerun the command when dependencies change.

Two input preparation tasks use external programs. [Parcel routing](docs/bundled_models/create_parcel_down.md) may download WhiteboxTools on first use. [PLET input preparation](docs/bundled_models/model_overview.md) needs GDAL’s `ogrinfo` only to rename a layer to `parcels`. The bundled studies already include their inputs.

### Run a study

Run the small East Fork study in a fresh output directory and report its results.

```bash
basin-bmp-run examples/east_fork/statistical/deterministic/study.yaml outputs/east_fork_smoke
basin-bmp-report outputs/east_fork_smoke
```

The study evaluates three physical inventories for each of two implementation strategies. The run command performs the scientific calculations and saves their results. The report command analyzes those completed results and creates figures. Open `outputs/east_fork_smoke/report/decision_report.json` for numerical summaries and `outputs/east_fork_smoke/report/figures/plot_index.json` for the figure list.

East Fork exports and targets cover the modeled parcel sources (38.03% of the domain) and illustrative animal operations. See the [source balance and delivery assumptions](examples/east_fork/delivery.md).

This example uses `summary` retention. Before a new run, choose `compact` to preserve individual responses for later target or budget questions, or `detailed` to also preserve every evaluated inventory for another scientific evaluation. See the [retention choices](docs/study_execution.md#source-execution-and-retention) before running a larger experiment. To create another report of a completed study with the same settings, use `basin-bmp-report STUDY_DIR --output-dir NEW_REPORT_DIR` with a new report directory.

The example's input files have distinct roles:

| Input | What the user specifies |
|---|---|
| `study.yaml` | The named inventory ensembles to compare, shared scientific evaluation, execution settings and requested analyses. |
| Strategy YAML | Eligible BMP types and sites, selection weights, designs, costs, inventory count and stopping conditions. A study can also reference previously saved inventories. |
| `evaluation.yaml` | The model to call, its scientific inputs, reported quantities and units, parameter sets, replicates and targets. |
| `formulation.yaml` | The bundled annual model's equations, process options and input datasets. Other scientific models can use their own input formats. |

See the [configuration guide](docs/study_execution.md#configuration-roles) for how these files connect. The [East Fork tutorial](examples/east_fork/readme.md) includes four water-quality configurations and a larger 3,000-evaluation experiment. The [independent tutorial](examples/independent/readme.md) uses a two-parcel recharge example and compares fixed deterministic, parameter-perturbed deterministic and stochastic responses on the same saved inventories.

## Framework guides

Start with the [architecture walkthrough](docs/development.md) for an explanation of the main software components and their interactions. For a new analysis, define the physical inventories, select a scientific evaluator, then choose execution, retention and analysis settings. An **evaluator** is the callable model implementation that accepts an inventory and returns environmental quantities with declared units, locations and time periods.

One ensemble execution engine handles generated and saved inventories. A study's `execution` settings choose worker count, batch size and retained detail. Keeping full inventories permits further scientific evaluations without regenerating placements, designs or costs. Keeping a complete set of individual response records permits later analyses of different targets or budgets without rerunning the model: select `analysis_mode: records` in a new analysis YAML that points to the completed results. Set it under `study.analysis` before execution when the initial report should use records. Completed study configuration remains part of the saved run record. The default summary analysis of a database run uses its saved statistics and original decision settings. See [running and reusing studies](docs/study_execution.md) and [analysis of completed results](docs/ensemble_analysis.md#analyze-completed-runs) for the required retention and configuration.

Completed-result readers verify the saved run's metadata and files without preparing a scientific model or reopening the original GIS and scientific datasets. Reading selected records for inspection does not imply that a complete ensemble was retained; full-ensemble record analysis checks that coverage explicitly.

The following directory describes every framework guide in `docs/`.

| Guide | Scope |
|---|---|
| [Uncertainty analysis and experimental design](docs/uncertainty_analysis.md) | Uncertainty dimensions, both conceptual figures, formulation-specific parameter sets, replicates, controlled experiments, sampling scopes and variance interpretation. |
| [Inventory generation and GIS inputs](docs/standalone_generation.md) | Strategy settings, eligibility, relative selection weights, designs, costs and stopping rules; parcels, sub-parcel sites, connectivity, inventory records and GIS exports. |
| [Model integration and inventory evaluation](docs/model_integration.md) | How a model becomes an evaluator: preparation, scientific inputs and response declarations, paired baselines, reuse of prepared inputs, externally specified inventories, individual BMP impacts and optional scientific diagnostics. |
| [Independent study replications](docs/independent_replications.md) | Repeat a study with fresh random draws and estimate Monte Carlo standard errors for means and paired strategy differences. |
| [Study execution and run integrity](docs/study_execution.md) | How to connect input files, generate or reuse inventories, run and report a study, choose retained results, and recover interrupted work. |
| [Ensemble analysis and graphical reporting](docs/ensemble_analysis.md) | Response summaries, implementation frequencies, target and budget attainment, cost effectiveness, strategy comparisons, plot families, actual/attributed trajectories and scientific diagnostic exports. |
| [Framework architecture and development](docs/development.md) | Labeled architecture figure, a step-by-step explanation of data and calculations, source organization, extension points, contributor tests, packaging and reproducibility checks. |

## Bundled annual water-quality models

The two bundled formulations estimate annual pollutant loads from parcels and at watershed outlets. They share BMP response and delivery calculations but use different representations of baseline loads.

- **Statistical formulation:** uses supplied pollutant export rates or their distributions, BMP efficiency assumptions and parcel-to-outlet delivery coefficients.
- **PLET/RUSLE formulation:** uses annual runoff and infiltration calculations based on the Pollutant Load Estimation Tool (PLET), pollutant concentrations and applicable Revised Universal Soil Loss Equation (RUSLE) erosion calculations.

These implementations demonstrate how the framework can support different scientific representations. Application-specific input preparation and scientific evaluation are needed for their use in a watershed. Their supported parameter settings, stochastic inputs and limitations are documented below. Both run through the same fixed-inventory evaluator. Optional scientific diagnostics retain detailed tables and the actual sequence of modeled BMP effects. Set `diagnostics: true` in the evaluation definition and keep detailed records to inspect parcel loads, BMP effects and animal/manure accounting through the same result-analysis tools. The [East Fork diagnostic walkthrough](examples/east_fork/readme.md#inspect-scientific-tables-and-actual-ordered-effects) gives a small runnable example.

| Guide | Scope |
|---|---|
| [Annual model formulations](docs/bundled_models/model_overview.md) | Statistical and PLET/RUSLE equations, load generation, runoff, erosion, pathways, delivery and preparation of scientific inputs. |
| [BMP processes](docs/bundled_models/bmp_simulation.md) | Treatment fractions, efficiency and failure, sequential treatment of remaining loads, wetlands and grassed waterways. |
| [Configuration and input/output reference](docs/bundled_models/input_output_reference.md) | Formulation YAML, GeoPackage/CSV schemas, units, fixed and stochastic inputs, inheritance and output fields. |
| [Animal feeding operations](docs/bundled_models/animal_feeding_operations.md) | Concentration-increment and mass-based manure calculations, feedlots, receiving-field selection, source-targeted recovery, costs, input tables and illustrative datasets. |
| [Annual evaluation and diagnostics](docs/bundled_models/annual_execution.md) | Fixed-inventory scientific evaluation, ordered BMP effects, detailed diagnostics, random streams, input checks and scientific validation needs. |
| [Parcel connectivity preparation](docs/bundled_models/create_parcel_down.md) | Preparing immediate downstream relationships from a digital elevation model and checking the resulting parcel network. |

For a reproducible analysis, preserve the inventory sources, scientific inputs, seeds, saved run metadata, software environment and repository revision. [Contributing](contributing.md) · [License](license.md)
