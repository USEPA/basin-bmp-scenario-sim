# Tutorial: generate, evaluate and investigate uncertainty

[Project overview](../../readme.md) | [Documentation](../../readme.md#framework-guides)

This two-parcel example shows how the framework connects physical BMP implementation to a scientific calculation and its uncertainty. The parcels have different eligible practices, relative selection weights and areas. The generator samples placements and designs, including custom practice code `8001` with a grassed physical design. A small **evaluator**—the model function called for each inventory—then calculates an illustrative recharge response. Its formula and inputs demonstrate the software; they are not a calibrated hydrologic model. The [bundled annual models](../../docs/bundled_models/annual_execution.md) provide the water-quality example.

From the repository root, install with `python -m pip install -e .` and run these commands with a fresh output directory.

```bash
basin-bmp-run examples/independent/study.yaml outputs/independent_study
basin-bmp-report outputs/independent_study
```

The study evaluates 12 inventories with three parameter sets and four replicates per combination: 144 scientific evaluations. It uses `execution.retention: summary`, so the completed run saves aggregate statistics and bounded response samples. Inspect `outputs/independent_study/report/decision_report.json`; `report/figures/plot_index.json` lists the figures and explains skipped plots. To report the same completed study again, give `basin-bmp-report` a new directory with `--output-dir`. For a new run that keeps full inventories and response records, change `execution.retention` to `detailed`, keep the other execution settings and choose a fresh output directory. The [reuse guide](../../docs/study_execution.md#reuse-identical-inventories) shows how another study can read those saved inventories through `inventory_source`.

## 1. Implementation variability

[strategy.yaml](strategy.yaml) defines how to generate 12 physical inventories, each with up to two BMPs. Field A supports two practices; Field B supports one. Costs are sampled separately from placement/design. No budget cap is imposed, so cost sampling does not change which BMPs are accepted. Detailed retention saves the inventories in `runs/illustrative_strategy/stream.sqlite`, including each placement's host, practice, design, treated parcels and realized cost. The [verified inventory reader](../../docs/study_execution.md#streaming-storage-and-recovery) reads those records without changing the database. A manifest is the run's completion record, including fingerprints used to check that its saved inputs and results have not changed.

## 2. Deterministic scientific evaluation

[evaluation.yaml](evaluation.yaml) supplies an alternative deterministic scientific definition (`increment_sd_mm: 0`) that can evaluate the same 12 saved inventories. The illustrative response multiplies the maximum treated fraction per parcel by its area, then estimates a recharge increment. The maximum is a proxy, not a geometric union. Baseline and scenario values use identical baseline assumptions. Differences across outcomes arise from the physical inventories; cost has no role in the scientific function.

The comparison below runs this configuration on saved inventories. Inspect its `summary.json` for scenario and baseline recharge volume, signed change, treated-area proxies and the fraction attaining the illustrative recharge target. The deterministic calculation should not be interpreted as a physical prediction.

## 3. Crossed and nested scientific uncertainty

[parameter_perturbation.yaml](parameter_perturbation.yaml) keeps the scientific calculation deterministic while drawing three `increment_mm` values uniformly between 5 and 15 mm. Each parameter set evaluates all 12 inventories once, for 36 evaluations. Within a fixed parameter set, repeating an inventory would reproduce its response, so this example needs only one replicate. Differences across parameter sets show the effect of the uncertain increment while preserving each inventory's placements, designs and costs.

The shipped study selects [experiment.yaml](experiment.yaml), which combines those parameter draws with conditional stochastic variation. Each parameter set evaluates all 12 inventories with four response replicates per combination. Each replicate draws a normal increment centered on its parameter set's `increment_mm`, with standard deviation 2 mm, and clamps negative draws to zero. The physical inventory and parameter set stay fixed across those replicates. `run_manifest.json` records sampled parameters; `summary.json` reports the descriptive finite-grid variance partition and target fractions conditional on parameter sets. Costs and BMP counts are counted once per inventory.

Classifying the mean increment as epistemic and conditional repetitions as aleatory is an illustrative scientific interpretation. In a real study justify those assumptions, distributions and scopes with evidence. Read [uncertainty experiments](../../docs/uncertainty_analysis.md) for limitations of the decomposition.

### Repeat the entire study

The [replicated study](replicated_study.yaml) compares two placement limits with [the same scientific experiment](experiment.yaml). The [replication guide](../../docs/independent_replications.md) shows how to run it and interpret the Monte Carlo standard errors of both strategies and their paired difference.

### Compare scientific modes with fixed inventories

These definitions use the same evaluator, metric declarations and recharge target:

| Definition | `increment_mm` (mm) | `increment_sd_mm` (mm) | Parameter sets × replicates | Evaluations for 12 inventories |
|---|---|---:|---:|---:|
| Deterministic: [evaluation.yaml](evaluation.yaml) | Fixed at 10 | 0 | 1 × 1 | 12 |
| Deterministic with parameter perturbations: [parameter_perturbation.yaml](parameter_perturbation.yaml) | Three uniform draws from 5 to 15 | 0 | 3 × 1 | 36 |
| Parameter and conditional stochastic variation: [experiment.yaml](experiment.yaml) | Three uniform draws from 5 to 15 | 2 | 3 × 4 | 144 |

Generate the physical inventories once, then run each scientific definition against that completed source. Run these commands from the repository root with fresh output directories:

```bash
basin-bmp-generate examples/independent/strategy.yaml outputs/independent_modes/inventories
basin-bmp-stream outputs/independent_modes/inventories examples/independent/evaluation.yaml outputs/independent_modes/deterministic --source-kind inventory --retention detailed
basin-bmp-stream outputs/independent_modes/inventories examples/independent/parameter_perturbation.yaml outputs/independent_modes/parameter_perturbation --source-kind inventory --retention detailed
basin-bmp-stream outputs/independent_modes/inventories examples/independent/experiment.yaml outputs/independent_modes/stochastic --source-kind inventory --retention detailed
```

The two experiments use the same parameter-draw specification and evaluation base seed, so their recorded `increment_mm` values match. Their replicate counts and `increment_sd_mm` settings differ. Detailed retention keeps individual evaluation records for inspection. Each run's `summary.json` still counts 12 physical inventories for costs and BMP counts, alongside its 12, 36 or 144 scientific evaluations. Saved inventory IDs, hashes, designs and costs remain the same across the three runs.

## 4. Analyze implementation and outcomes

The opening `basin-bmp-run` command writes the study's `analysis.yaml`. Its `basin-bmp-report` command reads the completed results and summarizes practice occurrence frequencies, joint budget/recharge attainment and cost per positive recharge increment. The default report uses the saved summaries and their original target and budget settings.

### Report the three scientific modes

After the four commands in the mode comparison above, use [mode_comparison.yaml](mode_comparison.yaml) to analyze all three completed runs and create their figures:

```bash
basin-bmp-analyze examples/independent/mode_comparison.yaml outputs/independent_modes_report/decision_report.json
basin-bmp-plot outputs/independent_modes_report/decision_report.json outputs/independent_modes_report/figures --metric recharge_volume --location basin
```

This configuration uses `analysis_mode: records` to read the complete responses saved by `--retention detailed`. It calculates exact empirical distributions and adds the same $1,500 budget, at least 100 m³ recharge-increase target and cost-effectiveness definition to every mode. The scientific model is not called again. In the analysis YAML, `results_dir` paths are relative to that file; the command's output paths are relative to the repository root.

Open the new `decision_report.json`. Its three `strategies` entries are labels for the scientific modes applied to the same physical population. Each entry's `evaluated_implementation.n_inventories` is 12; `decisions.n_evaluations` is 12, 36 or 144. Compare `decisions.targets.recharge_goal` with `decisions.joint_budget_targets.recharge_goal` to distinguish environmental success from success within budget. Read `decisions_by_parameter_set` for conditional attainment. The comparison describes sensitivity to scientific assumptions; it does not rank alternative implementation strategies. Open `figures/plot_index.json` for figure filenames and reasons for skipped plots.

For another target or budget, copy the comparison YAML, adjust its `results_dir` paths for the copy's location, change the criteria and choose a new report file and figures directory. The completed run directories and their saved configurations remain the source record. A complete set of retained responses supports new scalar targets, budgets and cost-effectiveness settings; omitted metrics cannot be recovered. See [analysis of retained results](../../docs/ensemble_analysis.md#analyze-completed-runs) for configuration and memory requirements.

The separate [analysis.yaml](analysis.yaml) is used by the [single-strategy streaming example](../../docs/study_execution.md#single-strategy-streaming), whose output is `outputs/manual/stream`. All budgets and targets in these examples are illustrative.

## 5. Adapt to your own study

Replace the synthetic parcel attributes with your own landscape identifiers, dimensions and eligibility. Preserve the source GIS layer and identifier mapping. Select suitable practice design families and document weights and constraints. Replace the demonstration preparation function (`factory`) with one that creates your own evaluator, and declare its environmental responses, units, locations, time periods and scientific input files. Keep inventories fixed for structural comparisons, and use separate evaluation output directories. See [generation](../../docs/standalone_generation.md), [evaluation](../../docs/model_integration.md), and [ensemble interpretation](../../docs/ensemble_analysis.md).

See [study execution](../../docs/study_execution.md) for source choices, the `execution` settings, retention and recovery.
