# Bundled annual evaluation and diagnostics

[Repository guide](../../readme.md) | [Model formulations](model_overview.md) | [Model integration](../model_integration.md)

The statistical and PLET/RUSLE formulations evaluate annual nutrient and
sediment exports through shared scientific kernels. The framework supplies a
fixed physical inventory to
`basin_bmp_sim.science.annual.evaluator:create_evaluator`, which applies its
placements in order to the current scientific state. The same evaluation can
return scalar outlet responses, BMP contributions and detailed scientific tables.

Both formulations are included in the [default installation](../../readme.md#install).
The [East Fork examples](../../examples/east_fork/readme.md) provide complete
inputs for both formulations. Use [study execution](../study_execution.md) for
`basin-bmp-run` and `basin-bmp-report`, and the
[input/output reference](input_output_reference.md) for annual scientific tables.

## Fixed-inventory evaluation

### Compatible physical and scientific inputs

Prepare an annual formulation YAML and a physical inventory whose host and
treated parcel IDs refer to that formulation's hydrologic domain. Scientific
inputs must cover the full modeled landscape, including parcels ineligible
for BMP placement. A subset inventory leaves the other parcels contributing
to baseline and scenario loads.

A supplied complete-landscape fingerprint must match the prepared parcel IDs,
areas, perimeters and drainage links. This verifies those recorded quantities.
Scientific compatibility still requires consistent physical design meanings,
geometry preparation and hydrologic assumptions. The
[physical generation guide](../standalone_generation.md) describes domain
preparation and supported design families.

The annual adapter validates known IDs, configured CPS codes, design families,
treatment dimensions and upstream relationships. It accepts at most one
placement per host parcel and CPS. An infield treatment covers its full host.
Grassed and wetland designs require their required design metadata and consistent
fractions, and wetland contributors must be upstream of the host. Wetland
parcel IDs cannot contain commas or surrounding whitespace. Treatments follow
inventory order. The physical strategy determines placement probabilities,
designs, costs and stopping settings before scientific evaluation.

### Evaluation configuration

The file-based runners discover scientific assets referenced by
`input_files.model_config`, including spatial domains, outlets, BMP response
inputs, HUC tables and configured AFO inputs. Paths in the formulation YAML
resolve relative to that file, while evaluation asset paths resolve relative
to the evaluation YAML. Discovered and explicitly declared files are
fingerprinted and protected against output overlap. Scientific evaluation
loads response and environmental inputs; the inventory already specifies
physical choices and costs. A direct Python call
to `create_evaluator` must supply the resolved scientific assets itself.

This example assumes a formulation with only TN and an outlet named `O1`.

```yaml
schema_version: 1
evaluation_base_seed: 901
factory: basin_bmp_sim.science.annual.evaluator:create_evaluator
input_files:
  model_config: formulation.yaml
metrics:
  - name: TN_export
    unit: kg/yr
    spatial_support: outlet
    location_ids: [O1]
    temporal_support: annual
    paired_baseline: true
targets:
  - name: nitrogen_reduction
    metric: TN_export
    location: O1
    quantity: change
    operator: '<='
    threshold: -100
```

Declare `<pollutant>_export` for every configured pollutant, using its normalized
name, and include every configured outlet. Units and support must match the
adapter's independently declared `kg/yr`, `outlet`, `annual` and paired-baseline
semantics. The runner rejects mismatches without unit conversion. Here the
target specifies a reduction of at least 100 kg/year from the paired modeled
baseline. Choose thresholds appropriate to the analysis.

Reuse retained inventories to compare compatible formulations. Align metric
semantics, scientific experiment identifiers and forcing assumptions before
interpreting matched comparisons. The same evaluation seed alone cannot
establish equivalent physical forcing across different formulations.

### Scientific response, parameter sets and replicates

Each evaluator call creates a fresh scientific realization. Its baseline and
scenario share sampled load-generation state. The adapter samples configured
pathway efficiencies and failures, applies the supplied treatments to remaining
loads, and performs signed mass accounting. It retains the inventory's physical
designs and cost, including unknown cost, without further placement, design or
economic draws.

Outlet export sums parcel areal load rates multiplied by parcel area and the
configured parcel-to-outlet delivery coefficients. Nutrient and sediment
coefficients can differ. The paired baseline is the modeled delivered load.
Observed outlet means remain separate scientific inputs. Scenario values use
final treated loads. `change` is scenario minus baseline, so reductions are
negative and increases remain signed. Overlapping outlets cannot be summed as
disjoint loads.

A parameter set fixes the scientific assumptions shared by its replicates.
For example, an outer draw of failure probability represents uncertainty about
that probability, while replicate-specific failure events represent conditional
BMP outcomes. The optional factory parameters include `landscape_seed` and
`response_seed` for [persistent field maps and shared practice coefficients](persistent_landscapes.md).
For [pathway uncertainty](pathway_uncertainty.md) and [partial BMP exposure](bmp_exposure.md),
declare the assumptions in the formulation YAML.

The factory also supports `bmp_fail_rate` and `bmp_fail_reduction`, the
multiplier on efficiencies when failure occurs. The
following illustrative experiment varies failure probability across five
parameter sets and evaluates ten stochastic replicates within each.

```yaml
parameters:
  bmp_fail_reduction: 0.25
experiment:
  parameter_sets: 5
  replicates: 10
  parameter_draws:
    bmp_fail_rate:
      classification: epistemic
      distribution: uniform
      low: 0.05
      high: 0.25
  sources:
    - name: bmp_failure
      classification: aleatory
      scope: bmp
      description: Conditional failure events for the sampled probability
```

The outer draw overrides the formulation's failure probability and stays fixed
within its parameter set. Justify the bounds and uncertainty classifications
for the study. Fixed scientific distributions with no stochastic failures can
isolate physical inventory variability. The
[uncertainty guide](../uncertainty_analysis.md) explains the ensemble hierarchy
and the roles of inventories, formulations, parameter sets and replicates.

### Animal feeding operations and features

Fixed inventories support the bundled AFO concentration-increment method with
PLET/RUSLE and the mass-based method with either annual formulation. The
[AFO guide](animal_feeding_operations.md) specifies inputs and equations. Animal
counts, manure allocation and other uncertain scientific inputs are sampled
once for each baseline. Field and direct feedlot sources remain separate.
Ordinary field BMPs leave the direct feedlot source unaffected. Where mass-based
manure recovery is configured, a feedlot BMP can increase receiving-field
nutrient export, delivered using each receiving parcel's own outlet factors.
The practice code alone does not imply recovery.

If the formulation defines `feedlot_bmp_cps`, explicitly declare the same set of
integer codes in the evaluation parameters, even for inventories with no
feedlot placements.

```yaml
parameters:
  feedlot_practice_codes: [313]
```

These are fixed source-targeting semantics. They must match the formulation
and cannot be sampled as scientific uncertainty parameters. Omit the field or
use an empty list when the formulation has no feedlot codes. Cross-model
comparisons require agreement on this source targeting as well as the domain.
Configured feedlot codes must belong to the infield practice family.

A physical `feature` design identifies a facility independently of its host.
Set `feature_id` to its scientific `afo_id`, `pid` to its host parcel and
`area_ha` to its modeled `feedlot_area_ha`. Supply `length_m` for length-based
costing. The generator uses facility dimensions for corresponding cost
components. The evaluator checks facility identity and area, retains the
supplied cost, and does not establish engineering validity of the length.

Feature designs contain no parcel-treatment fractions or treatment CSV rows.
Join placements to facility geometry by `feature_id` or hosts by `pid`.
Feature-specific annual evaluation requires exactly one configured AFO at the
selected host. A host with multiple operations is rejected for this design,
as is a non-feedlot feature. The broader core generator supports multiple
features on one parcel, subject to the selected evaluator's capabilities.

A full-host infield feedlot placement remains valid as a source marker with
project-level or unknown costs. It acts on the combined feedlot source if
multiple operations share the host. Its whole-parcel footprint is unsuitable
as a facility area for dimension-based costing. Receiving-field manure changes
are scientific consequences and add no physical installations to the inventory.

## Scientific diagnostics

Set `diagnostics: true` in `evaluation.yaml` to request the scientific detail
behind each response. Set `execution.retention: detailed` in the study to keep
that detail for every evaluation, or use `execution.detail_ids` to retain full
records for selected inventory IDs. This uses the same model realization and
random draws that produced the declared metric values.

```yaml
# evaluation.yaml
schema_version: 1
# Include the remaining required evaluation fields shown above.
diagnostics: true
trajectory:
  history: all
  response_grids:
    - metric: TN_export
      location: O1
      direction: decrease
      bmp_counts: [0, 5, 10, 20]
      reference: outlet_mean
```

The optional `reference: outlet_mean` requires a positive `mean` for this
pollutant and outlet in the scientific `outlet_stats` table. Omit that field
when no observed reference is available. It is a normalization reference,
not a replacement for the paired modeled baseline. `history: all` retains all
requested original-order paths and response-grid vectors; use the default
`history: sample` for bounded path storage. See [trajectory interpretation and
storage](../ensemble_analysis.md#attributed-trajectories-and-budget-curves).

Each full evaluation record contains `diagnostics` with `schema_version: 1`,
`model: annual`, named `tables`, the actual modeled `sequence`, and any supplied
`reference_values`.

| Diagnostic table | Scientific contents |
|---|---|
| `bmps` | One record per ordered placement, with physical identity/cost, signed removed mass, realized response and relevant source accounting. |
| `parcels` | Parcel IDs and baseline/final annual load rates by pollutant, in kg/ha/year. |
| `bmp_summary` | Practice-level summaries and a realization rollup. |
| `load_parameters` | PLET/RUSLE hydrology, concentrations and process parameters when applicable. |
| `afo_manure_assignments` | Manure receivers, allocation and source relationships when present. |
| `afo_load_components` | Baseline/final feedlot and manure-field source loads. |
| `afo_mass_ledger` | Per-receiver nutrient production, application and export accounting. |
| `afo_operation_budgets` | Baseline and final TN/TP balances for each operation, including direct runoff, field application and frequency of supply limits. |
| `afo_operation_states` | The same annual flows at step 0 and after each placement, including its ID and the unexplained mass. |
| `afo_manure_bmp_effects` | Collection/recovery effects and induced receiving-field changes when present. |

Tables appear when the relevant scientific calculation produces them. Undefined
scientific table cells use JSON null. All rows retain the physical
`realization_id`; the enclosing evaluation supplies its parameter-set and
replicate identifiers. Avoid pooling replicated physical costs as independent
installations. The [AFO guide](animal_feeding_operations.md#outputs-and-accounting)
explains repeated operation quantities and signed source changes.

`sequence` records the actual outlet values after each original-order BMP.
These values capture serial interactions and changing remaining loads. They
are distinct from a generic attribution that merely partitions an overall
change. Both depend on the original order. Neither supplies the result for an
arbitrary reordered or selected subset; evaluate that inventory to obtain it.

Read full records using `iter_retained_evaluations` or export diagnostic CSVs
through a records analysis:

```bash
basin-bmp-analyze analysis.yaml outputs/analysis/decision_report.json --diagnostics-dir outputs/analysis/diagnostics
```

The analysis YAML needs `analysis_mode: records` and a `results_dir` for the
completed run. Diagnostic export requires complete diagnostic records across
the evaluated grid. It writes table CSVs and an `index.json` with source
identities and row counts; see [diagnostic exports](../ensemble_analysis.md#scientific-diagnostic-exports).

## Randomness and parallel execution

The annual adapter records `annual-named-science-v1` as `evaluator_rng_policy`.
It draws a root from the evaluation RNG and derives named streams for
parameter/group draws, hydrology, surface and groundwater concentrations,
statistical loads, animal populations and days, excretion, manure allocation,
management, export and AFO hydrology. Shared `sample_group` and inherited
hydrology semantics remain active. Animal rows sharing an operation and species
are distinguished by within-group row order, which must remain stable for
matched experiments.

BMP efficiency draws are keyed by host PID, CPS, parcel/feature identity and
pollutant. Failure and per-placement recovery use separate streams. Given the
same root and unchanged identities, additional BMPs or a different placement
order do not reassign other placements' response draws. Final responses still
depend on treatment order through interactions, depletion and recovery. Named
streams also retain any dependence introduced by shared groups or equations.

Matching roots requires the same realization, parameter-set and replicate
identifiers and evaluation seed policy. The independent framework separates
physical/economic seeds from scientific evaluation seeds. Generated and saved
inventories use the same batch engine, with worker count selected in the study's
`execution` settings. Each worker prepares one evaluator per parameter set and
starts a fresh scientific realization for every call. Changing worker count
preserves study identity and seeds.
Consult [study execution](../study_execution.md) for scheduling and resume.

## Source organization and validation

| Source area | Responsibility |
|---|---|
| `config/annual/` | Scientific YAML and input validation, spatial preparation and scientific asset discovery. |
| `science/annual/evaluator.py` | Prepares the bundled evaluator, validates fixed inventory meanings and returns metric values, impacts and optional diagnostics. |
| `science/annual/inputs.py` | Reusable prepared scientific inputs and the complete hydrologic domain, held by a prepared evaluator. |
| `science/annual/context.py` | Configuration, random generator and scientific seed for one evaluation, with an `inputs` reference to its prepared snapshot. |
| `science/annual/realization.py`, `state.py` | Fresh baseline and changing scientific state for one evaluation; each ordered placement returns a completed record after treatment, mass accounting and outlet delivery. |
| `science/formulations/` | Statistical and PLET/RUSLE load generation and process methods. |
| `science/bmp_response/`, `science/afo/`, `science/accounting/` | BMP response, animal/manure processes and scientific accounting. |
| `science/annual/diagnostics.py` | JSON-safe scientific tables and actual ordered outlet states. |
| `execution/stream_inventory.py` and `outputs/streaming.py` | The common execution engine, checkpointing and retained results used by all evaluators. |

The complete scientific domain includes parcels that cannot host a BMP but
contribute loads or drainage connections. Preparation validates geometry, IDs,
coverage, distributions, units, parameter bounds and active AFO relationships.
Prepared tables and lookup values are read-only by convention and reused by
the same evaluator. Each evaluation creates a new context referring to those
inputs and a separate realization with fresh load arrays, manure state and
response records. Physical generation owns inventory selection and costs;
scientific evaluation retains those supplied decisions.

The shared engine fingerprints configurations, scientific assets and
discoverable evaluator source, verifies them at batch boundaries and publishes
completion after evaluator resources close. Keep inputs unchanged during
execution. [Study recovery and provenance](../study_execution.md#run-integrity-and-provenance)
describes resume, output protection and the limits of content hashing.
