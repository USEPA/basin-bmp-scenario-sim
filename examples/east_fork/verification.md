# Verifying the East Fork studies

The four [published designs](readme.md#choose-a-study) and a paired field
experiment answer different questions. The published designs show what
happens when each revision chooses and prices its own placements. The paired
experiment applies the same intervention to the same fields on both revisions.
In both comparisons, **benefit = no-BMP export − scenario export** at outlet
1, in kg/year. A negative benefit means an increase.

## Rerun the comparisons

Use two separate checkouts, one for each revision. Install the annual and
development dependencies in separate environments and run the commands from
the root of the indicated checkout. Keep result directories outside the
checkouts. In this example, `current` and `original` are siblings. The three
directories `after`, `before` and `comparison` are new siblings of those
checkouts. Ensure that the active Python interpreter and the two
`basin-bmp-*` commands belong to the same environment.

First, in `current`, generate the common inventories using the corrected
eligibility table and run all four published designs.

```bash
python -m pip install -e ".[annual,dev]"
python -m scripts.east_fork_matched ../after/matched
python -m scripts.east_fork_studies ../after
```

Next, in `original`, activate its environment and use the same scripts with
that revision's installed model. The replay file supplies the exact same
placements, treatment designs, identifiers and booked costs.

```bash
python -m pip install -e ".[annual,dev]"
python ../current/scripts/east_fork_matched.py ../before/matched --replay ../after/matched/inventories.json
python ../current/scripts/east_fork_studies.py ../before
```

Return to `current` and its environment to generate both tables.

```bash
python -m scripts.east_fork_verification ../before ../after ../comparison
```

The [study runner](../../scripts/east_fork_studies.py) stages each input
directory, requests detailed retention, runs simulation and reporting, then
exports scalar records from verified completed runs. It checks all three
pollutants against summed sequential BMP impacts and checks the reconstructed
decision counts against the published summaries. It keeps historical
inventory prices at their recorded precision. The independent comparison
uses inclusive arithmetic on the saved values. A disagreement with a
published hit count stops the export for investigation, including a possible
rounding or threshold boundary case.

Allow for 3,021 annual evaluations per revision plus the matched experiment.
The large study uses five workers by default and a batch size of ten. Lower
`--workers` to reduce concurrent memory use. The small studies run serially.
Use `--study statistical_deterministic` for a short check, or
`--collect-only --study full` to export an existing detailed large study
from `full/runs` under the specified root. Each export needs a fresh CSV
path. The comparison command supports `--only matched` or `--only studies`.
It can also run directly on the scalar exports and matched inventories,
without running the models again.

## Published designs

| Export | Alternatives | Grid per alternative | TN reduction | Budget |
|---|---|---:|---:|---:|
| `full.csv` | Mixed 100, mixed 300, cover 300 | 100 × 5 × 2 | 42,000 kg/yr | $600,000 |
| `statistical_deterministic.csv` | Cover 10 and 20 | 3 × 1 × 1 | 100 kg/yr | $20,000 |
| `plet_rusle_deterministic.csv` | Cover 20 | 3 × 1 × 1 | 100 kg/yr | $20,000 |
| `plet_rusle_stochastic.csv` | Cover 20 | 3 × 2 × 2 | 100 kg/yr | $20,000 |

Each grid crosses inventory IDs, parameter sets and replicates in that
order. The two revisions share inventory seeds and evaluation coordinates.
An eligibility change can select different fields from the same seed.
Differences in these runs combine changes in the physical inventories and
the scientific calculations. Compare ranks within each row of this table.

## Matched field experiment

The [matched runner](../../scripts/east_fork_matched.py) uses physical base
seed 42 and scientific base seed 901. For each of 24 inventory IDs, it
uses the same ordered set of ten distinct eligible whole fields for each
alternative. The same field can occur in multiple inventories. The three
alternatives are mutually exclusive treatments of the same draw. Eligibility
reflects the example's dominant-cropland rule excluding the two animal
operation hosts. Actual field suitability requires local confirmation.

The following fixed rates are expectations of the example's stochastic
price components. Integrate each piecewise linear quantile curve using
trapezoids weighted by percentile width and add the component means.
Book each placement in cents once, then reuse its cost on both revisions.

| Practice | CPS | USD/ha |
|---|---:|---:|
| No-till | 329 | 64.275 |
| Cover crop | 340 | 163.300 |
| Nutrient management | 590 | 86.525 |

Every alternative uses the same 100 kg/yr TN threshold and $20,000 budget.
The experiment fixes the failure rate at zero, with one scientific seed
per inventory ID. This preserves shared no-BMP conditions within a case.
Practice-specific response streams can differ. These are 24 paired draws
per alternative. Pooling across practices would count the same fields again.

| Case | Formulations | Meaning |
|---|---|---|
| `fixed` | Both | Deterministic scientific inputs |
| `variable` | Both | Stochastic scientific inputs, including practice efficiency and animal operation assumptions |
| `mean_loads` | Statistical | Fixed inputs with aggregate background rates set to the expected stochastic rates |
| `vary_loads_only` | Statistical | Same fixed inputs, drawing only those aggregate background rates |

Only the last two cases isolate variability in background load rates. Their
expected rates are 34.5 kg TN, 2.8325 kg TP and 508.75 kg TSS per hectare
per year. Finite draws can have different sample means. The two PLET/RUSLE
input packages have different parameterizations. Matching an input mean
would generally leave different expected outputs through nonlinear processes.
The native fixed and variable contrasts therefore include differences in
both central assumptions and variability.

## Reading the comparison files

Each alternative in `study_comparison.csv` or `matched_comparison.csv`
has three rows. `change` means after minus before. Target, budget and design
counts are labels repeated on all rows. For matched data, the reader verifies
the inventory hashes and fields against the saved inventories. It also checks
that each intervention shares its no-BMP control with the other practices.
Retain the raw CSVs as text when moving them between systems. Spreadsheet
programs can round long integer seeds.

- `placements`, `unique_area_ha`, `placement_area_ha` and `cost_usd` are
  means over physical inventories, counting each once. The first area counts
  a treated host once. The second counts it for every placement.
- TN, TP and TSS columns contain mean annual baseline, scenario and paired
  reduction. The sample SD describes the spread across evaluations. The
  change row omits SD. These are delivered reductions after all interactions.
- `target`, `affordable` and `joint` count evaluations meeting the TN threshold,
  staying within budget and satisfying both conditions, respectively.
  Estimates are fractions. A change of 0.01 is one percentage point.
- [Monte Carlo precision](monte_carlo.md) uses whole inventories and shared
  parameter draws. Change rows resample paired indicator differences.
  Blank precision fields indicate insufficient variation or too few draws
  for the stated procedure. All hits or all misses leave uncertainty unresolved.
- Ranks order mean TN benefit, target probability and joint probability
  separately within each formulation and case. Higher values come first.
  Ties share a rank. Negative rank changes indicate improvement. Single-strategy
  studies have no rank. Observed rank changes are descriptive.

## What these checks establish

Run `python -m pytest tests scripts` for regression, documentation and
water-quality checks, including [independent hand calculations](../../docs/bundled_models/independent_checks.md).
Use the [source and transport balance](delivery.md) to investigate differences
in background loading, animal contributions and sediment delivery.
The default transport control retains unit delivery.

The modeled area covers 2,563 source parcels, or 38.03% of the domain,
plus illustrative animal sources. No matched external EPA PLET output
or observation series is included. For an external comparison, align the
processes and units described in the independent checks. For validation
against monitoring data, first reconcile source coverage, omitted loads,
outlet location, delivery, averaging period and the observations' spatial
and temporal support. These examples cannot establish full-watershed
predictive performance.
