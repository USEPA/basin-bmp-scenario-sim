# Generate BMP inventories

[README](../readme.md) · [Study execution](study_execution.md) · [Model integration](model_integration.md)

The standalone generator samples **physical BMP inventories** from an **implementation strategy**: the rules specifying eligible practices and sites, relative selection weights, designs, costs and when to stop adding BMPs. Each inventory records one resulting collection of BMPs. A scientific **evaluator** subsequently runs a selected model on that inventory to calculate environmental responses, including any modeled stochastic performance; see [model integration](model_integration.md). See [uncertainty analysis](uncertainty_analysis.md) for the interpretation of inventory ensembles and response replicates.

Parcels are identifier-addressable modeled spatial units and need not be legal cadastral parcels. A feature identifies an implementation site within a host parcel without creating another hydrologic parcel. Treatment may affect parcels beyond the host.

## Strategy configuration

This illustrative strategy generates 100 inventories. Its costs and weights are example assumptions.

```yaml
schema_version: 1
base_seed: 42
n_realizations: 100
max_placements: 2
budget_usd: 5000
buffer_depth_ft: 35
deterministic_design: false
practices:
  - cps: 340
    weight: 2
    cost_components:
      - unit: usd/ha
        statistics: {min: 50, max: 100}
  - cps: 412
    weight: 1
    cost_components:
      - unit: usd/m
        statistics: {value: 12}
      - unit: usd/project
        statistics: {value: 100}
parcels:
  - {pid: field-A, area_ha: 8.2, perim_m: 1200, weight: 1, eligible_cps: [340, 412]}
  - {pid: field-B, area_ha: 4.1, perim_m: 800, weight: 2, eligible_cps: [340]}
```

Run `basin-bmp-generate strategy.yaml outputs/inventories` in a new or empty output directory. Add `--gis-tables` for placement and treatment CSVs, or use a [study](study_execution.md) to combine generation and evaluation.

Reuse that completed directory with `basin-bmp-stream outputs/inventories evaluation.yaml outputs/evaluation --source-kind inventory`, or a study entry containing `inventory_source: outputs/inventories`. Saved inventories receive the same parallel execution, checkpointing and retention choices as generated ones. Placements, designs, costs, seeds and IDs remain unchanged. See the [reuse examples](study_execution.md#reuse-identical-inventories).

Required keys are `schema_version: 1`, `base_seed` (integer 0 through 2^64−1), positive integer `n_realizations`, nonnegative integer `max_placements`, `practices`, and exactly one of `parcels` or `parcel_source`. Optional keys are `cost_table`, nonnegative `budget_usd`, positive `buffer_depth_ft` (default 35), boolean `deterministic_design` and `complete_landscape` (both default false), and `features`. Unknown keys, duplicate YAML keys and nonfinite quantities are rejected. Areas use hectares, lengths metres and costs USD.

Practices require a unique positive integer `cps` and nonnegative relative `weight`, with optional `cost_components` and `design_family`. Parcels require unique string or integer `pid`, positive `area_ha` and `perim_m`, nonnegative `weight`, and distinct configured `eligible_cps`. IDs normalize to strings while preserving leading zeros. Empty eligibility is allowed. Zero-weight sites and practices are never selected.

### Selection, designs and stopping

Each step draws an active site, then one of its remaining eligible practices, renormalizing relative weights at both stages. Weights describe this conditional sampling procedure, not independent adoption probabilities. Each accepted site/practice pair is consumed once. Different practices may share a parcel. Inline parcel, practice and feature ordering affects seeded results.

Known practice codes select built-in physical design families. Other codes default to a full-host design. Set `design_family: infield`, `grassed` or `wetland` to use a specific design algorithm with another code, such as custom code `8001` with length-based grassed costing. Designs describe simplified treatment geometry. The scientific evaluator selects the response method. `deterministic_design: true` fixes built-in design assumptions while placement remains stochastic.

CPS 412 (grassed waterway) and CPS 393 (filter strip) have distinct identities and share a simplified `grassed` design. Supply costs, efficiencies and eligibility for the specific practice. See [practice assumptions and sources](bundled_models/bmp_simulation.md#grassed-waterways-and-filter-strips).

* `linear_length_m` is a fraction of the perimeter. `width_m` is the strategy's `buffer_depth_ft` multiplied by 0.3048. The installed footprint in hectares is length × width / 10,000. Both `buffer_area_ha` and `cost_quantity_ha` store that area. A per-metre rate uses length only.
* `contributing_area_ha` is host area times the treated fraction. The annual models apply the efficiency to this share of the host's load. The contributing area can differ from the installation area. Deterministic designs use 25% of the perimeter and 25% of the host area. Stochastic designs draw the two fractions separately.
* The installation and cost area must fit within the host area, length must fit within the perimeter and straight width cannot exceed half the perimeter. These are necessary checks. Parcel shape, local hydraulic capacity and location still require separate evaluation. Infeasible designs raise an error before pricing. Revise eligibility or dimensions explicitly and rerun. For example, a 5 m length and a 35 ft width require 53.34 m², which exceeds a 25 m² parcel.

Earlier version 1 grassed records can omit width and contributing area. The annual models recover them from the saved footprint, length, treated fraction and host area. Check any older custom use of code 393 as a generic full-field practice before reevaluation. That code now defaults to a filter strip. Existing inventories retain their recorded codes and designs.

Wetland designs, including default CPS 656/657, require `downstream_pid` on every parcel. A target must be another listed parcel or `null` for a terminal, and the graph must be acyclic. Include ineligible upstream parcels so that wetland treatment represents their contributing area. Other designs may omit drainage unless `complete_landscape: true` is declared, which also requires explicit downstream relationships. Eligibility and detailed siting constraints remain user-defined.

A realization stops at `max_placements`, exhaustion of eligible pairs, or the first candidate that would exceed `budget_usd`. The over-budget placement is rejected and the realization ends without searching for a cheaper substitute. Zero-placement inventories are valid.

### Costs

Components are additive. Canonical units are `usd/ha`, `usd/project`, and `usd/m` for grassed or feature designs. Each component uses `statistics` with fixed `value`, `mean` and `sd` (optionally `min` and `max`), or `min` and `max` (optionally percentile keys `p1` through `p99`). Distributions are validated before generation, with normal draws truncated to nonnegative values. Rates are independently sampled per placement and component, then multiplied by realized cost area, buffer/feature length, or one project.

Extend each rate by the realized quantity using its decimal representation. Sum all components for a placement and round once to the nearest US cent, with half cents rounded up. A pair of $0.004 components costs $0.01 together. Normalize the budget using the same rule. Accumulate and compare whole cents, allowing equality. Three $100.01 projects fit $300.03, while $300.02 admits two.

Omitted `cost_components` means unknown cost, exported as `null`. An explicitly empty list means zero cost. Any unknown placement cost makes the inventory total unknown. A generation budget requires defined costs for every selectable practice.

For file-backed inputs, `cost_table: bmp_cost.csv` replaces inline components. The CSV contains `cps`, `cost_component`, `unit`, and fixed `value` or distribution columns such as `min,p05,p50,p95,max`. Every component needs a nonblank name, including a practice with only one component. Supported units convert to canonical USD/ha, USD/m or USD/project. Components are sampled in table row order. Optional metadata columns can record sources. A missing practice row means unknown cost. Mixing `cost_table` with inline components is rejected. Paths resolve relative to the strategy YAML, or the study for inline strategies. The resolved strategy records normalized costs, and source-change checks cover the CSV.

## Sub-parcel implementation features

A practice with `design_family: feature` targets explicitly enumerated sites within a host parcel. For example, add the following to a strategy whose practices include CPS 313 with `design_family: feature` and whose parcels include `field-A`.

```yaml
features:
  - feature_id: facility-A
    pid: field-A
    area_ha: 0.5
    length_m: 100
    weight: 1
    eligible_cps: [313]
  - feature_id: facility-B
    pid: field-A
    area_ha: 0.25
    length_m: 60
    weight: 1
    eligible_cps: [313]
```

Each feature needs a unique integer/string `feature_id`, host `pid`, nonnegative `weight`, distinct `eligible_cps`, and at least one positive dimension (`area_ha` or `length_m`). Area cannot exceed host area. Area/length costing requires the corresponding dimension on every eligible feature. Dimensions, overlap and eligibility are supplied explicitly. The feature list works with inline parcels or a GeoPackage parcel source.

Feature practices are eligible only on features, and ordinary practices only on parcels. Selection includes all active parcel and feature sites. Different features on one host can receive the same practice. Adding features changes the sampling universe.

Feature placements retain `feature_id`, host `pid`, supplied dimensions in `design.metadata`, and `design.family: feature`. Their `cost_quantity_ha` is the feature area, or zero if unspecified, and `treated` is empty. Costs use feature dimensions. Evaluators interpret the feature identity and its environmental effect. Read the [bundled AFO restrictions](bundled_models/animal_feeding_operations.md) before targeting feedlots or other facilities.

## GeoPackage sources

Replace the inline parcel list with a read-only source. Table names are configurable and column names are exact.

```yaml
parcel_source:
  path: landscape.gpkg
  parcel_table: parcels
  eligibility_table: bmp_eligibility
  weight_table: input_selection_weight
  downstream_table: parcel_down
```

| Table | Required columns | Rules |
|---|---|---|
| `parcels` (default) | `pid`, `area_ha`, `perim_m` | Unique IDs and positive finite dimensions. |
| `eligibility_table` | `pid`, `cps` | One row per eligible pair. Unlisted pairs are ineligible. |
| Optional `weight_table` | `pid`, `value` | Exactly one nonnegative finite weight per parcel. Omission gives uniform weight 1. |
| Optional `downstream_table` | `pid`, `pid_down` | Immediate downstream links, at most one per source. Missing rows or null targets denote terminals. |

All tables reside in the same GeoPackage, resolved relative to the strategy. Exactly one of `eligibility_table` or `default_eligible_cps: [340, 412]` is required. The latter asserts uniform eligibility and may be empty. Duplicate pairs, missing weights, unknown practice codes, unresolved IDs and cyclic drainage are rejected. Wetland designs require an explicit downstream table. Ineligible and zero-weight parcels remain in the domain. Prepare terminal links explicitly wherever the network leaves an unclipped study domain.

Attribute ingestion uses standard-library SQLite, including for spatial layers with precomputed dimensions. It does not infer eligibility or drainage. GeoPackage parcels sort by numeric-like PID, otherwise lexically, making seeded generation independent of database row order. Match this order and normalized dimensions when comparing against inline strategies.

### Polygon measurements and complete landscapes

To derive dimensions from valid polygons/multipolygons, add `geometry_crs: 'EPSG:26916'` using a projected CRS appropriate to the region with metre units. Existing dimension columns are then ignored. Install Fiona, `shapely>=2.1` and pyproj, or `.[annual]`. The loader projects from the declared source CRS and measures planar hectares and metres. It rejects geographic/non-metre targets and invalid geometry rather than repairing them.

For clipping and alignment with a bundled scientific domain, use the shared preparation path.

```yaml
parcel_source:
  path: parcels.gpkg
  domain_path: domain.gpkg
  downstream_table: parcel_down
  default_eligible_cps: [340]
```

This mode requires `.[annual]`, including GeoPandas. The boundary uses its `domain` layer when present, otherwise the default spatial layer. Preparation uses the domain's metric analysis CRS, clips parcels, measures the resulting polygons and drops edges leaving the clipped domain. Source IDs and references are checked before clipping. An explicit downstream table is required even if empty. Omit `geometry_crs` when using `domain_path`. Eligibility and weights still come from the parcel source.

The resolved strategy declares `complete_landscape: true`. Inventories receive an order-independent `landscape_sha256` covering normalized IDs, exact numeric areas/perimeters and immediate drainage links. The bundled evaluator checks it before preparing response state. It fingerprints prepared attributes/connectivity, so projection or GIS-library changes affecting dimensions may require regeneration. Inventories without it receive placement-level checks but make no complete-domain assertion. Preserve source GIS for map joins and model inputs.

### GIS exports

Standalone generation with `--gis-tables` writes normalized UTF-8 CSVs alongside the authoritative inventory JSON. Studies use `execution.retention: detailed` to retain full inventories in SQLite; `--gis-tables` belongs to the standalone generator.

| File | Row and columns |
|---|---|
| `placements.csv` | One accepted BMP per realization. `realization_id`, `placement_id`, `pid`, `cps`, `design_family`, `cost_quantity_ha`, `cost_usd`, `feature_id`. |
| `treatments.csv` | One treated parcel per placement. `realization_id`, `placement_id`, `host_pid`, `cps`, `pid`, `fraction`. |

The realization/placement pair identifies a BMP. Blank cost means unknown. Zero-placement inventories have no CSV rows. Join `pid` as text to source geometry and use one-to-many joins or aggregate repeated parcels first. Treatment parcels may differ from the host. Fractions belong to individual placements, so overlapping fractions cannot be summed as unique treated area. Feature installations have no treatment rows and join separately to user-supplied feature geometry. There is no separate GeoPackage feature-layer importer. Detailed design metadata stays in JSON. Preserve identifiers as text when using GIS or spreadsheets.

## Inventory format and provenance

An inventory has `kind: bmp_inventory`, `schema_version: 1`, `realization_id`, `seed`, `stop_reason` (`placement_limit`, `eligibility_exhausted`, `budget_limit`), `bmp_count`, `total_cost_usd`, and ordered `placements`. Placements contain realization-local `placement_id`, host `pid`, `cps`, `cost_usd`, `design`, and optional `feature_id`. Designs contain `family`, `metadata`, `cost_quantity_ha`, and `treated` parcel IDs/fractions. The treatment list is authoritative. Built-in dimensions, metadata and fractions must agree, including positive grassed length/area for positive treatment and consistent wetland catchment/upstream treatment. Custom evaluator-defined families may impose additional constraints.

The CLI writes exact `strategy.yaml`, `inventory_<id>.json`, and `run_manifest.json`. File-backed sources also produce self-contained `resolved_strategy.yaml`. Manifests record requested/completed counts, configuration and source hashes, optional prepared-landscape fingerprint, inventory/CSV hashes, seeds, RNG policies and software identity. Failure leaves the run incomplete. Generation is serial, one inventory at a time, without overwrite or resume.

Each realization receives a uint64 seed from NumPy SeedSequence, with separate physical selection/design and cost streams. Changing costs preserves physical draws when no budget applies. A budget can change accepted placements.

Source databases are checked before/after preparation and before completion. Active WAL/rollback journals are rejected. Domain sources and SQLite companion paths are protected from output collisions. Resolved strategies reproduce inventories with the same environment and seeds without the original GIS database, although evaluation may need GIS as a separately declared scientific asset. Keep sources/software immutable. Hash checks cannot detect a change made and reversed between checks. See [run integrity](study_execution.md#run-integrity-and-provenance).

Saved-source evaluation reads the recorded inventories directly, using their verified manifest and resolved physical snapshot; it does not regenerate inventories from their seeds. Original generation GIS and cost tables need not remain accessible unless the evaluator declares them as scientific assets. A completed streaming directory is also reusable when it retained full inventories, either through detailed retention or selected `detail_ids`. Only those retained IDs are available, including gaps, and requested missing IDs are rejected.

## Python API

```python
from pathlib import Path
from basin_bmp_sim.common.io import read_config
from basin_bmp_sim.config.strategy import resolve_strategy
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.domain.inventory import validate_inventory

path = Path("strategy.yaml").resolve()
strategy = BMPStrategy(resolve_strategy(read_config(path), path.parent))
for realization_id, seed in enumerate(strategy.worker_seeds(), 1):
    inventory = strategy.generate(realization_id, seed)
    validate_inventory(inventory)
```

The API validates strategy inputs once and creates fresh state per realization. Direct callers own file immutability and provenance. Use the CLI for its source-change checks. The core installation supports generation, attribute-only GeoPackage ingestion and independent evaluation. Scientific integrations may require their own dependencies. See [model integration](model_integration.md), [bundled model overview](bundled_models/model_overview.md), and the [independent tutorial](../examples/independent/readme.md).
