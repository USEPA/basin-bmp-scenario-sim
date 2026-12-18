# Bundled model configuration, inputs and outputs

[Repository overview](../../readme.md) | [Formulations and equations](model_overview.md)

This reference describes the bundled annual evaluator's scientific inputs.
A physical strategy supplies placement, design and cost choices; the study
supplies execution, retention and analysis settings. Both annual formulations
use the same [study outputs](../study_execution.md).

## Configuration

The example uses placeholder paths. The [East Fork examples](../../examples/east_fork/readme.md)
provide complete configurations.

```yaml
domain: ../domain/domain.gpkg
parcels: ../parcels/parcels.gpkg
outlets: ../outlets/outlets.gpkg
huc_parameters: ../hucs/hucs.gpkg        # optional
pollutants: [TN, TP, TSS]
cps: [340, 329, 590, 412, 656]
bmp_efficiency: ../bmps/bmp_efficiency.csv
load_generation:
  mode: statistical                   # or plet_rusle
```

Relative paths resolve from the YAML file. GeoPackages may be renamed by
updating those paths, while internal table names remain schema names. Exact
duplicate YAML mapping keys are rejected, including duplicates introduced by
merge keys. Case-insensitive scientific fields also reject case-insensitive
collisions. Arbitrary generic parameter identifiers remain case-sensitive.

The optional `simulation.formulation` defaults to `statistical_annual_v1` or
`plet_rusle_annual_v1` according to load-generation mode. Explicit selections
must agree with that mode. `simulation.bmp_methods` can select the approved
`plet_pathway_efficiency` method for `wetland`, `grassed` and `infield` families.
Omit optional settings to use their defaults. When supplied, `simulation`,
`simulation.bmp_methods` and `load_generation` must be mappings. Empty mappings
are allowed. A supplied `simulation.formulation` must be a registered name.
Explicit nulls, blank names, lists and Boolean values fail these checks.
Unknown formulations or incompatible methods fail validation. New scientific
models use the [callable evaluator interface](../model_integration.md).

Physical eligibility, selection, designs, costs and inventory counts belong in
[strategy configuration](../standalone_generation.md#strategy-configuration).
Worker count, batching and retention belong in the study's `execution` block.
The annual formulation YAML accepts scientific settings only.

### Optional AFO inputs

```yaml
animal_operations: animal_operations.gpkg
manure_loading:
  method: mass_based
  runoff_adjusted_export: false
  # excretion_factors: ../afo/custom_excretion.csv
  # reference_runoff_mm: 100  # required positive value if adjustment is enabled
```

A custom excretion CSV replaces the bundled reference. It contains long-form
`species, parameter, value/mean/sd/...` rows for TN/TP production in kg per
1,000 kg live animal mass per day and `representative_mass_kg` per species.
Animal-row overrides take precedence. Export fractions belong in
`afo_manure_management`. [AFO loading and inputs](animal_feeding_operations.md)
covers species, required tables, source assumptions and the alternative
PLET concentration-increment method.

## Spatial and structural tables

### Parcel GeoPackage

The `parcels` polygon/multipolygon layer requires unique integer
`pid INTEGER PRIMARY KEY`, which is also its feature identifier. A separate
`fid` parcel identifier is invalid. Parcel area and perimeter come from
geometry clipped to the domain. All `pid` and `pid_down` references are integers.

Two relationship tables are required, including an empty `parcel_down` when
there are no selected connections.

| Table | Natural key | Required relationship |
|---|---|---|
| `parcel_down` | `pid` | One immediate `pid_down` recipient per source, with both PIDs present in `parcels` |
| `parcel_outlets` | `pid, oid` | One row per modeled outlet receiving the parcel's load |

Terminal parcels have no `parcel_down` row. Multiple sources can share a
recipient, but self-links and directed cycles are invalid. The graph is reversed
in memory for upstream wetland traversal. [Connectivity preparation](create_parcel_down.md) describes
representative whole-parcel routing and unresolved connections.

For each connection `p → q`, outlet memberships must satisfy
`outlets(q) ⊆ outlets(p)`. Include every modeled downstream monitoring outlet,
including nested gauges. The loader checks consistency after domain clipping
and reports offending PIDs/outlets. Terminals have no downstream membership
constraint. For a gauge between `p` and `q`, list the gauge for `p` and
omit it for `q`. This distinction prevents a wetland on `q` from changing
the load measured upstream. An outlet listed for the wetland host receives
the treated contribution. See [wetland delivery](bmp_simulation.md#bmp-removal-and-outlet-delivered-reductions)
for a numerical example.

Optional `model_input_schema(schema_version)` metadata identifies this layout
as version `3`. Unknown `input_*` tables fail validation. Structural tables
contain identity, geometry or relationships, with scientific variables in
separate attribute tables.

### Editing in QGIS

Schema-v3 non-spatial tables require a primary-key row identifier for editing,
usually technical `id INTEGER PRIMARY KEY`. The model ignores this technical
ID. For supported defaults, leave
`pid` NULL, never `*`. Delivery defaults require both `pid` and `oid` NULL.
Changing a parcel PID requires updating every relationship and input that
references that parcel.

### Domain and outlet GeoPackages

`domain:` provides one run-wide boundary, optionally multipart. Prefer the
spatial layer name `domain`. Its optional `input_*` tables omit a spatial key.
The outlet package requires a point layer `outlets` with unique `oid`.
Optional `outlet_stats` has natural key `oid, pollutant` and nonnegative
`target` and `mean` reference loads.

## HUC and domain parameter GeoPackages

Both load modes resolve each variable and natural key in this order.

```text
parcel-specific row > assigned-HUC row > domain row > NULL-pid parcel default
```

One optional package is selected by `huc_parameters`. Canonical HUC packages
have a `hucs` polygon layer with unique text `huc_id`, preserving leading
zeroes. Supported code lengths are 2, 4, 6, 8, 10, 12, 14 and 16 digits.
Optional `huc_level` must match that length. Each package must have one level,
valid non-overlapping polygons and a declared CRS. Twelve-digit HUCs use this
same `hucs`/`huc_id` schema. The directory is never scanned for additional levels.

Use the same `input_*` table names and distribution columns at every scope.

| Variable tables | Parcel keys | HUC keys | Domain keys |
|---|---|---|---|
| PLET/RUSLE scalar parameters | `pid` | `huc_id` | None |
| Statistical load rate | `pid, pollutant`, optional `pathway` | `huc_id, pollutant`, optional `pathway` | `pollutant`, optional `pathway` |
| Surface/subsurface concentrations | `pid, pollutant` | `huc_id, pollutant` | `pollutant` |
| Curve number/infiltration fraction | `land_cover, hsg`, optional `pid` | `huc_id, land_cover, hsg` | `land_cover, hsg` |
| Delivery ratios | `pid, oid` | `huc_id, oid` | `oid` |

HUC/domain RUSLE factors and concentrations may also use `land_cover` to select
the effective parcel class. HUC/domain delivery rows with NULL `oid` apply to
all connected outlets of inheriting parcels. Parcel lookup rows without `pid`
are defaults below HUC/domain rows, while exact PIDs supply local overrides.

The selected row supplies the entire fixed value or distribution. Missing
rows fall through, but malformed rows fail even when overridden. Required
coverage is checked after inheritance, so a required table can be absent from
the parcel package when other scopes cover it. Statistical aggregate and
pathway-specific rates cannot be mixed across scopes.

### Parcel-to-HUC assignment

Optional `parcel_huc(pid, huc_id, area_fraction)` assigns every modeled parcel
exactly once to a known HUC. Without it, the loader computes greatest-area
overlap using domain-clipped parcels, breaking ties by ascending HUC ID.
A parcel with no positive HUC overlap is an error. Values are never blended
across HUC boundaries. Stored `area_fraction` is optional, lies in [0, 1], and
can be inspected to identify weak spatial assignments. Regenerate
stored assignments after changing either geometry layer.

```sh
python utils/create_parcel_huc.py parcels.gpkg hucs.gpkg
```

This utility updates only the registered `parcel_huc` table and supports
`--huc-layer`, `--huc-field` and `--parcel-layer`. It uses source geometry,
whereas automatic model assignment uses clipped geometry. HUC12 download and
workbook utilities are described in [PLET input preparation](model_overview.md#preparing-plet-inputs).

## Numeric input distributions

Each numeric row contains its own fixed value or distribution statistics.
This convention covers scientific inputs, efficiencies, costs and AFO
parameters. Supported columns include `value, mean, sd, min, p05, p10, p25,
p50, p75, p90, p95, max`, with table-specific identifiers and metadata such as
`sample_group`, `units` and `notes`. Other `pXX` levels are supported. Aliases
include `average`/`avg` for `mean`, `std` for `sd`, `minimum`/`p0` for `min`
and `maximum`/`p100` for `max`. Only interior percentiles select the
piecewise sampler. For example, `p0, mean, sd, p100` defines the same
bounded normal as `min, mean, sd, max`.

| Numeric form | Required statistics | Sampling |
|---|---|---|
| Fixed | `value` | Supplied value |
| Normal | `mean, sd` | Normal, truncated to semantic/physical bounds where applicable |
| Bounded normal | `mean, sd, min, max` | Truncated within bounds |
| Bounded normal with inferred SD | `min, mean, max` | Uses `sd = (max - min) / 4` |
| Uniform | `min, max` | Uniform between endpoints |
| Percentile | `min`, one or more `pXX`, `max` | Piecewise-linear inverse CDF |

Every supplied `sd` (alias `std`) requires a `mean`, even when the spread is
zero or both endpoints are present. Leave the mean and spread empty for
uniform sampling between two endpoints.

Validation rejects a fixed `value` mixed with statistics, unpaired `min`/`max`,
percentiles combined with `mean`/`sd`, missing percentile endpoints, nonfinite
values, negative SD, unordered bounds and nonmonotonic percentiles. The same
rules apply to AFO wide-format parameters. For example, plain `count` cannot
coexist with populated `count_value` or other `count_*` statistics.

Without `sample_group`, a NULL-pid default is drawn independently for each
parcel. An inherited HUC/domain row automatically shares a draw among parcels
using that row, separately for each variable and natural key. Explicit
`sample_group` requests one shared value for the same variable. After
parcel overrides, all rows that use that draw must specify the same statistics
in compatible units. For example, 3 mg/L and 3000 µg/L agree. Different
TN rates for the same pathway and group raise an error identifying both
sources. Give different distributions separate groups. A shared label across
pollutants or pathways does not couple those variables. Groups are resampled
each scenario and grouping agrees between serial and parallel runs.
Classification and delivery-weight tables accept fixed values only.

`common.statistics_validation` validates distribution shape and
`config.input_distributions` applies parameter bounds during preparation.
Preparing scalar/statistics mappings for an evaluator does not freeze
stochastic values across realizations.

The supplied means, endpoints and percentile values must respect the variable's
physical domain. Standard deviation is validated as a nonnegative spread.
Normal sampling is truncated at the domain boundary instead of accepting
out-of-domain scientific inputs. A zero standard deviation gives the specified
mean when it lies within bounds. Narrow positive-width intervals with positive
spread are sampled from the bounded density. If the sampler cannot represent
the interval or obtain a draw, it raises an error without substituting the mean.

| Quantity | Physical domain |
|---|---|
| Load rates, concentrations, costs, rainfall, rain days and RUSLE factors | Nonnegative |
| Rainfall/runoff-day/infiltration fractions and delivery ratios | 0–1 |
| Curve number | Greater than 0 and at most 100 |
| Initial abstraction ratio | 0–0.20 |
| Sediment nutrient percentages | 0–100 |
| BMP efficiency | At most 1, with negative values permitted |

For example, these parcel rows define an event-rainfall distribution and a
complete override for parcel 127 in `input_avg_rain_in`.

```text
pid    mean    sd    min    max    units
NULL   0.7     0.05  0.5    0.9    in/event
127    0.8     0.04  0.6    1.0    in/event
```

If an assigned HUC also supplies this variable, its row replaces the NULL-pid
default for inheriting parcels, while parcel 127 retains its exact override.
All parcels inheriting that HUC row share its sampled precipitation within a
scenario. This dependence is part of the scientific specification, and differs
from independently sampling the same marginal distribution for every parcel.

## Scientific variable tables

Each variable occupies a dedicated `input_*` table. Parcel-side keys are listed
below, with the HUC/domain substitutions defined above. Supported parcel
defaults use SQL NULL for `pid` and exact integer PIDs override them.

| Tables | Parcel keys | Values and units |
|---|---|---|
| `input_pollutant_load_rate` | `pid, pollutant`, optional `pathway` | Statistical annual rates, kg/ha/year |
| `input_avg_rain_in` | `pid` | Direct PLET event rainfall, inches/event |
| `input_rain_days` | `pid` | Rain days/year |
| `input_runoff_day_fraction` | `pid` | Fraction of rain days used for runoff and annualized event forcing |
| `input_land_cover`, `input_hsg` | `pid` | Fixed PLET classifications |
| `input_ia_ratio` | `pid` | Initial abstraction ratio |
| `input_curve_number`, `input_infiltration_fraction` | `land_cover, hsg`, optional `pid` | Numeric lookup definitions for each used pair |
| `input_rusle_r`, `input_rusle_k`, `input_rusle_ls`, `input_rusle_c`, `input_rusle_p` | `pid` | Factors whose product is US tons/acre/year |
| `input_sediment_delivery_ratio`, `input_enrichment_ratio` | `pid` | Sediment delivery fraction and enrichment multiplier |
| `input_sediment_n_pct`, `input_sediment_p_pct` | `pid` | Nutrient mass percentages in sediment |
| `input_surface_concentration`, `input_subsurface_concentration` | `pid, pollutant` | mg/L, with pathway implied by table name |

Statistical mode requires effective load-rate coverage for all parcels and
pollutants. For PLET, every used land-cover/HSG pair needs both lookup variables
except that detailed urban parcels use category curve numbers.
`avg_rain_in` supplies event rainfall and `rain_days` supplies annual rain-day
frequency; `runoff_day_fraction` adjusts the effective number of days. [Formulation equations](model_overview.md#annual-equations-and-units)
define concentration requirements, fallback TSS behavior and optional defaults.

### Statistical background pathways

For aggregate `input_pollutant_load_rate` rows, supply one shared map of
pathway fractions or a separate map for each configured pollutant. For
example, the [East Fork statistical studies](../../examples/east_fork/statistical/pathways.md)
use the following splits.

```yaml
pollutant_load_rate_pathway_fractions:
  TN: {surface: 0.3, shallow subsurface: 0.4, deep subsurface: 0.3}
  TP: {surface: 0.3, shallow subsurface: 0.4, deep subsurface: 0.3}
  TSS: {surface: 1.0, shallow subsurface: 0.0, deep subsurface: 0.0}
```

Declare this option once, at the top level or inside `load_generation`.
Each map uses active BMP efficiency pathway names, with omitted pathways
receiving zero. Fractions must be finite, between zero and one and sum to
one for each pollutant. Shared and pollutant-specific entries cannot be
combined. A single aggregate draw is divided among pathways, preserving
its uncertainty and any sampling group. With explicit pathway load rows,
each pathway already has a rate and its own sampling identity. Omit the
aggregate fractions in that case. PLET/RUSLE derives pathways separately.

### Urban category inputs

For PLET/RUSLE the presence of the optional `plet_urban_categories` table in
the HUC GeoPackage selects category runoff for urban parcels. Older packages
without it use the aggregate method. To require the table and fail early
if it is missing, set the following in the formulation YAML.

```yaml
load_generation:
  mode: plet_rusle
  urban_method: categories
```

Use `urban_method: aggregate` to explicitly select single-curve runoff and
the conventional surface concentration and RUSLE rules. Supply appropriate
aggregate surface nutrients, hydrology and TSS or complete erosion inputs
when choosing this option.

| HUC table column | Required value |
|---|---|
| `huc_id`, `category` | One row per category in each HUC with modeled urban land |
| `area_fraction` | Share of urban area in [0, 1]. Include zero shares. The nine shares must sum to 1 within 1e-9 |
| `impervious_fraction` | Impervious share of this category in [0, 1] |
| `cn_a`, `cn_b`, `cn_c`, `cn_d` | Category curve number for each hydrologic soil group, greater than 0 and at most 100 |
| `tn_mg_l`, `tp_mg_l`, `tss_mg_l` | Finite, nonnegative event mean concentrations in mg/L |

The categories are `commercial`, `industrial`, `institutional`, `transportation`,
`multi_family`, `single_family`, `urban_cultivated`, `vacant_developed` and
`open_space`. The utility also preserves optional `bod_mg_l` values.
Category rows stay fixed during stochastic conversion. Each realization
uses the sampled parcel forcing and infiltration coefficient.

For detailed urban parcels the category curve numbers replace any aggregate
curve number, including parcel rows. Only an exact, non-NULL `pid` in
`input_surface_concentration` overrides a category concentration. It replaces
all categories for the specified pollutant on that parcel. Groundwater
uses the ordinary scope rules. See [urban runoff and loading](model_overview.md#urban-runoff-and-loading)
for equations and diagnostic fields.

### Delivery-ratio variables

`input_sdr_f_to_s`, `input_sdr_s_to_o`, `input_ndr_f_to_s` and
`input_ndr_s_to_o` are fixed fractions in [0, 1], keyed by `pid, oid`.
A missing or blank unit means fraction. A percentage in `unit` or `units`
is converted once before the range check. For 100 kg and a second coefficient
of 1, `value=0.5` with `units=%` delivers 0.5 kg. The same value with no
unit delivers 50 kg. Incompatible dimensions are rejected.
An exact row overrides a default with both keys NULL. A parcel-scope row with
only one NULL key is invalid. An absent table uses neutral value 1.0.
TSS uses the product of the two SDR coefficients and other pollutants use
both NDR coefficients.

## BMP efficiency and cost CSVs

`bmp_efficiency` defines response values/distributions by `cps`, `pollutant`
and, when applicable, `pathway`. Every statistical pathway needs coverage for
every configured CPS/pollutant combination. PLET requires surface coverage
and fills a missing or blank subsurface specification with a fixed zero,
independent of the surface distribution. Supplied subsurface statistics
use the same aliases and validation rules as surface statistics.

Physical cost inputs use the same distribution notation but belong to the
strategy's `cost_table`, not the scientific formulation. A CPS may have several
additive components in `USD/ha`, `USD/m` or `USD/project`; generation samples
and scales them using the realized design, then saves `cost_usd` in the physical
inventory. Scientific evaluation preserves that known or unknown cost. See
[costs and physical configuration](../standalone_generation.md#strategy-configuration).

## Retained scientific outputs

All scientific results use the shared study database and its configured
retention policy. Scalar records contain declared outlet metrics with paired
baseline, scenario and signed `change = scenario - baseline` values. Detailed
records also retain inventories and requested BMP impacts and diagnostics.

Set `diagnostics: true` in the evaluation YAML to expose parcel/BMP tables,
PLET parameters, AFO accounting and actual original-order outlet states. Keep
these with `execution.retention: detailed` or selected `detail_ids`. The
[annual diagnostics guide](annual_execution.md#scientific-diagnostics) lists
the tables and explains CSV export through the common analyzer.

`removed_mass_{pollutant}_kg` is signed pre-delivery removal summed across all
treated parcels for one annual timestep. Outlet changes account for each
parcel's delivery factors and outlet relationships. Positive removal and
negative outlet change both denote a reduction. A positive supplied outlet
mean can normalize the delivered reduction; it remains separate from the
modeled paired baseline and a chosen reduction target. See
[BMP accounting](bmp_simulation.md#bmp-removal-and-outlet-delivered-reductions)
and [ensemble curves](../ensemble_analysis.md#attributed-trajectories-and-budget-curves).
