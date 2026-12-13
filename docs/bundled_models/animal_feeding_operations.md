# Animal feeding operations

The optional AFO module adds direct feedlot runoff and manure-associated field
loads to the bundled annual formulations. It supports explicit or sampled
receiving fields, uncertain animal and management inputs, source-specific BMP
response, and annual nutrient accounting.

| Manure method | Formulations | Field-load calculation |
|---|---|---|
| `concentration_increment` | PLET/RUSLE | Additional surface concentration over manure-exposed agricultural area |
| `mass_based` | PLET/RUSLE and statistical | Annual allocated nutrient mass multiplied by a surface export fraction |

Configure the module in the formulation YAML. Paths resolve relative to that
file, and omitting `animal_operations` disables AFO calculations.

```yaml
animal_operations: animal_operations.gpkg
manure_loading:
  method: mass_based
  surface_pathway: surface
  runoff_adjusted_export: false
  excretion_factors: excretion_factors.csv  # optional replacement reference
feedlot_bmp_cps: [313]
```

Without `manure_loading`, the default is `concentration_increment`, which
requires `load_generation.mode: plet_rusle`. Mass-based loading requires both
TN and TP. Its `surface_pathway` must name an active statistical pathway.
The background load inputs must exclude the manure and direct feedlot sources
added here. A statistical background estimated from manured fields is not
automatically adjusted to remove those sources.

## Input tables

Put the following tables in the configured AFO GeoPackage. Parcel IDs must
be integers in the modeled parcel universe. AFO IDs are unique nonblank text.
The model associates operations with parcels through `pid`. Optional geometry
and `notes` columns support inspection and are not used in load calculations.

### Shared tables

| Table | Fields and constraints |
|---|---|
| `afo_operations` | One row per `afo_id`, with host `pid`, positive fixed `feedlot_area_ha`, fixed `paved_pct` in 0–100, and `allocation` set to `explicit` or `sampled` |
| `afo_operations`, sampled allocation | Required `n_fields` value or distribution. Optional `selection` is `nearest` or `random`, with `nearest` used when omitted or SQL NULL |
| `afo_operations`, concentration increment | Required fixed `manure_months` in 0–12. This field is unused in mass-based mode |
| `afo_animals` | At least one row per AFO, with `afo_id`, `species`, nonnegative `count` value or distribution, and fixed nonnegative `factor_tn`/`factor_tp` for active feedlot pollutants. `factor_bod` applies when BOD is enabled |
| `afo_manure_fields` | Required for explicit allocation, with `afo_id` and receiving `pid`. Duplicate pairs and rows for sampled operations are rejected |

Combined feedlot footprints on a host must not exceed its area. The
`factor_*` fields are PLET pollutant-specific equivalent-animal factors.
They serve a different calculation from animal mass and nutrient excretion
rates. TSS requires no equivalent-animal factor.

### Method-specific tables

| Table | Fields and constraints |
|---|---|
| `afo_manure_concentration_increments` | Concentration-increment mode requires `land_cover`, `pollutant`, and a nonnegative fixed value or distribution in mg/L. Supply both `cropland` and `pastureland` for every active TN/TP/BOD pollutant |
| `afo_manure_management` | Mass-based mode requires exactly one row per AFO with `tn_surface_export_fraction` and `tp_surface_export_fraction`, each in [0, 1] |
| `afo_manure_management`, handling | Optional `collection_fraction`, `export_fraction`, `n_retention_fraction`, `p_retention_fraction`, all in [0, 1], default to 1, 0, 1, 1 |
| `afo_animals`, mass-based inputs | Optional `animal_days` defaults to 365 and is bounded to 0–366. Optional `representative_mass_kg`, `tn_kg_1000kg_day` and `tp_kg_1000kg_day` override the excretion reference |
| `afo_manure_fields.weight` | Optional positive fixed allocation weight in mass-based mode. Supply it for every explicit receiver of an operation or for none |
| `afo_field_eligibility` | Statistical mass-based mode requires `pid` and `eligible` (0/1). Parcels absent from the table are ineligible |
| `afo_hydrology` | Statistical mass-based mode requires host precipitation. Receiving-field runoff is additionally required for runoff-adjusted export, as described below |

The old `afo_manured_concentrations` table is no longer read. Replace its
absolute concentrations with additional concentrations in
`afo_manure_concentration_increments`. Mass-based mode ignores that increment
table. Obsolete APLE-style fields such as `f_n`, `alpha_n`, `wep_fraction`,
`solids_pct`, `season` and `incorporated_fraction` are rejected when populated
in `afo_manure_management`. They cannot be mechanically converted into annual
export fractions.

### Receiving-field assignment

PLET eligibility follows the realized cropland/pastureland class. Statistical
eligibility follows `afo_field_eligibility`. In either formulation, available
area is parcel area minus all feedlot footprints on that parcel and must be
positive. Mixed land covers within a polygon are not separately allocated.

Explicit allocation uses every listed relation and does not require the host
to receive manure. Sampled allocation includes the host first when eligible.
It then selects the remaining fields by boundary-to-boundary distance in the
model's projected CRS, with numeric PID breaking ties, or uniformly without
replacement when `selection: random`. Selection spans the eligible domain
without a HUC12 restriction.

The sampled field count includes an eligible host and is rounded using
`floor(x + 0.5)`. Statistical eligibility is fixed, so counts and supplied
bounds are checked against capacity before execution and unbounded
distributions are truncated to that capacity. PLET eligibility can vary
between realizations, so an excessive realized count raises a runtime error.
Receiver IDs are selected once per scientific realization and remain fixed
through its BMP sequence. Feedlot manure recovery can change the allocated
mass while retaining those IDs and weights.

### Statistical hydrology

`afo_hydrology` provides nonnegative `annual_precip_mm` for every feedlot host.
It may also provide `rain_days` in 1–366, with 120 used when absent. Both
accept fixed values or distributions. `annual_runoff_mm` is a separate
receiving-field input, required only for mass-based runoff adjustment.
Default constant-export runs need no receiving-field hydrology.

Rows can identify an exact integer `pid`, a `huc_id` with NULL `pid`, or a
domain default with both identifiers NULL. Resolution uses the whole row at
the most specific available level, in parcel, HUC, domain order. HUC
membership comes from `parcels.gpkg/parcel_huc` when present. A row cannot
specify both identifiers. Parcels inheriting the same row share its realized
hydrology, and multiple operations reuse each field's draw.

The loader rejects `feedlot_runoff_mm` and its distribution columns even
when NULL. Feedlot runoff is derived internally from host precipitation,
while `annual_runoff_mm` controls field export only.

### Input preparation and sampling

Wide input tables accept either a scalar such as `count` or its inline
statistics such as `count_value`, `count_mean`, `count_sd`, bounds and
percentiles. Supplying both is invalid. The same rule applies to field
counts, animal days, excretion overrides, management fractions, recovery and
hydrology. See the [input reference](input_output_reference.md) for the common
distribution schema and unit rules.

Loading validates inputs and creates canonical sampling records once.
Preparation does not freeze sampled quantities. Each realization draws from
those records using scientific random streams, while runtime checks enforce
realized physical bounds and receiving capacity. Animal counts are drawn
once and reused for both direct feedlot density and nutrient production.
Export fractions are drawn once per operation and shared across its receivers.
The following sections identify other shared draws. Separate variables are
independent unless the documented grouping mechanism shares them.

## Concentration-increment loading

For eligible agricultural area, the annual surface concentration is

```text
C_effective = C_background + (manure_months / 12) * delta_C_manure
C_parcel = C_background + (manure_months / 12) * delta_C_manure
                         * eligible_area_ha / parcel_area_ha
```

Both concentrations and `delta_C_manure` use mg/L. Unlabeled increments
are in mg/L. Compatible units such as µg/L are converted to mg/L. Mass per
area per year (kg/ha/yr) is invalid here. The nonnegative increment
is sampled independently of background concentration and shared by receivers
with the same land-cover/pollutant combination within a realization. Zero is
valid. The annual exposure factor assumes that a proportional share of
runoff occurs under manure-influenced conditions. It does not simulate storm
or application dates.

The model applies the increment through PLET surface runoff and the parcel's
pollutant load multiplier. Existing subsurface concentrations receive no
manure addition. If several operations use the same field, the largest
`manure_months` is applied once. Increasing receiving acreage can therefore
increase total manure-associated load. This method represents application
extent without conserving a fixed nutrient quantity across fields. It does
not simulate tonnage, fertilizer displacement, decomposition or
application-rate response.

## Mass-based nutrient loading

For an operation containing animal classes `s`, annual nutrient production
and availability are

```text
excreted_N_kg = sum(count_s * animal_days_s * representative_mass_kg_s / 1000
                   * tn_kg_1000kg_day_s)
excreted_P_kg = sum(count_s * animal_days_s * representative_mass_kg_s / 1000
                   * tp_kg_1000kg_day_s)
field_N_kg = excreted_N_kg * collection_fraction * (1 - export_fraction)
                         * n_retention_fraction
field_P_kg = excreted_P_kg * collection_fraction * (1 - export_fraction)
                         * p_retention_fraction
```

`export_fraction` removes collected manure from the modeled receiving-field
system. Nutrient masses are distributed in proportion to eligible hectares,
or normalized explicit weights when supplied. Allocation conserves available
N and P across receivers. Contributions from multiple operations add on
overlapping fields.

### Annual operation balance

Collection is a fraction of the current year's production, before direct
runoff. Account for TN and TP separately in kg/yr at the operation. Each
baseline and placement state describes the same modeled year.

```text
collected = produced * collection_fraction
offsite = collected * export_fraction
handling_loss = (collected - offsite) * (1 - retention_fraction)
applied = sum(application to each receiving parcel)
uncollected = produced * (1 - collection_fraction)
direct_before_treatment = min(direct_demand, uncollected)
direct_runoff = min(uncollected, direct_before_treatment * remaining_fraction)
direct_treated = max(0, direct_before_treatment - direct_runoff)
uncollected_residual = uncollected - max(direct_before_treatment, direct_runoff)
unexplained = produced - (offsite + handling_loss + applied + direct_runoff
                           + direct_treated + uncollected_residual)
```

Collected and available manure are intermediate transfers. Surface export
from receiving fields is part of the application and is counted only once.
The residual uncollected mass has no further modeled fate. It does not
become a source for the next inventory or year. Treatment retains a separate
mass at the operation. A negative efficiency can mobilize some residual
mass up to the uncollected supply. Subsequent practices act on that
constrained loss.

For example, production of 100 kg with 80% collection leaves 20 kg for
direct runoff. An empirical demand of 35 kg is limited to 20 kg. Recovering
half the remainder raises collection to 90 kg. A 50% runoff treatment then
leaves 5 kg of direct loss and 5 kg of treated mass. Any field export
resulting from the extra 10 kg collected depends on off-site transfers,
handling and receiving-field conditions.

With the default collection fraction of 1, manure-derived direct TN and TP
are zero. Specify the fraction actually collected before runoff for the
modeled operation. No legacy or external nutrient pool is assumed. A
frequent limit warrants checking animal counts, exposure, management,
feedlot area and the empirical runoff estimates. A closed budget alone
cannot validate the inputs. Wet manure, solids, crop demand, fertilizer
substitution and manure-driven groundwater loading remain outside the
calculation.

### Excretion reference and overrides

The bundled [excretion CSV](../../src/basin_bmp_sim/data/afo/manure_excretion_reference.csv)
contains one row per species and parameter. Every included species requires
`representative_mass_kg`, `tn_kg_1000kg_day` and `tp_kg_1000kg_day` rows.

```csv
species,parameter,value,mean,sd,units
Beef,representative_mass_kg,360,,,kg
Beef,tn_kg_1000kg_day,,0.34,0.073,kg/1000kg/day
Beef,tp_kg_1000kg_day,,0.092,0.027,kg/1000kg/day
```

Rates are nonnegative kg nutrient per 1,000 kg live animal mass per day.
The reference also accepts `g/1000kg/day`. Representative mass must be
positive and accepts `kg`, `g` or `lb`. Omitted units mean canonical units,
and conversions apply to every supplied statistic. `source` is provenance
metadata. A custom `manure_loading.excretion_factors` CSV replaces the
entire bundled reference and is loaded when each evaluator is prepared. The
prepared tables are reused across that evaluator's calls. Invalid or missing
files fail validation. This CSV is unused in concentration mode.

The default means and standard deviations retain the reference values in
[ASAE D384.1 FEB03, Table 1](../../src/basin_bmp_sim/data/afo/ASAE_D384.1.pdf),
pages 683–684. The model treats fresh-manure TKN as TN, with ammonia already
included, and uses elemental P without a P2O5 conversion. These are
as-excreted nutrient rates, before storage losses. Urine and feces are
combined. Default representative masses from the table footnote are

| Species | kg per animal | Species | kg per animal |
|---|---:|---|---:|
| Dairy | 640 | Beef | 360 |
| Veal | 91 | Swine | 61 |
| Sheep | 27 | Goat | 64 |
| Horse | 450 | Layer | 1.8 |
| Broiler | 0.9 | Turkey | 6.8 |
| Duck | 1.4 | | |

Names are case-insensitive. Accepted aliases include
`beef_steer`/`beef_finishing`, `dairy_cow`/`dairy_lactating`,
`swine_grow_finish`, `poultry_broiler` and `sheep_feeder`. Other species
names fail validation. The categories are broad reference classes rather
than production-stage estimates.

Default N and P rates use independent normal draws truncated at zero.
The source SD describes variability and is not divided by the square root
of animal count. Truncation can shift realized moments. Mass is fixed by
default but may also have a distribution. One mass draw scales both N and P,
introducing shared variation in nutrient totals when mass is uncertain.

Reference draws are shared within an operation/species combination during a
realization and independent across combinations. A reference `sample_group`
can share the same parameter draw across grouped rows or operations.
Active reference rows sharing that draw must have identical statistics
after unit conversion. Different species masses in one group cause an
input error. Reference parameters replaced by cohort overrides do not
participate in that check.
Complete animal-row values or distributions override individual reference
parameters without merging statistics and are drawn separately per animal
row. Each operation's nutrient totals are computed once, then allocated.
Use fixed `value` rows or `sd=0` for deterministic rates. The supported inputs
are animal mass and the two per-animal nutrient rates. Wet-manure and per-head
excretion-rate fields are rejected.

### Field export and optional runoff adjustment

Default **Option A** calculates annual surface export from allocated mass
`M` and the operation's export fraction `f` independently for TN and TP.

```text
surface_export_kg = allocated_nutrient_kg * surface_export_fraction
```

The fractions represent same-year manure-attributable surface export,
including total surface P. They require documented parameter choices.
They do not encode separate dissolved P, APLE availability, season or
incorporation equations. Because this empirical option is independent of
runoff, it can give positive export at zero field runoff.

**Option B** enables a runoff-dependent approximation.

```yaml
manure_loading:
  method: mass_based
  runoff_adjusted_export: true
  reference_runoff_mm: 200.0  # illustrative, supply a justified reference
```

```text
effective_fraction = min(1, surface_export_fraction * runoff_mm / reference_runoff_mm)
surface_export_kg = allocated_nutrient_kg * effective_fraction
```

Here `f` is the export fraction at the reference annual runoff. The reference
must be positive, and supplying it while adjustment is disabled is an error.
PLET supplies modeled field runoff. Statistical runs require
`afo_hydrology.annual_runoff_mm` for eligible receivers. Zero runoff gives
zero export, and the cap limits export to applied mass. This option is
unavailable for concentration-increment loading.

Both options divide exported mass by total parcel hectares to obtain the
added kg/ha/year surface rate. Neither adds a subsurface manure load. A
signed field response may increase export. If the export from one operation
on a field would exceed its application there, the model raises an error.

On mass-based PLET receivers, `load_parameters` keeps the sampled
background in `sampled_concentration_{tn,tp}_mg_l`. The initial and final
`concentration_{tn,tp}_mg_l` values are runoff equivalents for the field
contribution normalized over the whole parcel. Each combines two terms.

- The sampled surface background concentration times its pollutant load
  multiplier, the fraction of the parcel outside the feedlot footprint
  and the fraction remaining after field treatment.
- The matching manure export rate summed over operations, converted to
  mg/L as `100 * rate_kg_ha_yr / annual_runoff_mm`. Field treatment is
  already included in this rate. The table also reports the separate
  `manure_concentration_{tn,tp}_mg_l` and `manure_{tn,tp}_load_rate_kg_ha_yr`
  with `initial_` and `final_` prefixes.

These equivalents exclude direct feedlot runoff, sediment-associated
background nutrients and groundwater. At zero runoff the equivalent
concentrations are null. Option A still reports the annual manure mass
and rate. Other parcels and concentration-increment runs retain their
input concentration convention.

## Direct feedlot runoff

Both methods replace background surface and subsurface loads over the
feedlot footprint and add PLET direct-feedlot surface loads. Paved shares
0–<25, 25–<50, 50–<75 and 75–100% select CN values 91, 92, 93 and 94.
For each pollutant, PLET equivalent-animal units determine manure-pack
concentration and annual mass.

```text
equivalent_units = sum(exposed_count * factor_pollutant)
manure_pack_fraction = min(equivalent_units / feedlot_area_acres, 100) / 100
concentration_mg_L = manure_pack_fraction * maximum_concentration_mg_L
direct_demand_kg_yr = annual_runoff_in * 254000 * feedlot_area_ha * concentration_mg_L / 1e6
```

The conversion is 254,000 L per hectare-inch. Maximum concentrations are
TN 1,500, TP 300 and BOD 2,000 mg/L. The bundled examples use TN, TP and TSS.
PLET mode uses the host's representative-event precipitation inputs.
Statistical mode derives runoff from annual host precipitation with zero
initial abstraction, default 120 rainy days, rain correction 0.90 and runoff
day fraction 0.50. `rain_days` can be replaced with local fixed or uncertain
values. These statistical defaults are screening assumptions. Derived
feedlot runoff is bounded by annual precipitation.

Mass-based runs use `exposed_count = count * animal_days / 365` for
each cohort before applying the density ceiling. The same count and
occupancy draws determine production. A 366-day cohort contributes
366/365 of nominal annual exposure. This annual approximation spreads
occupancy uniformly over runoff events and cannot represent seasonal
occupancy and rainfall correlations. The TN and TP demands are subject
to the operation balance above. BOD has no modeled excretion budget.
Concentration-increment runs retain the representative annual count
and empirical direct loading.

The routine supplies no direct feedlot TSS. Because the footprint removes
background load for all pollutants, adding feedlots can lower modeled TSS
without supplying a replacement sediment source. That decrease cannot be
interpreted as a sediment benefit or a complete estimate of feedlot sediment
export.

## BMP targeting, recovery and costs

`feedlot_bmp_cps` must list distinct codes in the formulation's `cps` list.
These practices treat direct feedlot sources on operation hosts. Other
practices treat agricultural/background sources, including manure-associated
field loads. Codes 393, 412, 656 and 657 cannot be designated feedlot-only.
Supply pollutant/pathway response in the usual efficiency table. Failure
and signed-efficiency conventions follow [BMP simulation](bmp_simulation.md).

For fixed-inventory evaluation, declare `feedlot_practice_codes` matching
the formulation's `feedlot_bmp_cps`. The evaluator validates host and design
compatibility and retains inventory costs. See [annual execution](annual_execution.md)
for facility features, source targeting and attributed impacts.

### Manure recovery

The optional mass-based table `afo_feedlot_manure_effects` has one row per
`(afo_id, cps)` with `additional_collection_fraction`, fixed or distributed
in [0, 1]. The CPS must be feedlot-only. When that practice is installed on
the host, it collects fraction `r` of the remaining uncollected manure.

```text
collection_after = collection_before + (1 - collection_before) * r
```

Successive practices apply the equation to the remaining fraction. BMP
failure scales `r` by the same factor used for runoff efficiency. The model
recalculates N/P availability and field export over the existing receivers
and weights. Earlier field BMP reductions continue to affect newly collected
manure. Increased field export can offset the direct feedlot reduction.

Specify recovery separately from runoff efficiency. A CPS code alone
does not imply recovery. Practices without matching rows leave collection
unchanged. Concentration-increment mode rejects the recovery table.

For a practice with both effects, the model recomputes the supply limit
after recovery, preserving the installed runoff treatments. The additional
reduction attributable to recovery is the difference between the two
treated direct loads at the old and new supply. If demand remains below
both supplies, the direct change from recovery alone is zero. The
additional collection still reaches the management and receiving-field
calculations.

### Feedlot costing

Physical inventory generation owns facility dimensions and costs. A `feature`
design supplies its `feature_id`, host `pid`, footprint `area_ha` and any
`length_m` needed by length-based components. The strategy's cost table can
combine `USD/ha`, `USD/m` and `USD/project` components. These quantities are
sampled and saved before scientific evaluation. See [feature designs and
costs](../standalone_generation.md).

The annual evaluator validates the feature's scientific AFO identity and
footprint, then preserves its cost. A whole-host infield design can represent a
feedlot source intervention with project-level or unknown costs, but the host
parcel area is not a facility footprint for dimension-based costing.

## Outputs and accounting

Set `diagnostics: true` in the evaluation YAML and retain detailed records to
keep the following named scientific tables. They belong to the same evaluation
as its declared outlet response, with inventory, parameter-set and replicate
identities preserved. The [annual diagnostics guide](annual_execution.md#scientific-diagnostics)
explains storage and CSV export.

| Diagnostic table | Contents |
|---|---|
| `afo_manure_assignments` | AFO, host, receiver, eligible hectares and allocation method before BMPs. Concentration mode also reports `manure_months` |
| `afo_load_components` | Baseline/final feedlot and manure-field loads by pollutant and transport pathway. Manure-associated subsurface components remain zero |
| `afo_mass_ledger` | Baseline mass-based per-receiver production, application, export, fractions, hectare rates and optional runoff/reference depth |
| `afo_operation_budgets` | One row per operation with baseline and `final_` nutrient flows and supply-limit frequencies |
| `afo_operation_states` | One row per operation and step, including baseline step 0 and each placement in inventory order |
| `afo_manure_bmp_effects` | Recovery, collection, additional field availability, induced export and additional avoided direct runoff after treatment |

Operation-wide quantities repeat on each receiver row of the mass ledger.
Use operation budgets for totals. For each `tn_` and `tp_` prefix,
`exported_kg` means receiving-field surface export and
`field_export_fraction` divides it by applied mass, with null for no
application. `direct_demand_kg` is the empirical loss, `direct_shortfall_kg`
is the demand above supply, and `direct_limited` flags positive shortfall.
`direct_mobilized_kg` describes extra direct loss under a negative
efficiency and is included in `direct_runoff_kg`. Inspect `unexplained_kg`
for the signed budget error. `direct_limited_count` and
`direct_limited_fraction` use all recorded steps including the baseline.
These are frequencies along one placement sequence. For ensemble
frequencies, compare the same step across realizations.

In concentration mode, parcel `initial_concentration` includes the manure
increment and `initial_subsurface` has no manure-specific addition.

BMP records separate `direct_bmp_removed_{pollutant}_kg_yr`,
`induced_manure_tn/tp_kg_yr` and net `removed_mass_{pollutant}_kg`.
For recovery BMPs, `baseline_mass_{pollutant}_kg` includes the current host
and receiving parcels with nonzero induced export, each once, identified by
`mass_accounting_pids`. This gives `overall_reduction_fraction_{pollutant}`
a spatially consistent denominator. `treated_baseline_mass_{pollutant}_kg`
still describes the directly treated source. Consequently,
`realized_efficiency_{pollutant}` can be negative or outside usual practice
ranges when off-site manure effects are included. These are placement-level
ratios. Overlapping placements can repeat a parcel baseline and must not be
summed into a watershed-wide percentage.

## Bundled examples and inspection

The [East Fork examples](../../examples/east_fork/readme.md) contain four
mass-based packages and one alternative concentration-increment package.
Paths below are relative to `examples/east_fork/`.

| Package | Method and additional tables |
|---|---|
| `plet_rusle/{deterministic,stochastic}/animal_operations.gpkg` | Mass-based Option A, with `afo_manure_management` |
| `statistical/{deterministic,stochastic}/animal_operations.gpkg` | Mass-based Option A, with management, `afo_field_eligibility` and `afo_hydrology` |
| `plet_rusle/reference/afo_concentration.gpkg` | Concentration increment, with `manure_months` and `afo_manure_concentration_increments` |

All contain operations, animals and explicit receiving-field tables. Each
primary directory selects its own `excretion_factors.csv`. Fixed sets use
reference mean rates and the median field count. Stochastic sets retain
their supplied distributions. Statistical eligibility lists parcels 1–4
within the 2,563-parcel landscape, and one NULL-pid precipitation row covers
the hosts. Option A needs no receiving-field runoff. To enable Option B,
provide statistical receiving-field runoff and a positive reference depth,
or use PLET's calculated runoff with a positive reference depth.

The operation layer contains two synthetic EPSG:4326 points at host-parcel
centroids, `AFO_DEMO_01` at pid 1 and `AFO_DEMO_02` at pid 3. The first has
explicit receivers and the second uses sampled allocation with default
`nearest` selection. All input tables carry row-specific `notes`, and the
remaining AFO tables are nonspatial. No separate custom documentation tables
are needed. These are illustrative inputs, including the 5% TN and 2% TP
export fractions and the statistical 30/40/30% background pathway split.
The source-method references do not calibrate those example values.

The examples omit manure-recovery rows. Feedlot CPS 313 efficiencies are
fixed illustrative values. The study strategies select field practices.
Explicit facility interventions can be supplied as physical feature inventories
with appropriate design and cost assumptions.

To try concentration loading, copy a PLET parameterization directory to a
sibling under `plet_rusle/`, select
`animal_operations: ../reference/afo_concentration.gpkg`, and replace its
entire `manure_loading` mapping with `method: concentration_increment`.
Keep the combined efficiency table and `feedlot_bmp_cps: [313]`.
`evaluation.yaml` discovers the changed scientific dependencies. The
alternative package retains a sampled receiver count, so it does not become
fully deterministic by copying the fixed parameterization.

Inspect tables in QGIS or SQLite. When editing inputs, update row notes and
host-point geometry, check SQLite integrity and `gpkg_contents` registration,
then run the associated example and inspect allocations, operation budgets
and source components. A centroid may lie outside an irregular polygon.
Scientific association continues to use its host PID.

## Method sources

- [EPA PLET User's Guide, v2.0 (2024), Appendix C](https://www.epa.gov/system/files/documents/2024-10/user-guide-oct-24-update_final_508-full.pdf) documents runoff and feedlot equations.
- [EPA BMP Efficiency References for PLET (2023), Table 3](https://ordspub.epa.gov/ords/grts/r/grtsadm/files/static/v287/BMP%20Efficiency%20References%20Doc%20082023.pdf) provides source-method context for BMP efficiencies.
- [ASAE D384.1 FEB03](../../src/basin_bmp_sim/data/afo/ASAE_D384.1.pdf) supplies the default animal nutrient excretion reference. The bundled CSV records parameter-level provenance.
