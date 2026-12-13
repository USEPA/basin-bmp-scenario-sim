# Bundled annual pollutant formulations

[Repository overview](../../readme.md) | [Input and output reference](input_output_reference.md)

The bundled models estimate annual parcel and outlet pollutant loads. They are
two scientific evaluators available within the model-agnostic framework. They
share BMP response and delivery accounting, with different assumptions for
baseline load generation.

| Load-generation mode | Approved formulation | Baseline calculation | Pathways |
|---|---|---|---|
| `statistical` | `statistical_annual_v1` | Supplied parcel load-rate values or distributions | User-defined categories |
| `plet_rusle` | `plet_rusle_annual_v1` | Runoff, infiltration, concentrations and optional RUSLE sediment | `surface` and `subsurface` |

Use [fixed-inventory evaluation](annual_execution.md) to evaluate the same
physical inventory under alternative formulations, parameter sets and scientific
replicates. The evaluator applies each inventory in its recorded order,
retaining current loads so interacting treatments act on what remains. Optional
diagnostics expose those actual intermediate outlet states.

## Quantities and interpretation

Concentrations are mass per water volume, usually mg/L. `load_rates` are annual
areal rates in kg/ha/year for each parcel, pollutant and pathway. Multiplying by
parcel area and the one-year timestep gives mass in kg. A pathway separates
components that may respond differently to BMPs. Statistical labels may describe
surface, tile, groundwater or other user-defined categories. PLET `surface`
combines runoff and applicable sediment-bound loads, while `subsurface` contains
infiltration-derived non-TSS loads.

Input distributions can represent uncertain baseline rates, physical inputs,
BMP efficiencies, failure and costs. Their draws produce outcomes conditional
on the chosen formulation, distributions and dependencies. A parameter set
defines those assumptions, including any distributions and failure probabilities.
A replicate resamples the evaluator's stochastic quantities while retaining
the same inventory, formulation and parameter set. The chosen experimental
design determines which uncertainties vary between sets and which vary within
replicates. See [uncertainty analysis](../uncertainty_analysis.md).

These annual models do not explicitly resolve daily hydrology, channel
hydraulics, in-stream transformation, groundwater travel times, or changing BMP
biogeochemistry. Specified input distributions and delivery coefficients can
represent effects attributed to those processes, but the resulting ensemble
does not automatically cover unknown or omitted mechanisms.

## Statistical mode

Select `load_generation.mode: statistical`. Supply
`input_pollutant_load_rate` in kg/ha/year, keyed by parcel and pollutant, with an
optional pathway. Values can resolve from parcel, HUC or domain tables using
the [input hierarchy](input_output_reference.md#huc-and-domain-parameter-geopackages).
Every modeled parcel and pollutant needs effective coverage. Aggregate and
pathway-specific rows cannot be mixed across scopes in one run.

Pathway-specific rates directly define the baseline components. For aggregate
rates with multiple active efficiency pathways, provide fractions matching
those pathways and summing to one.

```yaml
load_generation:
  mode: statistical
pollutant_load_rate_pathway_fractions:
  surface: 0.70
  shallow_subsurface: 0.20
  tile: 0.10
```

The example above shares a split across pollutants. You can instead supply
one complete map per pollutant. The [East Fork example](../../examples/east_fork/statistical/pathways.md)
keeps one aggregate draw per pollutant and assigns all background sediment to
the surface. Pathway fractions and transport to the outlet represent separate
processes. See the [sediment delivery comparison](../../examples/east_fork/delivery.md).

Statistical mode uses the supplied load rates directly. It does not derive
background runoff, infiltration or erosion. Inherited HUC/domain distributions
share a draw across parcels inheriting a source row. NULL-pid parcel defaults
are sampled independently unless explicitly grouped. Distribution and grouping
rules are documented in the [input reference](input_output_reference.md#numeric-input-distributions).

## PLET/RUSLE mode

Select `load_generation.mode: plet_rusle`. Classification, rainfall, curve
number, infiltration fraction, RUSLE factors and concentrations use dedicated
`input_*` tables. Each modeled land-cover/HSG pair requires user-supplied curve
number and infiltration-fraction definitions. There is no built-in lookup
fallback or separate `hydrology_lookup` file.

The supported land covers are `urban`, `cropland`, `pastureland`, `forest` and
`user_defined`, with HSG `A`, `B`, `C` or `D`. Required concentrations are surface
values for non-TSS pollutants, surface TSS where RUSLE is absent,
and subsurface values for non-TSS pollutants. Correctly labeled surface BMP
efficiencies are required. Missing or unusable correctly labeled subsurface
efficiencies become zero and are logged. See the
[variable schemas](input_output_reference.md#scientific-variable-tables).

### Annual equations and units

Let `d = rain_days × runoff_day_fraction`, the corrected number of runoff days.
The required `avg_rain_in` supplies event rainfall `P` in inches, corresponding
to PLET's `AVG_RAIN` quantity. The required `rain_days` supplies annual frequency.
Curve-number runoff uses

```text
S = 1000 / CN - 10
Ia = ia_ratio × S
Q = 0                                  when P <= Ia
Q = (P - Ia)^2 / (P - Ia + S)           otherwise
annual_runoff_in = Q × d × runoff_multiplier
```

The implementation returns zero for a zero denominator and zero annual runoff
when corrected runoff days are zero. The annualized precipitation used by
these equations is `P × d`. Annual infiltration equals this amount multiplied by
`infiltration_fraction × groundwater_multiplier`. Infiltration is an empirical
estimate computed separately from runoff, so these equations do not close a
water balance.

One inch over a hectare is 254,000 L. Concentration in mg/L multiplied by annual
volume in L/ha and divided by 1,000,000 gives kg/ha/year. With all five RUSLE
factors, gross soil loss is `R × K × LS × C × P` in US tons/acre/year. After
conversion to kg/ha/year, multiply by sediment delivery ratio (default 1),
`sediment_multiplier` and `sediment_delivery_multiplier` to obtain sediment load.

| Pollutant component | Annual load rate |
|---|---|
| Surface TSS on a parcel using RUSLE | Sediment load |
| Surface TSS without RUSLE | Runoff volume × surface concentration |
| Surface TN or TP | Runoff-derived load + sediment load × nutrient percentage / 100 × enrichment ratio |
| Other surface pollutants | Runoff volume × surface concentration |
| Non-TSS subsurface pollutants | Infiltration volume × subsurface concentration |
| Subsurface TSS | Zero |

The pollutant-specific load multiplier scales both pathways. Optional defaults
are `ia_ratio=0`, unit runoff/groundwater/sediment/delivery/load multipliers,
enrichment ratio 2, and sediment TN/TP percentages 0. Required hydrology and
concentration inputs are never synthesized. The sediment-generation delivery
ratio is separate from the later parcel-to-outlet delivery coefficients.

Configured RUSLE inputs must resolve all five factors for each parcel using
them. Sediment nutrient percentages, enrichment and delivery factors alone
do not activate RUSLE. Parcels with no erosion factors require a surface
concentration for TSS when it is modeled. The [urban category method](#urban-runoff-and-loading)
uses event mean concentrations for all three surface pollutants, even when
the parcel inherits erosion factors.

The source kernels are `science/hydrology/plet_runoff.py`,
`science/hydrology/plet_infiltration.py`, `science/sediment/rusle_delivery.py`
and `science/formulations/plet_rusle/pathway_loads.py`. Diagnostics use the same
resolved methods. These equations describe the implementation and require
scientific parameterization for each application.

## AFO loading

Both formulations support optional mass-based manure nutrient loading. Animal
counts, occupancy and nutrient production rates define annual TN and TP.
Collected manure goes through off-site transfers and handling before field
application. Uncollected mass bounds direct nutrient runoff. Field surface
export is a fraction of the applied mass. The statistical baseline must exclude these explicitly modeled
manure and feedlot contributions. Its configured `surface_pathway` must match
an active pathway.

Default mass export needs no receiving-field hydrology. With
`runoff_adjusted_export: true`, the export fraction is multiplied by annual
surface runoff divided by positive `reference_runoff_mm`, capped at one.
Statistical mode then requires receiving-field `afo_hydrology.annual_runoff_mm`.
PLET mode uses its computed receiving-field runoff. Direct feedlot loads use
PLET curve-number runoff based on paved fraction in either mode. Statistical
feedlot hosts therefore require `annual_precip_mm`, and a supplied
`feedlot_runoff_mm` is invalid. The alternative `concentration_increment` AFO
method is available only with PLET. See [AFO loading and inputs](animal_feeding_operations.md)
for equations, schemas and bundled examples.

For positive receiving-field runoff, the PLET AFO calculation can express
exported or recovered mass as an equivalent concentration. This conversion
does not change the default export rule, which depends on available manure
mass and the specified export fractions. Feedlot runoff remains a separate
direct surface-loading contribution.

## Shared BMP and outlet accounting

Both formulations update current pathway rates serially using
`L_new = L_old × (1 - treated_fraction × efficiency)`. Signed efficiencies
allow load increases. A wetland affects a monitoring location only if the
wetland host drains to that location. Each contributing parcel retains its
own delivery coefficients. Gauges upstream of the wetland still respond to
local field practices on the contributing parcels. The evaluator uses these
same rules for final outlet loads, signed changes and placement trajectories.

This is a parcel-associated delivery approximation. The connectivity graph
selects contributing parcels, while user-supplied delivery factors account for
delivery to outlets. The model does not explicitly transport mass into and out
of a wetland structure. [BMP simulation](bmp_simulation.md) documents treatment
fractions, stacking, failure and accounting equations.

## Preparing PLET inputs

### HUC12 forcing and assignments

PLET utilities produce a spatial `hucs` layer containing geometry and metadata,
with variables in separate `input_*` tables keyed by 12-character text `huc_id`.
The parcel package stores `parcel_huc(pid, huc_id, area_fraction)`. Each parcel
has one dominant HUC12, without blending across boundaries. Numeric HUC12
distributions share one draw per source row per scenario. Land-cover-indexed
RUSLE and concentration rows match the effective parcel classification. Required
coverage is checked after parcel/HUC/domain inheritance.

Use the download utility to create or refresh HUC12 geometry and dominant
assignments.

```sh
python utils/download_wbd_huc12.py parcels.gpkg huc_parameters.gpkg --initial-plet-export watershed_plet.xlsx
```

`--initial-plet-export` imports fixed `AVG_RAIN`, `RAIN_DAYS` and
`ANNUAL_RAINFALL` from `1. Watershed Land Use`. It is allowed only while all
HUC12 input tables are empty. Later refreshes preserve input rows for retained
HUC12s and drop rows for HUC12s no longer retained. Back up edited inputs before
refreshing. The default `--area-fraction-threshold 0.75` retains a HUC12 when at
least one parcel has that share of its area inside it. Every parcel must remain
covered. The utility reports assignments below the chosen threshold, while the
model also reports assignments below its fixed 0.75 threshold.

`utils/create_parcel_huc.py` creates assignments from existing HUC polygons,
including HUC12s and the other supported levels. The general
[scope reference](input_output_reference.md#parcel-to-huc-assignment) explains
stored and in-memory assignments.

### Generate model inputs from a workbook

```sh
python utils/create_plet_model_inputs.py parcels.gpkg parcels watershed_plet.xlsx
```

This creates new `<source-stem>_plet.gpkg` and `<source-stem>_plet_huc12.gpkg`
beside the source, refusing overwrites. Configure them as `parcels:` and
`huc_parameters:`. The second positional argument names the source parcel
layer. If necessary, GDAL `ogrinfo` renames that layer in the output copy to
`parcels`, preserving feature IDs, metadata, indexes and relationships. The
source layer must have schema-v3 `pid INTEGER PRIMARY KEY`. A separate existing
`parcels` table is an error.

The utility copies unrelated inputs and parcel overrides. Existing curve-number
and infiltration rows take precedence over workbook values for matching
land-cover/HSG pairs, including existing distributions. Workbook `SHG` supplies
HUC12 HSG and replaces the copied parcel HSG table. Alternatively,
`--sssurgo_hsg_true` assigns dominant HSG from downloaded SSURGO polygons and
leaves the registered HUC12 HSG input table empty.

The utility queries the annual NLCD service for its latest available `Year`,
downloads that year's 30 m land-cover raster, and records the source URL/year
in logs and classification notes. It weights intersected raster cells by area,
supporting parcels smaller than one cell. No valid coverage is an error.
Partial nodata coverage is warned and percentages use valid covered area.
Developed, forest, grass/pasture and cultivated-crop classes map to PLET urban,
forest, pastureland and cropland. Two explicit assumptions map dominant barren
class 31 to pastureland and woody wetlands class 90 to forest. Affected rows
are marked `ASSUMPTION` and warnings identify parcel examples. Other unmapped
dominant classes fail. Workbook watershed acreage does not classify parcels.

The diagnostic log defaults to `<parcel-stem>_plet.log`. `--log-path` overrides
it, and `--verbose` adds parcel classification percentages, coverage and pixel
counts. Class summaries and rainfall consistency checks are always logged.
Both workbook utilities read Excel with `calamine`, installed through the
repository dependencies. No `OPENPYXL_LXML` setting is required.

### Workbook nutrient chemistry

The importer uses the [EPA PLET guide](https://www.epa.gov/system/files/documents/2024-10/user-guide-oct-24-update_final_508-full.pdf)
and the labels in the exported reference tables. Concentrations are in mg/L.
Explicit parcel inputs override matching HUC values. Review inherited defaults
for any uncovered combinations.

| Source | Use |
|---|---|
| Table 7 | Surface TN and TP for cropland, pastureland, forest and user-defined land |
| Table 7a | Shallow groundwater TN and TP by land cover, excluding the separate feedlot source |
| Table 4 | Sediment N and P as percentages. A value of 0.08 remains 0.08 percent until divided by 100 in the load calculation. |

Table 2 animal counts and the Animal Weight reference supply live pounds per
watershed. Swine use the HOG weight. Positive counts require positive weights,
including a matching column for any populated young-animal cohort. Table 7
classifies up to 1,500 lb/acre as low density and 2,500 lb/acre or more as
high. Other densities fall in the middle class.

The guide describes livestock density without specifying a unique acreage
denominator. By default, the importer checks both Table 1 cropland plus
pastureland acres and total watershed acres. If these yield different classes
or a required area is zero for a populated HUC, choose an appropriate basis
with `--density-area agricultural` or `--density-area watershed`. The chosen
basis must have positive area. The row notes record the class and acreage
information. The supplied East Fork export gives the low class either way.

When both manure-month fields are zero, Table 7 supplies the unmanured
background. If any retained HUC has positive months, select one source.

- Use `--manure-source external` when the AFO module or another calculation
  supplies manure. Table 7 then contributes the unmanured background.
- Use `--manure-source workbook` for the Appendix C Equation 15 blend.
  For each agricultural land cover, the manure fraction is its reported
  months divided by 12. Interpolate the two surface concentrations with
  this fraction. Groundwater chemistry stays unchanged.

To avoid counting manure twice, a positive `plet_manure_months` on an effective
surface TN or TP input conflicts with separate manure application on the same
receiving field. For sampled allocation this check covers potential agricultural
receivers before the first draw. Keep this metadata when editing generated
concentrations. Review older or manually supplied rows without this marker.

### Urban runoff and loading

For each urban parcel, use the assigned HUC's Table 8 shares of **urban
area**. Each share is a percentage divided by 100. The watershed overlap
fraction and the workbook's urban acres do not enter the parcel calculation.
The nine shares must sum to one within 1e-9. The calculation divides by
their sum to remove any accepted rounding error.

For each category `i`, use the parcel's soil group to select the Table 6a
curve number. Apply the parcel's sampled rainfall, storm frequency, initial
abstraction and runoff multiplier to get annual runoff `Q_i` in inches.
The event mean concentrations `C_i` come from the workbook's **Urban
pollutant concentration** sheet. With normalized shares `f_i`, compute

- Annual parcel runoff (inches) = `sum(f_i × Q_i)`.
- Surface loading (kg/ha/year) = `0.254 × sum(f_i × Q_i × C_i)`, before the pollutant multiplier.
- Pervious fraction = `sum(f_i × (1 − impervious_fraction_i))`.
- Annual parcel infiltration = corrected annual precipitation × infiltration
  fraction on pervious land × pervious fraction × groundwater multiplier.

The category curve numbers already represent impervious surfaces. Apply
the pervious fraction only to infiltration. Table 7a supplies groundwater
TN and TP. TSS has no groundwater pathway. The surface concentrations
include suspended material, so no RUSLE sediment or attached nutrients
are added. The impervious fractions follow the
[EPA PLET User's Guide, Appendix C, Eq. 55](https://www.epa.gov/system/files/documents/2024-10/user-guide-oct-24-update_final_508-full.pdf#page=58).
For the East Fork workbook they yield 45.65% pervious land.

Diagnostics report the runoff-weighted surface concentration. With zero
runoff the computed concentration is recorded as zero. Explicit parcel
concentrations remain visible even when dry. `urban_pervious_infiltration_fraction`
is the coefficient on pervious land. `infiltration_fraction` is its effective
value over the full parcel. The RUSLE sediment diagnostic is zero, and the
surface TSS load appears in the TSS pathway output. See the
[category input schema and method selection](input_output_reference.md#urban-category-inputs).

### Workbook assumptions to review

Table 7 has no urban surface TN or TP row. When all three detailed urban
sheets are absent the converter warns and leaves the aggregate urban
surface nutrients to the user. Partial urban exports fail conversion.
Review the labeled zero TSS placeholders for land covers outside the
category method. Check inherited erosion factors and groundwater hydrology
before using aggregate urban inputs. Zero-valued user-defined curve numbers
are omitted and require positive replacements when used.

Existing GeoPackages do not change when this utility changes. Rebuild HUC
inputs from the original workbook, then pass those fixed outputs explicitly
to `utils/create_plet_vary_inputs.py` with `--parcel-source` and `--huc12-source`.
For both nutrient pathways, a positive fixed concentration becomes the
stochastic median. Fixed zeros remain zero. Recheck affected runs before
using their results.

Raw rainfall correction factors `Rcor` and `RDcor` are absent. The utility
searches 0.001-spaced `Rcor` values from 0.840 to 0.900 and `RDcor` values from
0.350 to 0.500, requiring a near-exact match to
`RDcor / Rcor = ANNUAL_RAINFALL / (AVG_RAIN × RAIN_DAYS)`. For multiple matching
pairs it estimates factors from up to four nearest uniquely reconstructed
HUC12 centroids with inverse-distance weights, then selects the closest pair.
Existing HUC-package factors and notes are not reconstruction inputs. Logs
record rainfall consistency and ambiguity, and table notes mark reconstructed
rows. These estimates need scientific review along with classifications,
concentrations and sediment assumptions.
