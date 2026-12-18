"""Prepare the scientific and hydrologic inputs shared by annual realizations."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property
import logging
from typing import Any, Mapping

import pandas as pd

from basin_bmp_sim.common.columns import COL_POLLUTANT, COL_PATHWAY
from basin_bmp_sim.common.distributions import stats_from_row
from basin_bmp_sim.common.table_normalization import is_nonblank
from basin_bmp_sim.common.logging import log_scope
from basin_bmp_sim.science.afo.excretion import validate_excretion_groups
from basin_bmp_sim.science.annual.shared_inputs import validate_load_groups, validate_plet_groups
from basin_bmp_sim.config.keys import LOAD_MODE_PLET_RUSLE, LOAD_MODE_STATISTICAL
from basin_bmp_sim.domain.landscape import fingerprint_upstream
from basin_bmp_sim.domain.parcel_graph import immediate_upstream_indices
from basin_bmp_sim.science.formulations.plet_rusle.parameters import PLET_PATHWAY_VALUES
from basin_bmp_sim.science.formulations.builder import validate_formulation_selection
from basin_bmp_sim.science.formulations.registry import select_formulation


# Keys in the prepared annual table mapping.
DATA_PARCELS = "parcels"
DATA_PARCEL_DOWN_MAP = "parcel_down_map"
DATA_PARCEL_OUT_MAP = "parcel_out_map"
DATA_POLLUTANTS = "pollutants"
DATA_CPS = "cps"
DATA_OUTLET_LOC = "outlet_loc"
DATA_OUTLET_TARGET = "outlet_target"
DATA_OUTLET_MEAN = "outlet_mean"
DATA_BMP_EFFICIENCY = "bmp_eff"
DATA_POLLUTANT_LOAD_RATE = "pollutant_load_rate"
DATA_DELIVERY_RATIOS = "delivery_ratios"
DATA_AVG_AREA_HA = "avg_area_ha"
DATA_AVG_PERIM_M = "avg_perim_m"
DATA_LOAD_GENERATION = "load_generation"
DATA_PLET_INPUTS = "plet_inputs"
DATA_RUSLE_INPUTS = "rusle_inputs"
DATA_POLLUTANT_CONCENTRATIONS = "pollutant_concentrations"
DATA_GROUNDWATER_CONCENTRATIONS = "groundwater_concentrations"
DATA_PATHWAYS = "pathways"
DATA_POLLUTANT_LOAD_RATE_PATHWAY_FRACTIONS = "pollutant_load_rate_pathway_fractions"
DATA_POLLUTANT_LOAD_RATE_IS_AGGREGATE = "pollutant_load_rate_is_aggregate"


def _outlet_values(table, column):
    """Index outlet observations or targets by outlet and pollutant.

    Parameters
    ----------
    table : pandas.DataFrame or None
        Outlet rows containing ``oid``, ``pollutant``, and the requested
        observed-mean or target column; ``None`` gives an empty lookup.
    column : str
        Numeric statistic column, such as ``mean`` or ``target``, whose annual
        mass values are indexed.

    Returns
    -------
    dict
        Observed or target values indexed by ``(outlet ID, pollutant)``.
    """
    if table is None:
        return {}
    return {
        (str(row["oid"]), str(row[COL_POLLUTANT])): float(row[column])
        for _, row in table.iterrows()
    }


def _delivery_coefficients(table):
    """Prepare delivery-factor mappings for each parcel and outlet pair.

    Parameters
    ----------
    table : pandas.DataFrame or None
        Validated ``pid``/``oid`` rows with sediment and nutrient field-to-
        stream and stream-to-outlet fractions; ``None`` gives an empty lookup.

    Returns
    -------
    dict
        Delivery coefficient mappings indexed by ``(parcel ID, outlet ID)``.
    """
    if table is None:
        return {}
    columns = ("sdr_f_to_s", "sdr_s_to_o", "ndr_f_to_s", "ndr_s_to_o")
    return {
        (str(row["pid"]), str(row["oid"])): {col: float(row[col]) for col in columns}
        for _, row in table.iterrows()
    }


def _statistics(row, identifiers):
    """Prepare a canonical load-rate or efficiency distribution in internal units.

    Parameters
    ----------
    row : mapping or pandas.Series
        One prepared scientific row containing canonical statistics and
        identifier fields.
    identifiers : sequence of str
        Identifier columns excluded from a row's numeric distribution
        specification.

    Returns
    -------
    dict
        Numeric statistics in kg/ha/yr or fractional efficiency, with the
        optional shared-draw label. Converted rows have no unit metadata.
    """
    kind = "load_rate" if "pid" in identifiers else "fraction"
    stats = stats_from_row(row, identifiers, expected_kind=kind)
    if is_nonblank(row.get("sample_group")):
        stats["sample_group"] = str(row["sample_group"]).strip()
    return stats


def _efficiency_statistics(table, bmp_cps, pollutant_to_index):
    """Arrange pathway efficiency distributions in practice and pollutant order.

    Parameters
    ----------
    table : pandas.DataFrame
        Efficiency distributions keyed by ``cps``, ``pollutant``, and
        ``pathway``; efficiencies are signed fractions.
    bmp_cps : sequence of int
        Available practice codes in their configured order.
    pollutant_to_index : mapping of str to int
        Map from canonical pollutant names to load-array column indices.

    Returns
    -------
    dict
        Practice-keyed tuples of pollutant/pathway distribution mappings.
    """
    result = {code: [None] * len(pollutant_to_index) for code in bmp_cps}
    for _, row in table.iterrows():
        values = result[int(row["cps"])]
        index = pollutant_to_index[str(row[COL_POLLUTANT])]
        if values[index] is None:
            values[index] = {}
        path = str(row[COL_PATHWAY]).strip().lower()
        values[index][path] = _statistics(row, ("cps", COL_POLLUTANT, COL_PATHWAY))
    return {code: tuple(values) for code, values in result.items()}


def _load_rate_statistics(table, pid_to_index, pollutant_to_index, aggregate, mode):
    """Arrange parcel load distributions in the prepared model array order.

    Parameters
    ----------
    table : pandas.DataFrame or None
        Effective parcel/pollutant load distributions in kg/ha/yr, optionally
        keyed by pathway. ``None`` is permitted only for the PLET/RUSLE mode.
    pid_to_index : mapping of str to int
        Map from canonical parcel ID to its position in the full hydrologic
        domain.
    pollutant_to_index : mapping of str to int
        Map from canonical pollutant names to load-array column indices.
    aggregate : bool
        Whether one aggregate load is supplied instead of explicit pathway
        loads.
    mode : str
        Load-generation mode, normally ``statistical`` or ``plet_rusle``.

    Returns
    -------
    tuple
        Parcel-ordered tuples of pollutant distributions, including pathway
        mappings when explicit.
    """
    result = [[None] * len(pollutant_to_index) for _ in pid_to_index]
    if table is None:
        if mode != LOAD_MODE_PLET_RUSLE:
            raise ValueError("pollutant_load_rate is required in statistical load-generation mode")
    else:
        for _, row in table.iterrows():
            values = result[pid_to_index[str(row["pid"])]]
            index = pollutant_to_index[str(row[COL_POLLUTANT])]
            stats = _statistics(row, ("pid", COL_POLLUTANT, COL_PATHWAY))
            if aggregate:
                values[index] = stats
            else:
                if values[index] is None:
                    values[index] = {}
                path = str(row[COL_PATHWAY]).strip().lower()
                values[index][path] = stats
    return tuple(tuple(values) for values in result)


@dataclass(frozen=True)
class PreparedAnnualInputs:
    """Ordered scientific domain, input tables and lookup values for annual workers.

    Parcel indices cover the full hydrologic domain. Tables and lookup mappings
    belong to this prepared snapshot and are read-only by convention. The
    scientific context owns the RNG. Each realization owns its sampled loads.
    """

    parcel_ids: tuple[str, ...]
    pid_to_index: Mapping[str, int]
    pollutants: tuple[str, ...]
    parcel_area_ha: tuple[float, ...]
    parcel_perim_m: tuple[float, ...]
    parcel_out_oids: tuple[tuple[str, ...], ...]
    parcel_up_idxs: tuple[tuple[int, ...], ...]
    outlet_oids: tuple[str, ...]
    outlet_target_map: Mapping[tuple[str, str], float]
    outlet_mean_map: Mapping[tuple[str, str], float]
    delivery_coeffs: Mapping[tuple[str, str], Mapping[str, float]]
    bmp_efficiency_stats: Mapping[int, tuple[Mapping[str, dict[str, Any]] | None, ...]]
    pollutant_load_rate_stats: tuple[tuple[Mapping[str, Any] | None, ...], ...]
    load_generation_mode: str
    bmp_cps: tuple[int, ...]
    pathway_names: tuple[str, ...]
    pollutant_load_rate_pathway_fractions: Mapping[str, float] | Mapping[str, Mapping[str, float]]
    pollutant_load_rate_is_aggregate: bool
    load_generation: Mapping[str, Any] = field(default_factory=dict)
    plet_inputs: pd.DataFrame | None = None
    rusle_inputs: pd.DataFrame | None = None
    pollutant_concentrations: pd.DataFrame | None = None
    groundwater_concentrations: pd.DataFrame | None = None
    groundwater_loads: bool = False
    afo_inputs: Mapping[str, Any] | None = None
    feedlot_bmp_cps: frozenset[int] = frozenset()
    plet_urban_categories: Mapping[str, tuple[dict[str, Any], ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate group definitions once, including programmatic model inputs."""
        validate_excretion_groups(self.afo_inputs)
        if self.load_generation_mode == LOAD_MODE_PLET_RUSLE:
            validate_plet_groups(self)
        elif self.load_generation_mode == LOAD_MODE_STATISTICAL:
            validate_load_groups(self)

    @cached_property
    def landscape_sha256(self) -> str:
        """Hash this snapshot's immutable parcel dimensions and links on first use.

        Returns
        -------
        str
            Cached SHA-256 hex digest of the prepared parcel IDs, dimensions, and
            drainage links, independent of their original geometry serialization.
        """
        return fingerprint_upstream(
            self.parcel_ids, self.parcel_area_ha, self.parcel_perim_m, self.parcel_up_idxs
        )

    @classmethod
    def from_loaded(cls, cfg: Mapping[str, Any], data: Mapping[str, Any],
                    logger: logging.Logger) -> PreparedAnnualInputs:
        """Prepare validated annual data for fixed-inventory evaluation.

        Parameters
        ----------
        cfg : mapping
            Annual scientific configuration with resolved input paths and the
            scientific settings required by this loader or evaluator.
        data : Mapping[str, Any]
            Validated annual input bundle returned by the input loader.
        logger : logging.Logger
            Logger receiving validation, preparation, or realization diagnostics;
            framework loggers also support the verbose level.

        Returns
        -------
        PreparedAnnualInputs
            Scientific snapshot with ordered full-domain parcel arrays, validated
            pathway distributions, outlet delivery factors, AFO inputs, and
            registered formulation settings.
        """
        if "simulation" in cfg or "load_generation" in cfg:
            loaded_mode = (data.get(DATA_LOAD_GENERATION) or {}).get(
                "mode", data.get("load_generation_mode", "statistical"))
            mode = str(loaded_mode).strip().lower()
            # Resolve executable overrides only when the user declares them.
            select = validate_formulation_selection if "simulation" in cfg else select_formulation
            if select(cfg, default_mode=mode).baseline_mode != mode:
                raise ValueError("load_generation.mode disagrees with prepared annual inputs")

        with log_scope(label="prepare_lookup_tables", logger=logger):
            parcels = data[DATA_PARCELS]
            ids = parcels["pid"].astype(str)
            if ids.duplicated().any():
                duplicates = sorted(ids[ids.duplicated()].unique().tolist())
                raise ValueError(f"Duplicate parcel IDs found in loaded parcels: {duplicates}")
            parcel_ids = tuple(ids)
            pid_to_index = {pid: i for i, pid in enumerate(parcel_ids)}
            pollutants = tuple(data[DATA_POLLUTANTS])
            pollutant_to_index = {pol: i for i, pol in enumerate(pollutants)}
            bmp_cps = tuple(sorted(int(code) for code in data[DATA_CPS]))
            generation = deepcopy(dict(data.get(DATA_LOAD_GENERATION) or {}))
            mode = str(generation["mode"]).strip().lower()
            default_pathways = PLET_PATHWAY_VALUES if mode == LOAD_MODE_PLET_RUSLE else ("surface",)
            aggregate = bool(data[DATA_POLLUTANT_LOAD_RATE_IS_AGGREGATE])
            routes = data[DATA_PARCEL_OUT_MAP]
            afo = data.get("afo_inputs")
            prepared = cls(
                parcel_ids=parcel_ids, pid_to_index=pid_to_index, pollutants=pollutants,
                parcel_area_ha=tuple(parcels["area_ha"].astype(float)),
                parcel_perim_m=tuple(parcels["perim_m"].astype(float)),
                parcel_out_oids=tuple(tuple(map(str, routes[pid])) for pid in parcel_ids),
                parcel_up_idxs=immediate_upstream_indices(data[DATA_PARCEL_DOWN_MAP], pid_to_index),
                outlet_oids=tuple(data[DATA_OUTLET_LOC]["oid"].astype(str)),
                outlet_target_map=_outlet_values(data.get(DATA_OUTLET_TARGET), "target"),
                outlet_mean_map=_outlet_values(data.get(DATA_OUTLET_MEAN), "mean"),
                delivery_coeffs=_delivery_coefficients(data.get(DATA_DELIVERY_RATIOS)),
                bmp_cps=bmp_cps,
                bmp_efficiency_stats=_efficiency_statistics(
                    data[DATA_BMP_EFFICIENCY], bmp_cps, pollutant_to_index),
                pollutant_load_rate_stats=_load_rate_statistics(
                    data.get(DATA_POLLUTANT_LOAD_RATE), pid_to_index, pollutant_to_index,
                    aggregate, mode),
                pathway_names=tuple(data.get(DATA_PATHWAYS) or default_pathways),
                pollutant_load_rate_pathway_fractions=deepcopy(
                    data.get(DATA_POLLUTANT_LOAD_RATE_PATHWAY_FRACTIONS) or {}),
                pollutant_load_rate_is_aggregate=aggregate,
                load_generation=generation, load_generation_mode=mode,
                plet_inputs=deepcopy(data.get(DATA_PLET_INPUTS)),
                plet_urban_categories=deepcopy(data.get("plet_urban_categories", {})),
                rusle_inputs=deepcopy(data.get(DATA_RUSLE_INPUTS)),
                pollutant_concentrations=deepcopy(data.get(DATA_POLLUTANT_CONCENTRATIONS)),
                groundwater_concentrations=deepcopy(data.get(DATA_GROUNDWATER_CONCENTRATIONS)),
                groundwater_loads=mode == LOAD_MODE_PLET_RUSLE,
                afo_inputs=(None if afo is None else
                            deepcopy({k: v for k, v in afo.items() if k != "feedlot_cost_dimensions"})),
                feedlot_bmp_cps=frozenset(map(int, data.get("feedlot_bmp_cps") or ())),
            )
            logger.verbose(
                f"Prepared lookup tables: parcels={len(parcel_ids)}, "
                f"pollutants={len(pollutants)}, bmp_types={len(bmp_cps)}"
            )
            if "pathway_uncertainty" in cfg:
                from basin_bmp_sim.science.formulations.pathway_uncertainty import validate_pathway_uncertainty
                validate_pathway_uncertainty(cfg, prepared)
            if "bmp_exposure" in cfg:
                from basin_bmp_sim.science.bmp_response.exposure import prepare_exposure
                prepare_exposure(cfg, prepared, 0)  # Validate identities before the first inventory.
            return prepared
