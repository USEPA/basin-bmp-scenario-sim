"""Validate PLET classifications, RUSLE parameters, and concentration coverage."""

from __future__ import annotations
from typing import Collection, Dict, Optional, Sequence
import pandas as pd
from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
    _ParcelRowIndex,
    _parameter_row_index,
    _rows_for_pid,
    canonical_parameter_name,
    normalize_plet_hsg,
    normalize_plet_land_cover,
)
from basin_bmp_sim.common.columns import COL_POLLUTANT


def validate_plet_input_table(table: pd.DataFrame, parcel_ids: Sequence[str]) -> pd.DataFrame:
    """Validate and normalize required PLET classifications for every parcel.

    Parameters
    ----------
    table : pandas.DataFrame
        Long-form PLET parameter rows keyed by parcel ID and parameter name,
        with fixed land-cover/HSG classification values.
    parcel_ids : Sequence[str]
        Parcel identifiers in model order.

    Returns
    -------
    pd.DataFrame
        Validated and normalized PLET input table.

    Raises
    ------
    ValueError
        If PLET classifications or parameter rows violate the PLET input contract.
    """
    from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
        PLET_CLASSIFICATION_PARAMETERS,
        PLET_DERIVED_PARAMETERS as _PLET_DERIVED_PARAMETERS,
    )
    normalized = table.copy()
    raw_parameter_labels = normalized["parameter"].map(
        lambda value: str(value).strip().lower().replace("-", "_").replace(" ", "_")
    )
    removed_parameters = sorted(set(raw_parameter_labels[raw_parameter_labels.str.startswith("irrigat")]))
    if removed_parameters:
        raise ValueError(f"PLET irrigation parameters are no longer supported: {removed_parameters}")
    normalized["parameter"] = normalized["parameter"].map(canonical_parameter_name)
    supplied_derived = sorted(
        set(normalized.loc[normalized["parameter"].isin(_PLET_DERIVED_PARAMETERS), "parameter"])
    )
    if supplied_derived:
        raise ValueError(
            "PLET parcel parameter tables may not specify "
            f"{supplied_derived}; use input_curve_number and "
            "input_infiltration_fraction in parcels.gpkg instead"
        )
    classification_mask = normalized["parameter"].isin(PLET_CLASSIFICATION_PARAMETERS)
    if classification_mask.any() and "value" not in normalized.columns:
        raise ValueError("PLET land_cover and hsg classifications require a fixed value column")
    for row_index in normalized.index[classification_mask]:
        parameter = str(normalized.at[row_index, "parameter"])
        value = normalized.at[row_index, "value"]
        if pd.isna(value) or str(value).strip() == "":
            raise ValueError(f"PLET classification row {row_index} for {parameter} requires a fixed value")
        if parameter == "land_cover":
            normalized.at[row_index, "value"] = normalize_plet_land_cover(value)
        else:
            normalized.at[row_index, "value"] = normalize_plet_hsg(value)
    row_index = _parameter_row_index(normalized)
    for pid in map(str, parcel_ids):
        effective = {canonical_parameter_name(row["parameter"]): row
                     for row in _rows_for_pid(normalized, pid, row_index=row_index)}
        missing = [parameter for parameter in PLET_CLASSIFICATION_PARAMETERS if parameter not in effective]
        if missing:
            raise ValueError(f"PLET inputs for pid={pid} are missing required classifications: {missing}")
    return normalized


def validate_plet_runtime_inputs(
    plet_inputs: pd.DataFrame,
    rusle_inputs: Optional[pd.DataFrame],
    pollutant_concentrations: Optional[pd.DataFrame],
    groundwater_concentrations: Optional[pd.DataFrame],
    parcel_ids: Sequence[str],
    pollutants: Sequence[str],
    *, urban_pids: Collection[str] = (),
) -> None:
    """Validate all PLET/RUSLE coverage before the simulation worker starts.

        Parameters
        ----------
        plet_inputs : pd.DataFrame
            PLET parameter input table.
        rusle_inputs : Optional[pd.DataFrame]
            RUSLE parameter input table, if configured.
        pollutant_concentrations : Optional[pd.DataFrame]
            Runtime surface-pathway concentration rows split from the unified
            pollutant concentration input table.
        groundwater_concentrations : Optional[pd.DataFrame]
            Runtime subsurface-pathway concentration rows split from the unified
            pollutant concentration input table.
        parcel_ids : Sequence[str]
            Parcel identifiers in model order.
        pollutants : Sequence[str]
            Pollutant names in model order.
        urban_pids : collection of str, optional
            Urban parcels with validated category-specific surface inputs.

        Raises
        ------
        ValueError
            If any parcel lacks required PLET/RUSLE parameters or pollutant concentrations for runtime load generation.

    """
    from basin_bmp_sim.science.formulations.plet_rusle.parameters import (
        PLET_REQUIRED_INPUTS as _REQUIRED_PLET_INPUTS,
        RUSLE_REQUIRED_INPUTS as _REQUIRED_RUSLE,
    )

    if rusle_inputs is not None and not rusle_inputs.empty and "parameter" in rusle_inputs.columns:
        raw_parameter_labels = rusle_inputs["parameter"].map(
            lambda value: str(value).strip().lower().replace("-", "_").replace(" ", "_")
        )
        removed_parameters = sorted(
            set(raw_parameter_labels[raw_parameter_labels.str.startswith("watershed_area")])
        )
        if removed_parameters:
            raise ValueError(
                f"RUSLE watershed-area parameters are no longer supported: {removed_parameters}; "
                "supply 'sdr' instead"
            )

    plet_rows = _parameter_row_index(plet_inputs)
    rusle_rows = _parameter_row_index(rusle_inputs)
    surface_rows = _ParcelRowIndex(pollutant_concentrations)
    groundwater_rows = _ParcelRowIndex(groundwater_concentrations)
    surface_pols = (None if pollutant_concentrations is None or pollutant_concentrations.empty
                    else pollutant_concentrations[COL_POLLUTANT].astype(str))
    groundwater_pols = (None if groundwater_concentrations is None or groundwater_concentrations.empty
                        else groundwater_concentrations[COL_POLLUTANT].astype(str))

    def effective_parameters(table: Optional[pd.DataFrame], pid: str, row_index) -> Dict[str, pd.Series]:
        """Return the effective parameter rows for a parcel.

        Parameters
        ----------
        table : pandas.DataFrame or None
            Long-form parcel parameter rows, including null-PID defaults; ``None``
            supplies no parameters.
        pid : str
            Parcel identifier.
        row_index : _ParcelRowIndex
            Transient index for this input table.

        Returns
        -------
        Dict[str, pd.Series]
            Effective parameter rows keyed by canonical parameter name.
        """
        if table is None:
            return {}
        return {canonical_parameter_name(row["parameter"]): row
                for row in _rows_for_pid(table, pid, row_index=row_index)}

    def has_concentration(row_index, pols, pid: str, pollutant: str) -> bool:
        """Return whether a parcel has a pollutant concentration input.

        Parameters
        ----------
        row_index : _ParcelRowIndex
            Surface or subsurface row positions, including null-PID defaults.
        pols : pandas.Series or None
            Raw pollutant labels converted to strings once for this table.
        pid : str
            Parcel identifier.
        pollutant : str
            Pollutant name.

        Returns
        -------
        bool
            ``True`` when a matching concentration input exists; otherwise ``False``.
        """
        if pols is None:
            return False
        return any(pols.iloc[position] == pollutant for position in row_index.positions(pid))

    for pid in map(str, parcel_ids):
        plet_effective = effective_parameters(plet_inputs, pid, plet_rows)
        missing_plet = [name for name in _REQUIRED_PLET_INPUTS if name not in plet_effective]
        if missing_plet:
            raise ValueError(f"PLET inputs for pid={pid} are missing required parameters: {missing_plet}")
        rusle_effective = effective_parameters(rusle_inputs, pid, rusle_rows)
        # Sediment content or delivery modifiers alone do not turn on erosion.
        # A category-specific urban source supersedes inherited erosion factors.
        has_rusle = any(k in rusle_effective for k in _REQUIRED_RUSLE)
        if pid not in urban_pids and has_rusle:
            missing_rusle = [name for name in _REQUIRED_RUSLE if name not in rusle_effective]
            if missing_rusle:
                raise ValueError(f"RUSLE inputs for pid={pid} are incomplete; missing: {missing_rusle}")
        for pollutant in pollutants:
            pol = str(pollutant).upper()
            if (pid not in urban_pids and pol in {"TN", "TP"}
                    and not has_concentration(surface_rows, surface_pols, pid, pol)):
                raise ValueError(f"Surface concentration for pid={pid}, pollutant={pol} is required")
            if pol != "TSS" and not has_concentration(groundwater_rows, groundwater_pols, pid, pol):
                raise ValueError(
                    f"Subsurface concentration for pid={pid}, pollutant={pol} is required in plet_rusle mode"
                )
            if (pid not in urban_pids and pol == "TSS" and not has_rusle
                    and not has_concentration(surface_rows, surface_pols, pid, pol)):
                raise ValueError(f"TSS for pid={pid} requires complete RUSLE inputs or a TSS concentration")
