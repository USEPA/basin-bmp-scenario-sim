"""Configuration keys, defaults and case-insensitive lookup for annual runs and physical BMP generation."""

from typing import Any, Mapping

# Config keys
CFG_DOMAIN = "domain"
CFG_PARCELS = "parcels"
CFG_HUC_PARAMETERS = "huc_parameters"
CFG_OUTLETS = "outlets"
CFG_POLLUTANTS = "pollutants"
CFG_CPS = "cps"
CFG_POLLUTANT_LOAD_RATE = "pollutant_load_rate"
CFG_BMP_EFFICIENCY = "bmp_efficiency"
CFG_BMP_COST = "bmp_cost"
CFG_DELIVERY_RATIOS = "delivery_ratios"
CFG_DETERMINISTIC_BMP_DESIGN_PARAMETERS = "deterministic_bmp_design_parameters"
CFG_BUFFER_DEPTH_FT = "buffer_depth_ft"
DEFAULT_BUFFER_DEPTH_FT = 35.0

# Configuration path resolution
PLET_HYDROLOGY_LABEL = "plet_hydrology_inputs"
CONFIG_PATH_KEYS = (
    CFG_DOMAIN,
    CFG_PARCELS,
    CFG_HUC_PARAMETERS,
    CFG_OUTLETS,
    "animal_operations",
    CFG_BMP_EFFICIENCY,
)

# Optional PLET/RUSLE load-generation block
CFG_LOAD_GENERATION = "load_generation"
LOAD_MODE_STATISTICAL = "statistical"
LOAD_MODE_PLET_RUSLE = "plet_rusle"
LOAD_PLET_INPUTS = "plet_inputs"
LOAD_RUSLE_INPUTS = "rusle_inputs"
LOAD_CONCENTRATIONS = "pollutant_concentrations"
LOAD_GROUNDWATER_CONCENTRATIONS = "groundwater_concentrations"
LOAD_GROUNDWATER_LOADS = "groundwater_loads"
LOAD_TREAT_GROUNDWATER_WITH_BMPS = "treat_groundwater_with_bmps"

# BMP failure configuration
CFG_BMP_FAIL_RATE = "bmp_fail_rate"            # probability [0,1] a BMP fails
CFG_BMP_FAIL_REDUCTION = "bmp_fail_reduction"  # efficiency scale [0,1] on failure
DEFAULT_BMP_FAIL_REDUCTION = 0.25

# Fractions to split parcel load rates by pathway
CFG_POLLUTANT_LOAD_RATE_FRAC_SURFACE = "pollutant_load_rate_frac_surface"
CFG_POLLUTANT_LOAD_RATE_FRAC_SHALLOW = "pollutant_load_rate_frac_shallow"
CFG_POLLUTANT_LOAD_RATE_PATHWAY_FRACTIONS = "pollutant_load_rate_pathway_fractions"


def ci_get(d: Mapping[str, Any], key: str) -> Any:
    """Return the unique case-insensitive match, or None if the key is absent.

    Parameters
    ----------
    d : dict
        Configuration mapping that must have at most one key equivalent to the
        requested spelling ignoring case.
    key : str
        Requested configuration key; matching is case-insensitive.

    Returns
    -------
    Any
        The unique case-insensitive match, or None if the key is absent.
    """
    key_l = str(key).lower()
    matches = [v for k, v in d.items() if str(k).lower() == key_l]
    if len(matches) > 1:
        raise ValueError(f"Duplicate configuration key {key!r} (case-insensitive)")
    return matches[0] if matches else None
