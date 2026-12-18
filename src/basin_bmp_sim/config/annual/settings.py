"""Defaults, path resolution, normalization and validation for bundled annual scientific evaluations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

from basin_bmp_sim.common.validation import integer
from basin_bmp_sim.common.parameter_bounds import (
    FRACTION_DOMAIN,
    validate_scalar_in_domain,
)
from basin_bmp_sim.config.keys import (
    ci_get,
    CFG_BMP_FAIL_RATE,
    CFG_BMP_FAIL_REDUCTION,
    CFG_LOAD_GENERATION,
    CONFIG_PATH_KEYS,
    DEFAULT_BMP_FAIL_REDUCTION,
)


def _normalized_keys(mapping: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize keys without silently choosing among equivalent spellings.

    Parameters
    ----------
    mapping : mapping
        Configuration block whose keys are lowercased without changing the
        supplied values.

    Returns
    -------
    dict
        New mapping with lowercased keys and unchanged values; conflicting
        case-equivalent keys are rejected.
    """
    result = {}
    for key, value in mapping.items():
        canonical = str(key).lower()
        if canonical in result:
            raise ValueError(f"Duplicate configuration key {key!r} (case-insensitive)")
        result[canonical] = value
    return result


def _set_case_insensitive_default(mapping: Dict[str, Any], key: str, value: Any) -> None:
    """Set one input default while respecting existing case-insensitive keys.

    Parameters
    ----------
    mapping : dict
        Configuration mapping modified in place only when the requested case-
        insensitive field is missing or null.
    key : str
        Canonical configuration key to insert or match case-insensitively.
    value : object
        Default configuration value assigned when the existing field is absent
        or null.
    """
    matching_key = next((existing for existing in mapping if str(existing).lower() == key.lower()), None)
    if matching_key is None:
        mapping[key] = value
    elif mapping[matching_key] is None:
        mapping[matching_key] = value


def apply_config_defaults(cfg: Dict[str, Any]) -> None:
    """Apply all supported top-level configuration defaults in one place.

    Parameters
    ----------
    cfg : Dict[str, Any]
        Normalized model configuration mapping.
    """
    _set_case_insensitive_default(cfg, CFG_BMP_FAIL_RATE, 0.0)
    _set_case_insensitive_default(cfg, CFG_BMP_FAIL_REDUCTION, DEFAULT_BMP_FAIL_REDUCTION)
    # A supplied null must reach formulation validation like any other wrong type.
    if not any(str(key).lower() == CFG_LOAD_GENERATION for key in cfg):
        cfg[CFG_LOAD_GENERATION] = {}


def _resolve_config_path_value(value: Any, base_dir: Path) -> Any:
    """Resolve one configured filesystem path relative to a config directory.

    Scalar paths and sequences of paths are supported. Non-path values are
    returned unchanged so this helper can be applied only to known path keys.

    Parameters
    ----------
    value : str, pathlib.Path, sequence or object
        Configured path scalar or list; nonpath inline values pass through
        unchanged.
    base_dir : Path
        Base directory used to resolve relative input paths.

    Returns
    -------
    str, list or object
        Absolute path text, a list of recursively resolved path values, or the
        unchanged value when it is not a supported path representation.
    """
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = base_dir / path
        return str(path.resolve())
    if isinstance(value, list):
        return [_resolve_config_path_value(item, base_dir) for item in value]
    if isinstance(value, tuple):
        return tuple(_resolve_config_path_value(item, base_dir) for item in value)
    return value


def resolve_config_paths(cfg: Dict[str, Any], config_path: Union[str, Path]) -> Dict[str, Any]:
    """Resolve configured file locations against the YAML file's directory.

    This removes any dependency on the process working directory. Resolution
    happens once in the parent process, before inputs are loaded and before
    scientific evaluator workers are launched. Absolute paths are preserved.

    Parameters
    ----------
    cfg : dict[str, Any]
        Normalized model configuration.
    config_path : str or pathlib.Path
        Path to the YAML file that supplied ``cfg``.

    Returns
    -------
    dict[str, Any]
        The same mapping object with known path-valued entries resolved to
        absolute paths.
    """
    config_file = Path(config_path).expanduser().resolve()
    base_dir = config_file.parent

    for key in CONFIG_PATH_KEYS:
        value = ci_get(cfg, key)
        if value is not None:
            cfg[key] = _resolve_config_path_value(value, base_dir)

    load_generation = ci_get(cfg, CFG_LOAD_GENERATION)
    if isinstance(load_generation, dict):
        normalized_load_generation = _normalized_keys(load_generation)
        load_generation.clear()
        load_generation.update(normalized_load_generation)

    manure_loading = ci_get(cfg, "manure_loading")
    if isinstance(manure_loading, dict):
        normalized_manure_loading = _normalized_keys(manure_loading)
        manure_loading.clear()
        manure_loading.update(normalized_manure_loading)
        if manure_loading.get("excretion_factors") is not None:
            manure_loading["excretion_factors"] = _resolve_config_path_value(
                manure_loading["excretion_factors"], base_dir
            )

    return cfg


def normalize_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize configuration keys and apply centralized defaults in place.

    Parameters
    ----------
    cfg : dict[str, Any]
        Raw configuration mapping, typically returned by
        :func:`basin_bmp_sim.common.io.read_config`.

    Returns
    -------
    dict[str, Any]
        The same mapping object after top-level key normalization and default
        application.
    """
    normalized = _normalized_keys(cfg)
    cfg.clear()
    cfg.update(normalized)
    apply_config_defaults(cfg)
    for namespace in (CFG_LOAD_GENERATION, "manure_loading"):
        value = cfg.get(namespace)
        if isinstance(value, dict):
            cfg[namespace] = _normalized_keys(value)
    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    """Validate configuration values after defaults and normalization are applied.

    Parameters
    ----------
    cfg : dict[str, Any]
        Normalized model configuration mapping.

    Raises
    ------
    ValueError
        If a configuration value is non-finite, non-integral where an integer
        is required, or outside its allowed physical range.
    """
    load_generation = ci_get(cfg, "load_generation")
    allowed_top_level = {
        "domain", "parcels", "huc_parameters", "outlets", "pollutants", "cps",
        "animal_operations", "feedlot_bmp_cps", "manure_loading", "bmp_efficiency",
        "load_generation", "simulation", "bmp_fail_rate", "bmp_fail_reduction", "load_group_probability",
        "pollutant_load_rate_pathway_fractions", "pollutant_load_rate_frac_surface",
        "pollutant_load_rate_frac_shallow", "landscape_seed", "response_seed",
        "pathway_uncertainty", "bmp_exposure",
    }
    unknown_top = sorted(str(key) for key in cfg if str(key).lower() not in allowed_top_level)
    if unknown_top:
        raise ValueError(f"Unknown configuration key(s): {unknown_top}")
    from basin_bmp_sim.science.formulations.builder import validate_formulation_selection
    from basin_bmp_sim.science.formulations.pathway_uncertainty import validate_pathway_uncertainty
    validate_formulation_selection(cfg)
    validate_pathway_uncertainty(cfg)
    if "bmp_exposure" in cfg:
        from basin_bmp_sim.science.bmp_response.exposure import validate_exposure_config
        validate_exposure_config(cfg)
    for key in ("landscape_seed", "response_seed"):
        if key in cfg:
            integer(cfg[key], key, high=2**64 - 1)

    if "load_group_probability" in cfg:
        from basin_bmp_sim.science.annual.shared_inputs import load_group_probability
        mode = str((load_generation or {}).get("mode", "statistical")).strip().lower()
        load_group_probability(cfg, mode)

    value = ci_get(cfg, "huc_parameters")
    if value is not None and (not isinstance(value, (str, Path)) or not str(value).strip()):
        raise ValueError("huc_parameters must be one GeoPackage path")

    if isinstance(load_generation, dict):
        allowed_load_generation = {
            "mode", "groundwater_loads", "treat_groundwater_with_bmps", "urban_method",
            "pollutant_load_rate_pathway_fractions",
        }
        unknown_load = sorted(
            str(key) for key in load_generation
            if str(key).lower() not in allowed_load_generation
        )
        if unknown_load:
            raise ValueError(f"Unknown load_generation key(s): {unknown_load}")

        mode = str(load_generation.get("mode", "statistical")).strip().lower()
        if any(str(key).lower() == "urban_method" for key in load_generation):
            method = str(ci_get(load_generation, "urban_method")).strip().lower()
            if mode != "plet_rusle" or method not in ("categories", "aggregate"):
                raise ValueError("load_generation.urban_method requires plet_rusle and must be "
                                 "'categories' or 'aggregate'")
            if method == "categories" and not ci_get(cfg, "huc_parameters"):
                raise ValueError("urban_method categories requires huc_parameters with plet_urban_categories")
        for key in ("groundwater_loads", "treat_groundwater_with_bmps"):
            if key not in load_generation:
                continue
            if mode == "plet_rusle":
                raise ValueError(f"load_generation.{key} is not a PLET/RUSLE option")
            if load_generation[key] is not None and type(load_generation[key]) is not bool:
                raise ValueError(f"load_generation.{key} must be boolean")

    validate_scalar_in_domain(
        ci_get(cfg, CFG_BMP_FAIL_RATE), FRACTION_DOMAIN, CFG_BMP_FAIL_RATE
    )
    validate_scalar_in_domain(
        ci_get(cfg, CFG_BMP_FAIL_REDUCTION), FRACTION_DOMAIN, CFG_BMP_FAIL_REDUCTION
    )
