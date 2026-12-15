"""Parcel-specific allocation of aggregate statistical pollutant loads."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from basin_bmp_sim.common.random_streams import scoped_rng
from basin_bmp_sim.common.validation import fields, finite, text
from basin_bmp_sim.science.annual.parameters import PATHWAY_VALUES, aggregate_pathway_fractions
from basin_bmp_sim.science.pollutants import normalize_pollutant_label


@dataclass(frozen=True)
class PathwayUncertainty:
    """Optional beta concentrations and fixed parcel splits for one pollutant."""

    surface_concentration: float | None
    shallow_given_subsurface_concentration: float | None
    by_pid: dict[str, dict[str, float]]


def _split(surface, shallow_given_subsurface):
    """Partition mass using two conditional fractions.

    Parameters
    ----------
    surface, shallow_given_subsurface : float
        Surface fraction of all mass and shallow fraction of subsurface mass.

    Returns
    -------
    dict
        Fractions of the same aggregate load, keyed by pathway.
    """
    subsurface = 1.0 - surface
    shallow = subsurface * shallow_given_subsurface
    return {"surface": surface, "shallow subsurface": shallow, "deep subsurface": subsurface - shallow}


def validate_pathway_uncertainty(cfg, inputs=None) -> dict[str, PathwayUncertainty]:
    """Validate optional pathway variation and resolve fixed parcel overrides.

    Parameters
    ----------
    cfg : mapping
        Annual formulation configuration with normalized top-level keys.
    inputs : PreparedAnnualInputs, optional
        Resolved domain, aggregate rates and control fractions. When available,
        also check that each override refers to a modeled parcel and pollutant.

    Returns
    -------
    dict
        Settings by canonical pollutant, empty when no variation was requested.
    """
    key = "pathway_uncertainty"
    if key not in cfg:
        return {}
    raw = cfg[key]
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{key} must be a nonempty pollutant mapping")
    mode = str((cfg.get("load_generation") or {}).get("mode", "statistical")).strip().lower()
    if mode != "statistical" or (inputs is not None and inputs.load_generation_mode != "statistical"):
        raise ValueError(f"{key} requires statistical load generation")
    if inputs is not None:
        if not inputs.pollutant_load_rate_is_aggregate:
            raise ValueError(f"{key} requires aggregate load rates")
        if len(inputs.pathway_names) != 3 or set(inputs.pathway_names) != set(PATHWAY_VALUES):
            raise ValueError(f"{key} requires surface, shallow subsurface and deep subsurface pathways")

    result = {}
    concentrations = ("surface_concentration", "shallow_given_subsurface_concentration")
    for name, row in raw.items():
        pollutant = normalize_pollutant_label(name)
        label = f"{key}.{pollutant}"
        if pollutant in result:
            raise ValueError(f"Duplicate pollutant in {label}")
        if inputs is not None:
            if pollutant not in inputs.pollutants:
                raise ValueError(f"{label} is not a configured pollutant")
            base = aggregate_pathway_fractions(inputs, inputs.pollutants.index(pollutant))
            if (set(base) != set(PATHWAY_VALUES) or any(not 0 <= v <= 1 for v in base.values())
                    or abs(sum(base.values()) - 1.0) > 1e-9):
                raise ValueError(f"{label} requires valid control fractions summing to one")
        fields(row, set(), {*concentrations, "by_pid"}, label)
        if not row:
            raise ValueError(f"{label} requires a concentration or by_pid overrides")
        shapes = {k: finite(row[k], f"{label}.{k}") if k in row else None for k in concentrations}
        for param, value in shapes.items():
            if value is not None and value <= 0:
                raise ValueError(f"{label}.{param} must be positive")

        if inputs is not None:
            sub = base["shallow subsurface"] + base["deep subsurface"]
            means = (base["surface"], base["shallow subsurface"] / sub if sub else 0.)
            for param, mean in zip(concentrations, means):
                k = shapes[param]
                if k is not None and 0 < mean < 1 and min(mean * k, (1. - mean) * k) <= 0:
                    raise ValueError(f"{label}.{param} must give two positive beta shapes")

        overrides = {}
        raw_ids = row.get("by_pid", {})
        if "by_pid" in row and (not isinstance(raw_ids, dict) or not raw_ids):
            raise ValueError(f"{label}.by_pid must be a nonempty mapping")
        for raw_pid, spec in raw_ids.items():
            pid = str(raw_pid) if type(raw_pid) is int else text(raw_pid, f"{label}.by_pid")
            location = f"{label}.by_pid[{pid}]"
            if pid in overrides:
                raise ValueError(f"Duplicate parcel in {location}")
            fields(spec, {"surface", "shallow_given_subsurface"}, set(), location)
            surface = finite(spec["surface"], location)
            shallow = finite(spec["shallow_given_subsurface"], location)
            if not 0 <= surface <= 1 or not 0 <= shallow <= 1:
                raise ValueError(f"{location} fractions must be in [0, 1]")
            split = _split(surface, shallow)
            if inputs is not None:
                if pid not in inputs.pid_to_index:
                    raise ValueError(f"Unknown parcel in {location}")
                if any(value and base[path] == 0 for path, value in split.items()):
                    raise ValueError(f"{location} cannot activate a pathway with zero control share")
            overrides[pid] = split
        result[pollutant] = PathwayUncertainty(by_pid=overrides, **shapes)
    return result


def _draw_share(ctx, pid, pollutant, component, mean, concentration):
    """Draw a bounded share independently of the aggregate load stream.

    Parameters
    ----------
    ctx : AnnualScientificContext
        Current evaluation and optional shared landscape seed.
    pid, pollutant, component : str
        Stable parcel, constituent and conditional fraction identifiers.
    mean : float
        Control share in [0, 1].
    concentration : float or None
        Positive beta shape sum, or None for the fixed mean.

    Returns
    -------
    float
        Realized share, retaining exact boundary values.
    """
    if concentration is None or mean == 0 or mean == 1:
        return mean
    seed = getattr(ctx, "landscape_seed", None)
    rng = scoped_rng(ctx.scientific_seed if seed is None else seed, "realization",
                     "statistical-pathway-v1", pid, pollutant, component)
    share = float(rng.beta(mean * concentration, (1.0 - mean) * concentration))
    if not isfinite(share):
        raise ValueError(f"Invalid beta draw for {pollutant} {component} at parcel {pid}")
    return share


def parcel_fractions(ctx, settings, pid, pollutant, base):
    """Resolve fixed, observed or sampled pathway fractions for one parcel.

    Parameters
    ----------
    ctx : AnnualScientificContext
        Scientific context with reproducible seed identity.
    settings : dict
        Validated optional uncertainty settings keyed by pollutant.
    pid, pollutant : str
        Canonical parcel and pollutant identifiers.
    base : mapping
        Control pathway fractions for this pollutant.

    Returns
    -------
    mapping
        Fractions keyed by the original pathway names.
    """
    spec = settings.get(pollutant)
    if spec is None:
        return base
    if pid in spec.by_pid:
        return spec.by_pid[pid]
    if spec.surface_concentration is None and spec.shallow_given_subsurface_concentration is None:
        return base
    subsurface = base["shallow subsurface"] + base["deep subsurface"]
    if subsurface == 0:
        return base
    surface = _draw_share(ctx, pid, pollutant, "surface", base["surface"], spec.surface_concentration)
    shallow = _draw_share(ctx, pid, pollutant, "shallow_given_subsurface",
                          base["shallow subsurface"] / subsurface,
                          spec.shallow_given_subsurface_concentration)
    return _split(surface, shallow)
