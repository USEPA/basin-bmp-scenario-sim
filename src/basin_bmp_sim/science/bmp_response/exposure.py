"""Optional conditional exposure of annual loads to a physical BMP design."""
from __future__ import annotations

from dataclasses import dataclass
from math import nextafter

from basin_bmp_sim.common.random_streams import scoped_rng
from basin_bmp_sim.common.validation import fields, finite, integer, list_value, text
from basin_bmp_sim.domain.parcel_graph import iter_full_upstream_by_distance
from basin_bmp_sim.domain.practices import design_family
from basin_bmp_sim.science.pollutants import normalize_pollutant_label


@dataclass(frozen=True)
class _Mixture:
    """Probability of no exposure and beta shapes for the positive fraction."""

    zero_probability: float
    alpha: float
    beta: float


def _fraction(value, label):
    """Validate a fixed fraction or a mixture of zero and a beta distribution.

    Parameters
    ----------
    value : number or dict
        Fixed fraction or distribution parameters.
    label : str
        Rule identity for input errors.

    Returns
    -------
    float or _Mixture
        Immutable fraction specification.
    """
    if not isinstance(value, dict):
        fraction = finite(value, label)
        if not 0 <= fraction <= 1:
            raise ValueError(f"{label} must be in [0, 1]")
        return fraction
    fields(value, {"zero_probability", "mean_when_positive", "concentration"}, set(), label)
    zero = finite(value["zero_probability"], f"{label}.zero_probability")
    mean = finite(value["mean_when_positive"], f"{label}.mean_when_positive")
    concentration = finite(value["concentration"], f"{label}.concentration")
    if not 0 <= zero <= 1:
        raise ValueError(f"{label}.zero_probability must be in [0, 1]")
    if not 0 < mean < 1:
        raise ValueError(f"{label}.mean_when_positive must be strictly between 0 and 1")
    alpha, beta = mean * concentration, (1 - mean) * concentration
    if min(alpha, beta) <= 0:
        raise ValueError(f"{label}.concentration must give two positive beta shapes")
    return _Mixture(zero, alpha, beta)


def _rules(cfg):
    """Index exposure rules by practice, pollutant, pathway and parcel pair.

    Parameters
    ----------
    cfg : mapping
        Normalized formulation configuration.

    Returns
    -------
    dict
        The exposure basis and fraction specification for each selector.
    """
    rules = {}
    if "bmp_exposure" not in cfg:
        return rules
    feedlots = cfg.get("feedlot_bmp_cps") or ()
    if not isinstance(feedlots, (list, tuple, set, frozenset)):
        raise ValueError("feedlot_bmp_cps must be a sequence of practice codes")
    required = {"cps", "pollutant", "pathway", "efficiency_basis", "fraction"}
    for index, row in enumerate(list_value(cfg["bmp_exposure"], "bmp_exposure", nonempty=True)):
        label = f"bmp_exposure[{index}]"
        fields(row, required, {"source_pid", "host_pid"}, label)
        cps = integer(row["cps"], f"{label}.cps", low=1)
        pollutant = normalize_pollutant_label(text(row["pollutant"], f"{label}.pollutant"))
        pathway = text(row["pathway"], f"{label}.pathway")
        pathway = " ".join(pathway.lower().replace("_", " ").split())
        if not pathway:
            raise ValueError(f"{label}.pathway must be nonempty")
        if cps in feedlots or str(cps) in feedlots:
            raise ValueError(f"{label}: direct feedlot practices do not support bmp_exposure")
        family = design_family(cps)
        basis = "susceptible" if family == "infield" else "contact"
        expected = "conditional_on_susceptible_mass" if basis == "susceptible" else "conditional_on_contact"
        if row["efficiency_basis"] != expected:
            raise ValueError(f"{label}: CPS {cps} requires efficiency_basis={expected}")
        source, host = (
            (str(row[k]) if type(row[k]) is int else text(row[k], f"{label}.{k}")) if k in row else None
            for k in ("source_pid", "host_pid")
        )
        if family != "wetland":
            if source and host and source != host:
                raise ValueError(f"{label}: source_pid and host_pid must match for a local practice")
            source = host = source or host
        key = (cps, pollutant, pathway, source, host)
        if key in rules:
            raise ValueError(f"{label}: duplicate exposure rule for {key}")
        rules[key] = (basis, _fraction(row["fraction"], f"{label}.fraction"))
    return rules


def validate_exposure_config(cfg):
    """Reject invalid exposure syntax and incompatible coefficient bases.

    Parameters
    ----------
    cfg : mapping
        Normalized annual configuration before parcel data are loaded.
    """
    _rules(cfg)


def _validate_routes(rules, inputs):
    """Verify domain membership, wetland connectivity and unique rule precedence.

    Parameters
    ----------
    rules : dict
        Parsed exposure rules.
    inputs : PreparedAnnualInputs
        Full hydrologic domain and modeled response dimensions.
    """
    by_host = {}
    for cps, pollutant, pathway, source, host in rules:
        if cps in inputs.feedlot_bmp_cps:
            raise ValueError(f"bmp_exposure cannot target direct feedlot CPS {cps}")
        if cps not in inputs.bmp_cps or pollutant not in inputs.pollutants or pathway not in inputs.pathway_names:
            raise ValueError(f"bmp_exposure: unknown CPS, pollutant or pathway {(cps, pollutant, pathway)}")
        for pid in (source, host):
            if pid is not None and pid not in inputs.pid_to_index:
                raise ValueError(f"bmp_exposure: unknown parcel ID {pid!r}")
        if design_family(cps) == "wetland" and host is not None:
            by_host.setdefault(host, []).append((cps, pollutant, pathway, source))

    for host, selectors in by_host.items():
        sources = {host}
        sources.update(inputs.parcel_ids[i] for i in iter_full_upstream_by_distance(
            inputs.pid_to_index[host], inputs.parcel_up_idxs, inputs.parcel_ids))
        for cps, pollutant, pathway, source in selectors:
            if source is not None and source not in sources:
                raise ValueError(f"bmp_exposure: {source!r} does not drain to wetland host {host!r}")
            if source is None:
                # A fully specified pair takes precedence over either single-ID selector.
                for pid in sources:
                    if ((cps, pollutant, pathway, pid, None) in rules
                            and (cps, pollutant, pathway, pid, host) not in rules):
                        raise ValueError(f"bmp_exposure: ambiguous source and host rules for {pid!r}, {host!r}")


def prepare_exposure(cfg, inputs, seed):
    """Build a deterministic per-route lookup without consuming a model random draw.

    Parameters
    ----------
    cfg : mapping
        Annual formulation with optional bmp_exposure rules.
    inputs : PreparedAnnualInputs
        Validated practice codes, routes, pollutants and pathways.
    seed : int
        Persistent landscape seed or the scientific seed of this evaluation.

    Returns
    -------
    callable or None
        Lookup for the active rules, or None when exposure is disabled.
    """
    rules = _rules(cfg)
    if not rules:
        return None
    integer(seed, "bmp_exposure seed", high=2**64 - 1)
    _validate_routes(rules, inputs)

    def resolve(*, source_pid, host_pid, cps, pollutant, pathway):
        """Resolve one contribution using the most specific matching rule.

        Parameters
        ----------
        source_pid : str
            Originating parcel ID.
        host_pid : str
            Installation parcel ID.
        cps : int
            Practice code.
        pollutant : str
            Constituent of the incoming mass.
        pathway : str
            Original transport pathway.

        Returns
        -------
        tuple or None
            Exposure basis and fraction, or None to preserve the existing net response.
        """
        for source, host in ((source_pid, host_pid), (source_pid, None), (None, host_pid), (None, None)):
            rule = rules.get((cps, pollutant, pathway, source, host))
            if rule is not None:
                break
        else:
            return None
        basis, fraction = rule
        if isinstance(fraction, float):
            return basis, fraction

        # Interceptors share the hydraulic conditions of a route. Susceptibility
        # depends on the management action and constituent as well.
        keys = ("annual-bmp-exposure-v1", basis, source_pid, host_pid, pathway)
        if basis == "susceptible":
            keys += (cps, pollutant)
        if scoped_rng(seed, "bmp", *keys, "zero").random() < fraction.zero_probability:
            return basis, 0.0
        value = scoped_rng(seed, "bmp", *keys, "positive").beta(fraction.alpha, fraction.beta)
        # Preserve the distinction between exact disconnection and beta tail
        # values rounded to an endpoint in double precision.
        return basis, min(max(finite(value, "bmp_exposure draw"), nextafter(0., 1.)), nextafter(1., 0.))

    return resolve
