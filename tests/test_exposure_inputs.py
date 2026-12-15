"""Exposure coefficient bases, source targeting and stable stochastic draws."""
from types import SimpleNamespace

import numpy as np
import pytest

from annual_case_fixtures import _case
from annual_input_fixtures import evaluate_payload, fixed_inventory

from basin_bmp_sim.science.bmp_response.exposure import prepare_exposure, validate_exposure_config


INPUTS = SimpleNamespace(
    bmp_cps=(340, 412, 656, 313), feedlot_bmp_cps={313}, pollutants=("TN", "TP"),
    pathway_names=("surface", "subsurface"), parcel_ids=("A", "B", "C", "1"),
    pid_to_index={"A": 0, "B": 1, "C": 2, "1": 3}, parcel_up_idxs=((), (0,), (1,), ()),
)
RULE = dict(cps=656, pollutant="TN", pathway="surface", efficiency_basis="conditional_on_contact",
            fraction=0.2)
ROUTE = dict(cps=656, pollutant="TN", pathway="surface", source_pid="A", host_pid="C")
MIX = dict(zero_probability=0.2, mean_when_positive=0.6, concentration=12)


def test_omission_and_wetland_specificity():
    """Select the actual wetland source and host pair before single-ID and general rules."""
    assert prepare_exposure({}, INPUTS, 0) is None
    rules = [
        RULE,
        dict(RULE, source_pid="A", fraction=0),
        dict(RULE, host_pid="C", fraction=1),
        dict(RULE, **ROUTE, fraction=0.75),
    ]
    for order in (rules, rules[::-1]):
        resolve = prepare_exposure({"bmp_exposure": order}, INPUTS, 10)
        assert resolve(**ROUTE) == ("contact", 0.75)
        assert resolve(**dict(ROUTE, host_pid="B")) == ("contact", 0)
        assert resolve(**dict(ROUTE, source_pid="B")) == ("contact", 1)
        assert resolve(**dict(ROUTE, source_pid="B", host_pid="B")) == ("contact", 0.2)
        assert resolve(**dict(ROUTE, pathway="subsurface")) is None
        assert resolve(**dict(ROUTE, pollutant="TP")) is None
    with pytest.raises(ValueError, match="ambiguous"):
        prepare_exposure({"bmp_exposure": rules[:-1]}, INPUTS, 10)


def test_susceptibility_is_local_and_distinct_from_contact():
    """Parcel selectors for full-host practices are equivalent after normalization."""
    local = dict(RULE, cps=340, source_pid=1, efficiency_basis="conditional_on_susceptible_mass")
    alias = dict(RULE, cps=340, host_pid="1", efficiency_basis="conditional_on_susceptible_mass")
    resolve = prepare_exposure({"bmp_exposure": [local]}, INPUTS, 10)
    assert resolve(**dict(ROUTE, cps=340, source_pid="1", host_pid="1")) == ("susceptible", 0.2)
    assert resolve(**dict(ROUTE, cps=340, source_pid="A", host_pid="A")) is None
    with pytest.raises(ValueError, match="duplicate"):
        validate_exposure_config({"bmp_exposure": [local, alias]})


@pytest.mark.parametrize("bad", [
    False, "0", None, float("nan"), float("inf"), -0.1, 1.1, {}, {"mean": 0.2},
    dict(MIX, zero_probability=1.1), dict(MIX, mean_when_positive=0),
    dict(MIX, mean_when_positive=1), dict(MIX, concentration=-1),
    dict(MIX, concentration=0), dict(MIX, concentration=float("inf")),
    dict(MIX, concentration=True), dict(MIX, failure_probability=0.2),
])
def test_invalid_exposure_fractions(bad):
    """Reject physically invalid parameters and failure terms in exposure.

    Parameters
    ----------
    bad : object
        Invalid fraction setting.
    """
    with pytest.raises(ValueError, match="fraction"):
        validate_exposure_config({"bmp_exposure": [dict(RULE, fraction=bad)]})


@pytest.mark.parametrize("rules", [
    [], None, {}, [RULE, dict(RULE, pathway="Surface", pollutant="nitrogen")],
    [dict(RULE, cps=False)], [dict(RULE, source_pid=True)], [dict(RULE, host_pid=" B")],
    [dict(RULE, source_pid="B", host_pid="A")], [dict(RULE, host_pid="unknown")],
    [dict(RULE, cps=412, source_pid="A", host_pid="C")],
    [dict(RULE, cps=340)], [dict(RULE, cps=393)], [dict(RULE, pollutant="TSS")],
    [dict(RULE, pathway="deep")], [dict(RULE, efficiency_basis="net")],
    [dict(RULE, cps=313, efficiency_basis="conditional_on_susceptible_mass")],
    [{k: v for k, v in RULE.items() if k != "efficiency_basis"}],
])
def test_unknown_or_incompatible_routes(rules):
    """Reject ambiguous selectors, impossible connections and unsuitable coefficients.

    Parameters
    ----------
    rules : object
        Invalid selection or coefficient declarations.
    """
    with pytest.raises(ValueError):
        prepare_exposure({"bmp_exposure": rules}, INPUTS, 1)


def test_connection_sampling_is_persistent_and_scoped():
    """A hydraulic route shares draws across constituents independently of iteration order."""
    rules = [dict(RULE, pollutant=name, fraction=dict(MIX, zero_probability=0)) for name in ("TN", "TP")]
    resolve = prepare_exposure({"bmp_exposure": rules}, INPUTS, 0)
    first = resolve(**ROUTE)
    assert first[0] == "contact" and 0 < first[1] < 1
    assert resolve(**dict(ROUTE, source_pid="B")) != first
    assert resolve(**dict(ROUTE, host_pid="B")) != first
    assert resolve(**dict(ROUTE, pollutant="TP")) == first
    assert resolve(**ROUTE) == first
    assert prepare_exposure({"bmp_exposure": rules[::-1]}, INPUTS, 0)(**ROUTE) == first
    assert prepare_exposure({"bmp_exposure": rules}, INPUTS, 1)(**ROUTE) != first
    disconnected = dict(RULE, fraction=dict(MIX, zero_probability=1))
    assert prepare_exposure({"bmp_exposure": [disconnected]}, INPUTS, 0)(**ROUTE) == ("contact", 0.)


def test_mixture_moments_and_disconnection():
    """Independent landscape seeds recover the specified zero mass and conditional moments."""
    cfg = {"bmp_exposure": [dict(RULE, fraction=MIX)]}
    draws = np.array([prepare_exposure(cfg, INPUTS, seed)(**ROUTE)[1] for seed in range(4096)])
    positive = draws[draws > 0]
    assert np.mean(draws == 0) == pytest.approx(0.2, abs=0.03)
    assert positive.mean() == pytest.approx(0.6, abs=0.01)
    assert positive.var() == pytest.approx(0.6 * 0.4 / 13, abs=0.002)
    assert draws.mean() == pytest.approx(0.48, abs=0.02)


@pytest.mark.parametrize("case", ["mixed_plet", "statistical_multi"])
@pytest.mark.parametrize("code", [340, 412, 656])
def test_exposure_and_establishment_applied_once(case, code):
    """Scale only the selected route by separate exposure and performance fractions.

    Parameters
    ----------
    case : str
        Annual formulation with surface-only TN removal and unit delivery.
    code : int
        A local management change, grassed practice or wetland.
    """
    payload, cfg, seed = _case(case)
    inventory = fixed_inventory(payload, codes=[code])
    cfg.update(bmp_fail_rate=0., landscape_seed=0)
    original = evaluate_payload(payload, cfg, seed=seed, inventory=inventory)[0]
    before = original["TN_export"]["O1"]
    removal = before["baseline"] - before["scenario"]
    assert removal > 0
    basis = "conditional_on_susceptible_mass" if code == 340 else "conditional_on_contact"
    for fraction in (1., 0., 0.25):
        cfg["bmp_exposure"] = [dict(RULE, cps=code, efficiency_basis=basis, fraction=fraction)]
        for failure in (0., 1.):
            cfg["bmp_fail_rate"] = failure
            values = evaluate_payload(payload, cfg, seed=seed, inventory=inventory)[0]
            pair = values["TN_export"]["O1"]
            assert pair["baseline"] == before["baseline"]
            expected = removal * fraction * (1 - failure * (1 - cfg["bmp_fail_reduction"]))
            assert pair["baseline"] - pair["scenario"] == pytest.approx(expected, abs=1e-9)
            if failure == 0:
                assert values["TP_export"] == original["TP_export"]
                assert values["TSS_export"] == original["TSS_export"]
