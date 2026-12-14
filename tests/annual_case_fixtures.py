"""Prepared scientific cases covering PLET, statistical loads and manure recovery."""
from test_plet_end_to_end_regression import _shared_payload, _single_mass_afo_payload, _config


def _case(case: str):
    """Prepare a selected annual golden case and its reproducible seed.

    Parameters
    ----------
    case : str
        Parametrized combination of inputs and expectations.

    Returns
    -------
    tuple
        Fixture values in the order ``base``, ``cfg``, ``seed``.
    """
    cfg = _config()
    if case == "mixed_plet":
        base = _shared_payload()
        base["bmp_cps"] = [340, 412, 656]
        for cps in (412, 656):
            base["bmp_efficiency_stats"][cps] = base["bmp_efficiency_stats"][340]
        cfg["bmp_fail_rate"] = 0.4
        seed = 12345
    elif case == "afo_recovery":
        base = _single_mass_afo_payload(statistical=False)
        base["afo_inputs"]["management"][0]["collection_fraction"] = 0.5
        base["afo_inputs"]["feedlot_manure_effects"] = [
            {"afo_id": "demo", "cps": 340, "additional_collection_fraction": 0.5}
        ]
        seed = 1234
    elif case == "statistical_multi":
        base = _shared_payload()
        base.update(
            load_generation_mode="statistical",
            pollutant_load_rate_is_aggregate=True,
            pollutant_load_rate_pathway_fractions={"surface": 0.6, "subsurface": 0.4},
            pollutant_load_rate_stats=[[{"value": 12.5}, {"value": 3.8}, {"value": 60.0}]],
        )
        base["bmp_cps"] = [340, 412, 656]
        for cps in (412, 656):
            base["bmp_efficiency_stats"][cps] = base["bmp_efficiency_stats"][340]
        seed = 456
    else:
        raise AssertionError(case)
    return base, cfg, seed
