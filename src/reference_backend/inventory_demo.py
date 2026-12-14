"""Illustrative independent inventory evaluator; not an environmental model.

No framework imports. The toy equations illustrate non-pollutant metrics,
paired baseline/scenario predictions, and optional parameter perturbation.
"""
from __future__ import annotations

import math


def create_evaluator(parameters, input_files):
    """Return a toy recharge/treated-area evaluator with fixed parcel supports.

    For overlapping treatments use the maximum fraction as a proxy (not union
    area). Recharge increments are illustrative, not empirically validated.

    Parameters
    ----------
    parameters : dict
        Scientific parameter values supplied to the evaluator factory.
    input_files : dict
        Declared scientific asset paths resolved by the framework; this
        demonstration accepts none.

    Returns
    -------
    callable
        Prepared toy evaluator exposing matching metric declarations and
        optional attribution.
    """
    if input_files:
        raise ValueError("The illustrative evaluator uses only inline parameters")
    if set(parameters) - {"parcel_area_ha", "baseline_recharge_mm", "increment_mm", "increment_sd_mm"}:
        raise ValueError("Unknown illustrative evaluator parameter")
    areas = {str(pid): float(area) for pid, area in parameters["parcel_area_ha"].items()}
    baseline = float(parameters["baseline_recharge_mm"])
    increment = float(parameters["increment_mm"])
    sd = float(parameters.get("increment_sd_mm", 0))
    if (not areas or any(not math.isfinite(a) or a <= 0 for a in areas.values())
            or any(not math.isfinite(v) or v < 0 for v in (baseline, increment, sd))):
        raise ValueError("Illustrative parameters must be finite and nonnegative; parcel areas positive")

    def calculate(inventory, rng, attributed=False):
        """Calculate recharge and treated-area responses with optional BMP attribution.

        Parameters
        ----------
        inventory : dict
            Physical inventory with treatment fractions keyed by the configured
            parcel IDs.
        rng : numpy.random.Generator
            Framework-owned stream used for the conditional recharge-increment
            draw.
        attributed : bool
            Whether to return ordered per-BMP impacts in addition to aggregate
            metric values.

        Returns
        -------
        dict or tuple
            Metric values, optionally paired with the ordered attribution
            records.
        """
        fractions = dict.fromkeys(areas, 0.0)
        impacts = []
        draw = max(0.0, float(rng.normal(increment, sd))) if sd else increment
        for placement in inventory["placements"]:
            if placement["pid"] not in areas:
                raise ValueError("Unknown illustrative host parcel")
            before = sum(areas[pid] * f for pid, f in fractions.items()) if attributed else 0.
            for treatment in placement["design"]["treated"]:
                pid = treatment["pid"]
                if pid not in areas:
                    raise ValueError("Unknown illustrative treated parcel")
                fractions[pid] = max(fractions[pid], treatment["fraction"])
            if attributed:
                after = sum(areas[pid] * f for pid, f in fractions.items())
                impacts.append({"placement_id": placement["placement_id"], "changes": {"recharge_volume": {"basin": 10 * draw * (after - before)}}})
        treated_area = {pid: areas[pid] * fractions[pid] for pid in areas}
        # 1 mm across 1 ha = 10 m³.
        baseline_volume = 10 * baseline * sum(areas.values())
        values = {"recharge_volume": {"basin": {"baseline": baseline_volume,
                                               "scenario": baseline_volume + 10 * draw * sum(treated_area.values())}},
                "treated_area_proxy": {pid: {"scenario": area} for pid, area in treated_area.items()}}

        return (values, impacts) if attributed else values

    def evaluate(inventory, rng):
        """Evaluate the fixed inventory with the configured recharge proxy.

        Parameters
        ----------
        inventory : dict
            Physical inventory with treatment fractions keyed by the configured
            parcel IDs.
        rng : numpy.random.Generator
            Framework-owned stream used for the conditional recharge-increment
            draw.

        Returns
        -------
        dict
            Declared recharge-volume and treated-area metric values.
        """
        return calculate(inventory, rng)

    def evaluate_with_impacts(inventory, rng):
        """Evaluate recharge and return reconciled per-placement contributions.

        Parameters
        ----------
        inventory : dict
            Physical inventory with treatment fractions keyed by the configured
            parcel IDs.
        rng : numpy.random.Generator
            Framework-owned stream used for the conditional recharge-increment
            draw.

        Returns
        -------
        tuple
            Metric values and ordered, reconciled signed BMP contributions.
        """
        return calculate(inventory, rng, attributed=True)

    evaluate.evaluate_with_impacts = evaluate_with_impacts
    evaluate.metric_specs = [
        {"name": "recharge_volume", "unit": "m3", "spatial_support": "study_area",
         "location_ids": ["basin"], "temporal_support": "illustrative year", "paired_baseline": True},
        {"name": "treated_area_proxy", "unit": "ha", "spatial_support": "parcel",
         "location_ids": list(areas), "temporal_support": "implementation snapshot"},
    ]
    return evaluate
