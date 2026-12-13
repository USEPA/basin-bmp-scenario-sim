"""Select recorded metric values and evaluate validated targets and objectives."""

from math import ulp


def metric_value(row, spec):
    """Read the selected quantity from a single evaluation record.

    Parameters
    ----------
    row : dict
        One verified scientific evaluation or strategy-summary record.
    spec : dict
        Validated metric/location selector with its target or favorable-
        direction settings.

    Returns
    -------
    float
        Selected scientific response in its declared units.
    """
    return row["values"][spec["metric"]][spec["location"]][spec["quantity"]]


def inclusive_threshold(value, operator, threshold):
    """Compare a scientific response with an inclusive target in its own units.

    Parameters
    ----------
    value : float
        Finite response or percentage computed from paired measurements.
    operator : str
        Validated inclusive operator, either ``<=`` or ``>=``.
    threshold : float
        Finite environmental target in the same units as the response.

    Returns
    -------
    bool
        Whether the target is met, allowing four binary64 units in the last
        place at the target for arithmetic roundoff. Zero is exact. Only
        threshold counts use this allowance, leaving reported values intact.
    """
    met = value <= threshold if operator == "<=" else value >= threshold
    if met or threshold == 0.:
        return met
    return abs(value - threshold) <= 4 * ulp(threshold)


def target_attained(value, spec):
    """Test the declared inclusive threshold for a selected metric value.

    Parameters
    ----------
    value : float
        Selected finite scientific response or online observation.
    spec : dict
        Validated metric/location selector with its target or favorable-
        direction settings.

    Returns
    -------
    bool
        Whether the response satisfies the inclusive configured threshold.
    """
    return inclusive_threshold(value, spec["operator"], spec["threshold"])


def signed_benefit(value, spec):
    """Orient a value so that larger values favor the objective's direction.

    Parameters
    ----------
    value : float
        Selected finite scientific response or online observation.
    spec : dict
        Validated metric/location selector with its target or favorable-
        direction settings.

    Returns
    -------
    float
        Response oriented so positive changes favor the configured
        direction.
    """
    return (1 if spec["direction"] == "increase" else -1) * value
