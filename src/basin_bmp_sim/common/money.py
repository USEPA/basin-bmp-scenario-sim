"""USD accounting shared by placement generation and decision analysis."""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP, localcontext
from typing import Iterable

from basin_bmp_sim.common.validation import finite


def usd_cents(value: float | Decimal) -> int:
    """Round an amount in dollars to integer cents, taking half cents up.

    Parameters
    ----------
    value : float or decimal.Decimal
        A finite dollar amount. Its decimal representation determines ties.

    Returns
    -------
    int
        The rounded amount in cents.
    """
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Nonfinite realized BMP cost")
        amount = value
    else:
        finite(value, "USD amount")
        amount = Decimal(str(value))
    with localcontext() as context:
        context.prec = len(amount.as_tuple().digits)
        return int(amount.scaleb(2).to_integral_value(rounding=ROUND_HALF_UP))


def cents_usd(cents: int) -> float:
    """Return dollars for a JSON record without silently dropping cents.

    Parameters
    ----------
    cents : int
        Integer amount after monetary rounding.

    Returns
    -------
    float
        Dollar amount that round-trips to the same cent count.

    Raises
    ------
    ValueError
        If the exchange format cannot represent this amount accurately.
    """
    try:
        value = cents / 100
    except OverflowError as exc:
        raise ValueError("Nonfinite realized BMP cost") from exc
    if usd_cents(value) != cents:
        raise ValueError("USD amount cannot be represented to cent precision")
    return value


def rounded_usd(value: float) -> float:
    """Normalize a monetary amount to the shared USD precision.

    Parameters
    ----------
    value : float
        Unrounded monetary amount in USD.

    Returns
    -------
    float
        Dollar amount rounded to cents.
    """
    return cents_usd(usd_cents(value))


def placement_cents(components: Iterable[tuple[float, float]]) -> int:
    """Extend all rates by their realized quantities and round the sum once.

    Parameters
    ----------
    components : iterable of tuple of float
        Pairs of sampled unit price and matching physical quantity.

    Returns
    -------
    int
        Total cost in cents for one placement.
    """
    with localcontext() as context:
        # Products of two binary64 inputs can have 34 decimal digits.
        context.prec = 50
        amount = sum((Decimal(str(price)) * Decimal(str(quantity))
                      for price, quantity in components), Decimal(0))
        return usd_cents(amount)


def inventory_cost_usd(inventory: dict) -> float | None:
    """Sum booked placement costs, including for older sub-cent inventories.

    Parameters
    ----------
    inventory : dict
        Physical inventory, or a summary with only the recorded total.

    Returns
    -------
    float or None
        Total after rounding each placement, or unknown if any cost is absent.
    """
    placements = inventory.get("placements")
    if placements is None or (placements and all("cost_usd" not in p for p in placements)):
        total = inventory.get("total_cost_usd")
        return None if total is None else rounded_usd(total)
    cents = 0
    for placement in placements:
        cost = placement.get("cost_usd")
        if cost is None:
            return None
        cents += usd_cents(cost)
    return cents_usd(cents)
