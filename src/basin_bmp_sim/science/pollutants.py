"""Pollutant labels and aliases accepted by the bundled annual models."""

POLLUTANT_CANONICAL = ("TN", "TP", "TSS")
POLLUTANT_ALIAS_MAP = {
    "tn": "TN",
    "tp": "TP",
    "tss": "TSS",
    "nitrogen": "TN",
    "phosphorus": "TP",
    "sediment": "TSS",
}


def normalize_pollutant_label(label: str) -> str:
    """Normalize a pollutant label to a canonical form.

    Parameters
    ----------
    label : str
        Arbitrary label (e.g., 'tp', 'TP', 'phosphorus').

    Returns
    -------
    str
        Canonical label recognized by the model ('TN', 'TP', 'TSS').

    Raises
    ------
    ValueError
        If the label cannot be mapped to a known canonical name.
    """
    canonical = POLLUTANT_ALIAS_MAP.get(str(label).strip().lower())
    if canonical is None:
        raise ValueError(f"Unknown pollutant label: {label}")
    return canonical
