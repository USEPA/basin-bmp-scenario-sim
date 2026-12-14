"""Physical identifiers and order-independent fingerprints of prepared parcel landscapes."""
from hashlib import sha256
import json

from basin_bmp_sim.common.validation import text


def normalize_landscape_id(value, label="parcel pid") -> str:
    """Preserve textual identifiers, including leading zeros, and stringify integer IDs.

    Parameters
    ----------
    value : str or int
        Physical-domain identifier; a string is validated as text and a Python
        integer becomes its decimal representation.
    label : str
        Input/table label included in validation errors and diagnostics.

    Returns
    -------
    str
        Validated textual identifier, preserving leading zeros, or the decimal
        string for a Python integer identifier.
    """
    return str(value) if type(value) is int else text(value, label)


def landscape_fingerprint(ids, areas, perimeters, downstream):
    """Hash exact normalized numeric dimensions and downstream IDs, not raw geometry.

    Parameters
    ----------
    ids : sequence of str
        Parcel identifiers in the order used by the corresponding arrays.
    areas : sequence of float
        Parcel areas in hectares, aligned with parcel identifiers.
    perimeters : sequence of float
        Parcel perimeters in meters, aligned with parcel identifiers.
    downstream : mapping of str to str or None
        Immediate downstream parcel ID for each parcel, with ``None`` for a
        terminal parcel.

    Returns
    -------
    str
        SHA-256 hex digest of sorted canonical IDs, exact binary floating-point
        area/perimeter values, and immediate downstream links.
    """
    rows = sorted((str(pid), float(area).hex(), float(perim).hex(), downstream[str(pid)])
                  for pid, area, perim in zip(ids, areas, perimeters))
    return sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def fingerprint_upstream(ids, areas, perimeters, upstream):
    """Fingerprint a physical landscape represented by upstream adjacency.

    Parameters
    ----------
    ids : sequence of str
        Parcel identifiers in the order used by the corresponding arrays.
    areas : sequence of float
        Parcel areas in hectares, aligned with parcel identifiers.
    perimeters : sequence of float
        Parcel perimeters in meters, aligned with parcel identifiers.
    upstream : sequence of sequence of int
        Immediate upstream parcel indices for each parcel in model order.

    Returns
    -------
    str
        SHA-256 landscape identity equivalent to the downstream representation,
        derived from the supplied immediate-upstream adjacency.
    """
    downstream = dict.fromkeys(map(str, ids))
    for i, sources in enumerate(upstream):
        for source in sources:
            downstream[str(ids[source])] = str(ids[i])
    return landscape_fingerprint(ids, areas, perimeters, downstream)
