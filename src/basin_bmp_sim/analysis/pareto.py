"""Descriptive non-dominance for explicitly oriented numerical objectives."""
from basin_bmp_sim.common.validation import finite


def pareto_flags(rows):
    """All columns are minimized; equal objective vectors do not dominate.

    Parameters
    ----------
    rows : sequence of sequence of float
        Nonempty rectangular objective matrix; every column is minimized.

    Returns
    -------
    list of bool
        Whether each objective vector is nondominated by the other vectors.
    """
    rows = [tuple(finite(v, 'Pareto objective') for v in row) for row in rows]
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('Pareto objectives require a nonempty rectangular matrix')
    return [not any(all(b <= a for a, b in zip(row, other)) and
                    any(b < a for a, b in zip(row, other)) for other in rows)
            for row in rows]
