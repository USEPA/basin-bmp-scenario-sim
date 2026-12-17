"""Precision depends on independent repeats, including within-repeat covariance."""

import pytest

from basin_bmp_sim.analysis.replications import summarize_replications


PAIR = [{'left': 'A', 'right': 'B'}]


def _summary(value, repeats=1):
    """Make one ordinary or nested streaming summary with a known mean.

    Parameters
    ----------
    value : float
        Mean of the scientific response for this strategy and replication.
    repeats : int
        Conditional observations per inventory in a one-parameter-set design.

    Returns
    -------
    dict
        Relevant native summary fields for two physical inventories.
    """
    n = 2 * repeats
    cell = {'n': n, 'mean': value}
    result = {'n_evaluations': n, 'n_inventories': 2, 'metrics_schema': [
        {'name': 'export', 'unit': 'kg', 'location_ids': ['outlet'],
         'spatial_support': 'basin', 'temporal_support': 'year'}]}
    if repeats > 1:
        result['decisions_by_parameter_set'] = {'1': {'n_evaluations': n}}
        cell = {'pooled': cell, 'by_parameter_set': {'1': cell.copy()}}
    result['metrics'] = {'export': {'outlet': {'scenario': cell}}}
    return result


@pytest.mark.parametrize('repeats', [1, 50])
def test_precision_uses_only_paired_replication_means(repeats):
    """Copying observations within a replication cannot improve precision.

    Parameters
    ----------
    repeats : int
        Number of copies of each observation.
    """
    groups = ({'A': _summary(a, repeats), 'B': _summary(b, repeats)}
              for a, b in [(10, 8), (100, 96)])
    report = summarize_replications(groups, PAIR)
    assert report['n_evaluations'] == 8 * repeats
    assert report['n_replications'] == 2
    assert report['contrast'] == 'left_minus_right'
    a, b, difference = report['estimates']
    assert a['right'] is None and a['mcse'] == pytest.approx(45)
    assert b['right'] is None and b['mcse'] == pytest.approx(44)
    assert difference == dict(left='A', right='B', metric='export', location='outlet',
                              quantity='scenario', unit='kg', replication_means=[2, 4],
                              mean=3, sample_sd=pytest.approx(2**0.5), mcse=pytest.approx(1))


def test_single_replication_has_no_precision_estimate():
    """A large experiment alone cannot estimate between-replication variation."""
    row, = summarize_replications([{'A': _summary(2, 100)}], [])['estimates']
    assert row['mean'] == 2 and row['sample_sd'] is None and row['mcse'] is None


def test_reject_missing_or_unequal_replications():
    """Withhold estimates when strategies, units or sampling dimensions differ."""
    group = {'A': _summary(1), 'B': _summary(3)}
    changed = _summary(3)
    changed['metrics_schema'][0]['unit'] = 'lb'
    for groups in ([], [{}], [group, {'A': _summary(1)}], [{'A': _summary(1)}],
                   [group, dict(group, B=changed)], [dict(group, B=_summary(2, 2))],
                   [group, {'A': _summary(1, 2), 'B': _summary(3, 2)}]):
        with pytest.raises(ValueError):
            summarize_replications(groups, PAIR)


def test_reject_incomplete_or_nonfinite_metrics():
    """Every declared coordinate must have a finite mean from every evaluation."""
    missing = _summary(1)
    del missing['metrics']['export']['outlet']['scenario']
    incomplete = _summary(1, 2)
    incomplete['metrics']['export']['outlet']['scenario']['by_parameter_set']['1']['n'] -= 1
    truncated = _summary(1)
    truncated['metrics']['export']['outlet']['scenario']['n'] -= 1
    for invalid in (missing, incomplete, truncated, _summary(float('nan')), _summary(float('inf'))):
        with pytest.raises(ValueError):
            summarize_replications([{'A': invalid}], [])
