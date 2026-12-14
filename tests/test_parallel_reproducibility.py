"""Annual scientific replicates reproduce across workers and diagnostic requests."""
from copy import deepcopy

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import pytest

from annual_input_fixtures import evaluate_loaded
from model_test_cases import make_plet_rusle_case, make_statistical_case


@pytest.mark.parametrize('builder', [make_statistical_case, make_plet_rusle_case], ids=['statistical', 'plet'])
def test_annual_replicates_repeat_and_match_parallel_workers(builder):
    """The same scientific seeds reproduce all metrics, tables and sequence states.

    Parameters
    ----------
    builder : callable
        Scientific test-domain builder for the selected formulation.
    """
    cfg, data = builder()
    seeds = (202501, 202502)
    serial = [evaluate_loaded(cfg, data, seed, codes=data['cps']) for seed in seeds]
    assert [evaluate_loaded(cfg, data, seed, codes=data['cps']) for seed in seeds] == serial
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(evaluate_loaded, deepcopy(cfg), data, seed, codes=data['cps'])
                   for seed in seeds]
        parallel = [future.result() for future in futures]
    assert parallel == serial
    for values, impacts, diagnostics in serial:
        assert len(diagnostics['sequence']) == len(data['cps']) == len(impacts)
        assert all(diagnostics['sequence'][-1]['scenario'][metric][location] == value['scenario']
                   for metric, locations in values.items() for location, value in locations.items())
