"""Resource-owning integration fixture importable in spawned workers."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4


METRICS = [{
    'name': 'response', 'unit': '1', 'spatial_support': 'study_area',
    'location_ids': ['basin'], 'temporal_support': 'evaluation',
    'paired_baseline': True,
}]


def metric_declarations(location_count=1):
    """Build metric declarations for the synthetic response locations.

    Parameters
    ----------
    location_count : int, optional
        Number of metric locations exposed by the evaluator fixture. Defaults to
        ``1``.

    Returns
    -------
    list
        Metric definitions with the requested response-location IDs.
    """
    locations = ['basin'] if location_count == 1 else [f'location-{i}' for i in range(location_count)]
    return [{**METRICS[0], 'location_ids': locations}]


class ResourceEvaluator:
    """Own a real file/work directory, with independent seeded calculations."""

    metric_specs = METRICS
    rng_policy = 'stream-lifecycle-fixture-v1'

    def __init__(self, parameters):
        """Open a private work directory, resource handle and lifecycle event log.

        Parameters
        ----------
        parameters : dict
            Scientific parameter values and fault-injection options for the evaluator
            fixture.
        """
        self.parameters = parameters
        markers = Path(parameters['marker_dir'])
        markers.mkdir(parents=True, exist_ok=True)
        self.record = markers / f'{os.getpid()}-{uuid4().hex}.jsonl'
        self.directory = TemporaryDirectory(prefix='model-', dir=markers)
        self.resource = Path(self.directory.name) / 'session.txt'
        self.handle = self.resource.open('w', encoding='utf-8')
        if 'location_count' in parameters:
            self.metric_specs = metric_declarations(parameters['location_count'])
        if parameters.get('invalid_metrics'):
            self.metric_specs = None
        self._record('open')

    def _record(self, event, **values):
        """Append a resource lifecycle event to the evaluator log.

        Parameters
        ----------
        event : object
            Event supplied by the fixture or patched caller.
        **values : dict
            Keyword options used to configure the synthetic input or patched call.
        """
        with self.record.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(event=event, resource=str(self.resource), **values)) + '\n')

    def __call__(self, inventory, rng):
        """Record one evaluation and apply configured waiting or failure behavior.

        Parameters
        ----------
        inventory : dict
            Physical BMP inventory supplied to the evaluator under test.
        rng : numpy.random.Generator
            Seeded random generator used for reproducible fixture calculations.

        Returns
        -------
        dict
            Fixture mapping containing ``response``.
        """
        realization_id = inventory['realization_id']
        self._record('evaluate', realization_id=realization_id)
        self.handle.write(f'{realization_id}\n')
        self.handle.flush()
        if realization_id == self.parameters.get('wait_for_release_at'):
            release = Path(self.parameters['marker_dir']) / 'release'
            deadline = time.monotonic() + 120
            while not release.exists():
                if time.monotonic() > deadline:
                    raise RuntimeError('fixture release timed out')
                time.sleep(0.01)
            self._record('released', realization_id=realization_id)
        if realization_id == self.parameters.get('die_at'):
            _exit_abruptly(self.parameters['marker_dir'])
        if realization_id == self.parameters.get('fail_at'):
            raise RuntimeError('fixture evaluation failed')
        value = inventory['bmp_count'] + self.parameters.get('offset', 0) + float(rng.random())
        return {'response': {location: {'baseline': 0, 'scenario': value}
                             for location in self.metric_specs[0]['location_ids']}}

    def close(self):
        """Release the resources owned by this evaluator fixture."""
        self.handle.close()
        self.directory.cleanup()
        self._record('close')
        if self.parameters.get('fail_close'):
            raise RuntimeError('fixture cleanup failed')


def create_evaluator(parameters, input_files):
    """Prepare the evaluator fixture with its scientific or failure options.

    Parameters
    ----------
    parameters : dict
        Scientific parameter values and fault-injection options for the evaluator
        fixture.
    input_files : dict
        Named scientific asset paths supplied through the evaluator contract.

    Returns
    -------
    ResourceEvaluator
        Result of the fixture call to ``ResourceEvaluator``.
    """
    markers = Path(parameters['marker_dir'])
    if parameters.get('fail_second_preparation') and list(markers.glob(f'{os.getpid()}-*.jsonl')):
        raise RuntimeError('fixture preparation failed')
    return ResourceEvaluator(parameters)


def run_stream_failure_case(paths):
    """Let the original stream error escape only after the executor releases its workers.

    Parameters
    ----------
    paths : sequence of path-like
        Strategy YAML, evaluation YAML and output directory, in that order.
    """
    import faulthandler
    from multiprocessing import active_children
    from basin_bmp_sim.execution.stream_inventory import stream_ensemble

    # Put the controller's thread stacks in its log if the fault or shutdown stalls.
    faulthandler.dump_traceback_later(15, repeat=True)
    try:
        stream_ensemble(*paths, workers=2, batch_size=2)
    finally:
        faulthandler.cancel_dump_traceback_later()
        live = [p.pid for p in active_children()]
        if live:
            raise AssertionError(f'Stream returned with live worker processes: {live}') from None


def _exit_abruptly(marker_dir):
    """Record the impending worker exit and terminate without cleanup.

    Parameters
    ----------
    marker_dir : str or pathlib.Path
        Directory receiving worker lifecycle markers and event logs.
    """
    (Path(marker_dir) / 'worker-exiting').touch()
    os._exit(17)


def exit_during_session_startup(index, args):
    """Abruptly fail before the pipe-transfer acknowledgement can be sent.

    Parameters
    ----------
    index : int
        Index selecting the fixture item or worker session.
    args : object
        Args supplied by the fixture or patched caller.

    Returns
    -------
    object
        Result of the fixture call to ``_run_worker_session``.
    """
    if index == 1:
        _exit_abruptly(args[1].parameters['marker_dir'])
    from basin_bmp_sim.execution.stream_workers import _run_worker_session
    return _run_worker_session(index, args)
