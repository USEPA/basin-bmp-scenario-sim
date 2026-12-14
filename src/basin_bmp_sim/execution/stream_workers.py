"""Manage evaluator lifetimes in serial and spawned inventory streaming sessions."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, wait as wait_for_futures
from contextlib import closing, contextmanager, ExitStack
from hashlib import sha256
from io import BytesIO
import logging
import multiprocessing
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler

from basin_bmp_sim.bmp_generation.strategy import BMPStrategy
from basin_bmp_sim.common.json_io import artifact_json_bytes
from basin_bmp_sim.config.evaluation import EvaluationPlan
from basin_bmp_sim.execution.evaluation import load_evaluator_factory, open_evaluator
from basin_bmp_sim.config.experiments import draw_parameter_set
from basin_bmp_sim.execution.experiments import iter_evaluation_replicates
from basin_bmp_sim.outputs.inventory_sources import SavedInventorySource


class InventoryWorker:
    """Own an inventory source and one evaluator per parameter set in each process."""
    def __init__(self, source, plan: EvaluationPlan, assets):
        """Prepare generated or saved inventories and parameter-set evaluator lifetimes.

        Parameters
        ----------
        source : dict or SavedInventorySource
            Resolved physical generation strategy or verified saved-inventory
            descriptor. Saved inventories are read without generation.
        plan : EvaluationPlan
            Validated scientific configuration shared with the parent runner.
        assets : mapping of str to pathlib.Path
            Declared scientific input files or directories resolved to absolute
            paths.
        """
        self.source = source if isinstance(source, SavedInventorySource) else None
        self.strategy = None if self.source is not None else BMPStrategy(source)
        self.plan = plan
        self.metrics = plan.metrics
        self.seed = plan.base_seed
        self.attributed_impacts = plan.trajectory is not None
        parameters = plan.parameters
        self.experiment = plan.experiment
        factory = load_evaluator_factory(plan.factory)
        self.models = []
        with ExitStack() as preparation:
            for o in range(1, (self.experiment.parameter_sets if self.experiment else 1) + 1):
                draws = draw_parameter_set(self.experiment, self.seed, o) if self.experiment else {}
                self.models.append(preparation.enter_context(open_evaluator(
                    factory, {**parameters, **draws}, assets, self.metrics,
                    attributed_impacts=self.attributed_impacts,
                    diagnostics=plan.diagnostics,
                )))
            policies = [getattr(m, 'rng_policy', None) for m in self.models]
            if any(p != policies[0] for p in policies):
                raise ValueError('Inconsistent evaluator RNG policy')
            self.policy = policies[0]
            self._resources = preparation.pop_all()

    def __enter__(self):
        """Expose this worker with all prepared evaluator lifetimes active.

        Returns
        -------
        InventoryWorker
            This worker; its context manager owns evaluator cleanup.
        """
        return self

    def __exit__(self, *exc_info):
        """Close every prepared evaluator, preserving the active failure when possible.

        Parameters
        ----------
        *exc_info : tuple
            Exception type, value and traceback supplied by the context-manager
            protocol.

        Returns
        -------
        bool
            ExitStack suppression decision after all evaluator context managers have
            exited.
        """
        return self._resources.__exit__(*exc_info)

    def evaluate(self, i):
        """Read or generate one fixed inventory and evaluate its complete scientific grid.

        Parameters
        ----------
        i : int
            Positive inventory ID used to derive physical and scientific keyed
            streams.

        Returns
        -------
        tuple of dict, list of dict and str or None
            Physical inventory, ordered scientific evaluation records with inventory
            digest, and the common evaluator RNG policy.
        """
        if self.source is not None:
            inventory, digest = self.source.read_inventory(i)
        else:
            inventory = self.strategy.generate(i, self.strategy.worker_seed(i))
            digest = sha256(artifact_json_bytes(inventory)).hexdigest()
        rows = []
        for o, model in enumerate(self.models, 1):
            rows.extend(iter_evaluation_replicates(
                self.plan, inventory, model, parameter_set_id=o, inventory_sha256=digest,
            ))
        return inventory, rows, self.policy


_session_connections = ()


class _SessionDisconnected(RuntimeError):
    """Defer transport failure diagnosis until other sessions can stop/drain."""

    def __init__(self, session_index):
        """Remember which worker disconnected so shutdown can recover its actual failure.

        Parameters
        ----------
        session_index : int
            Zero-based position of the worker session associated with a pipe.
        """
        super().__init__('Evaluation worker connection closed before shutdown')
        self.session_index = session_index


def _send_session_message(connection, value):
    """Send pickled bytes without retaining a BytesIO view if the pipe breaks.

    Parameters
    ----------
    connection : multiprocessing.connection.Connection
        Pipe endpoint used to exchange messages with one evaluator worker
        session.
    value : picklable object
        Control message or completed result sent to the worker session peer.
    """
    with BytesIO() as buffer:
        ForkingPickler(buffer, None).dump(value)
        payload = buffer.getvalue()
    connection.send_bytes(payload)


def _initialize_sessions(connections):
    """Transfer pipe handles during spawn, without a runtime resource server.

    Parameters
    ----------
    connections : sequence of multiprocessing.connection.Connection
        Pipe endpoints in the same order as their worker sessions.
    """
    global _session_connections
    _session_connections = connections


def _sessions_started():
    """Wake the executor manager after all process sentinels are registered.

    Submitting a task wakes the manager before a new process is spawned. Our
    long-lived sessions exchange data outside the task queue, so a final queued
    no-op ensures that the manager observes the complete set of processes even
    if the last process dies before it can send its first acknowledgement.
    """


def _run_worker_session(index, args):
    """Own prepared evaluators for a whole spawned session, not one inventory.

    A session returns only after its evaluator contexts have closed. Its future
    therefore carries evaluation/preparation/cleanup failures to the parent.
    Pipes send completed values directly, without a queue feeder to outlive the
    session or an exit hook whose exceptions the parent cannot observe.

    Parameters
    ----------
    index : int
        Zero-based index of this worker's pipe in the spawn-initialized endpoint
        sequence.
    args : tuple
        Resolved strategy or saved source, validated evaluation plan and asset paths
        used to prepare a worker.
    """
    connection = _session_connections[index]
    # No other process may keep this session's peer open after startup; EOF
    # must remain observable if a worker exits during a result transfer.
    for position, other in enumerate(_session_connections):
        if position != index:
            other.close()
    with closing(connection):
        _send_session_message(connection, 'ready')
        with InventoryWorker(*args) as worker:
            _send_session_message(connection, 'prepared')
            while True:
                realization_id = connection.recv()
                if realization_id is None:
                    return
                _send_session_message(connection, (realization_id, worker.evaluate(realization_id)))


def _await_sessions(pairs, sessions):
    """Await transfer and preparation, retaining actual preparation failures.

    Parameters
    ----------
    pairs : sequence of tuple
        Parent/child pipe endpoint pairs; transferred child handles are closed
        in the parent after acknowledgement.
    sessions : sequence of concurrent.futures.Future
        Futures owning the complete lifetime of each prepared worker session.
    """
    untransferred = dict(pairs)
    connections = [parent for parent, child in pairs]
    pending = set(connections)
    while pending:
        for session in sessions:
            if session.done():
                session.result()
                raise RuntimeError('Evaluation worker session ended during startup')
        for connection in wait(pending, timeout=0.1):
            try:
                response = connection.recv()
            except (EOFError, OSError) as exc:
                raise _SessionDisconnected(connections.index(connection)) from exc
            if connection in untransferred:
                if response != 'ready':
                    raise RuntimeError('Invalid evaluation worker transfer response')
                untransferred.pop(connection).close()
            else:
                if response != 'prepared':
                    raise RuntimeError('Invalid evaluation worker preparation response')
                pending.remove(connection)


def _request_inventory(connection, session_index, realization_id):
    """Send an inventory ID and associate transport failures with the owning session.

    Parameters
    ----------
    connection : multiprocessing.connection.Connection
        Pipe endpoint used to exchange messages with one evaluator worker
        session.
    session_index : int
        Zero-based position of the worker session associated with a pipe.
    realization_id : int
        Positive one-based physical inventory identifier.
    """
    try:
        _send_session_message(connection, realization_id)
    except (EOFError, OSError) as exc:
        raise _SessionDisconnected(session_index) from exc


def _session_batch(connections, sessions, ids):
    """Keep at most one in-flight inventory per session and yield in ID order.

    Parameters
    ----------
    connections : sequence of multiprocessing.connection.Connection
        Pipe endpoints in the same order as their worker sessions.
    sessions : sequence of concurrent.futures.Future
        Futures owning the complete lifetime of each prepared worker session.
    ids : sequence of int
        Ordered positive inventory IDs selected for evaluation.

    Yields
    ------
    tuple
        Physical inventory, ordered scientific rows and evaluator RNG policy,
        emitted in the supplied ID order.
    """
    remaining = iter(ids)
    active, ready = {}, {}
    for session_index, connection in enumerate(connections):
        realization_id = next(remaining, None)
        if realization_id is None:
            break
        _request_inventory(connection, session_index, realization_id)
        active[connection] = realization_id
    position = 0
    while active:
        for session in sessions:
            if session.done():
                session.result()  # Re-raise the actual worker exception, if any.
                raise RuntimeError('Evaluation worker session ended before shutdown')
        for connection in wait(active, timeout=0.1):
            try:
                realization_id, result = connection.recv()
            except (EOFError, OSError) as exc:
                # Resolving a future here can deadlock if another session is
                # blocked sending. Unwind, stop/drain all peers, then diagnose.
                raise _SessionDisconnected(connections.index(connection)) from exc
            if realization_id != active.pop(connection):
                raise RuntimeError('Evaluation worker returned an unexpected realization')
            ready[realization_id] = result
            following = next(remaining, None)
            if following is not None:
                _request_inventory(connection, connections.index(connection), following)
                active[connection] = following
        while position < len(ids) and ids[position] in ready:
            yield ready.pop(ids[position])
            position += 1


def _finish_sessions(connections, sessions, original_error):
    """Stop every session and drain in-flight replies before joining workers.

    Parameters
    ----------
    connections : sequence of multiprocessing.connection.Connection
        Pipe endpoints in the same order as their worker sessions.
    sessions : sequence of concurrent.futures.Future
        Futures owning the complete lifetime of each prepared worker session.
    original_error : BaseException or None
        Failure that initiated shutdown, or None for normal completion; actual
        worker failures take precedence over transport-only wrappers.
    """
    transport_errors = []
    for connection in connections:
        try:
            _send_session_message(connection, None)
        except (OSError, EOFError) as exc:
            transport_errors.append(exc)
    readable = set(connections)
    # A model can be blocked sending a large result when another model fails.
    # Drain it so that it can receive shutdown and close its resources.
    while not all(session.done() for session in sessions):
        if not readable:
            wait_for_futures(sessions, timeout=0.1)
            continue
        for connection in wait(readable, timeout=0.1):
            try:
                connection.recv()
            except (OSError, EOFError):
                readable.remove(connection)
    errors = []
    ordered = list(sessions)
    if isinstance(original_error, _SessionDisconnected):
        ordered.insert(0, ordered.pop(original_error.session_index))
    for session in ordered:
        try:
            session.result()
        except BaseException as exc:
            if exc is not original_error:
                errors.append(exc)
    errors.extend(transport_errors)
    if errors:
        if original_error is None or isinstance(original_error, _SessionDisconnected):
            raise errors[0]
        for error in errors:
            logging.getLogger(__name__).error(
                'Evaluation worker cleanup also failed; preserving the original error',
                exc_info=(type(error), error, error.__traceback__),
            )


@contextmanager
def evaluation_workers(args, workers):
    """Provide bounded batch evaluation with an explicit prepared lifetime.

    Parameters
    ----------
    args : tuple
        Resolved strategy or saved source, validated evaluation plan and asset paths
        used to prepare a worker.
    workers : int
        Positive number of evaluator processes; one runs serially in the parent.

    Yields
    ------
    callable
        Batch evaluator accepting ordered inventory IDs and returning an
        iterator of inventory/results/RNG-policy tuples. All prepared evaluator
        sessions close on context exit.
    """
    if workers == 1:
        with InventoryWorker(*args) as local:
            yield lambda ids: map(local.evaluate, ids)
        return
    context = multiprocessing.get_context('spawn')
    with ExitStack() as resources:
        pairs = []
        for _ in range(workers):
            pair = context.Pipe()
            pairs.append(pair)
            for connection in pair:
                resources.callback(connection.close)
        connections = [pair[0] for pair in pairs]
        with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                 initializer=_initialize_sessions,
                                 initargs=(tuple(pair[1] for pair in pairs),)) as executor:
            sessions = []
            startup = None
            original_error = None
            try:
                for index in range(workers):
                    sessions.append(executor.submit(_run_worker_session, index, args))
                startup = executor.submit(_sessions_started)
                _await_sessions(pairs, sessions)
                yield lambda ids: _session_batch(connections, sessions, ids)
            except BaseException as exc:
                original_error = exc
                raise
            finally:
                for parent, child in pairs:
                    child.close()
                _finish_sessions(connections[:len(sessions)],
                                 sessions + ([startup] if startup is not None else []), original_error)
