"""Run independent model modes with dependency guards in every interpreter.

The module-level guard and observation hook are also installed when spawn
loads this file as __mp_main__. Scientific calculations remain in an unchanged
external copy of the framework-free demonstration evaluator.
"""
from __future__ import annotations

from hashlib import sha256
import importlib
import importlib.abc
import json
import multiprocessing
import os
from pathlib import Path
import sys


OPTIONAL_ROOTS = frozenset({
    'geopandas', 'shapely', 'pyproj', 'joblib', 'matplotlib', 'pyarrow',
    'python_calamine', 'xlsxwriter', 'requests', 'rasterio', 'pyogrio', 'fiona', 'bmipy',
})
SCIENTIFIC_PREFIXES = (
    'basin_bmp_sim.science', 'basin_bmp_sim.config.annual',
    'basin_bmp_sim.execution.annual',
)
_ATTEMPTS = dict.fromkeys((*sorted(OPTIONAL_ROOTS), *SCIENTIFIC_PREFIXES), 0)
_PROBES = dict.fromkeys(SCIENTIFIC_PREFIXES, 0)
_OBSERVED = {}


def _forbidden_modules():
    """Find loaded modules excluded by this core-workflow verification.

    Returns
    -------
    list of str
        Sorted optional or annual-scientific module names currently loaded.
    """
    return sorted(name for name in sys.modules
                  if name.split('.')[0] in OPTIONAL_ROOTS or any(
                      name == prefix or name.startswith(prefix + '.')
                      for prefix in SCIENTIFIC_PREFIXES))


class _BlockScientificImports(importlib.abc.MetaPathFinder):
    """Keep optional packages and bundled annual science unavailable."""

    def find_spec(self, fullname, path=None, target=None):
        """Reject protected imports while leaving ordinary resolution unchanged.

        Parameters
        ----------
        fullname : str
            Absolute import name requested by Python.
        path : sequence or None, optional
            Package search locations supplied by the import machinery.
        target : module or None, optional
            Existing module supplied when a reload is requested.

        Returns
        -------
        None
            Ordinary imports continue through the remaining finders.

        Raises
        ------
        ModuleNotFoundError
            An optional dependency is unavailable, including harmless probes.
        AssertionError
            Execution attempts to import bundled scientific implementation.
        """
        root = fullname.split('.')[0]
        if root in OPTIONAL_ROOTS:
            _ATTEMPTS[root] += 1
            raise ModuleNotFoundError(fullname, name=fullname)
        for prefix in SCIENTIFIC_PREFIXES:
            if fullname == prefix or fullname.startswith(prefix + '.'):
                _ATTEMPTS[prefix] += 1
                raise AssertionError('Unexpected annual import: ' + fullname)
        return None


# Site hooks may preload optional packages. Remove real module entries before
# installing the guard; None sentinels can confuse compiled optional checks.
for _name in _forbidden_modules():
    del sys.modules[_name]
_GUARD = _BlockScientificImports()
sys.meta_path.insert(0, _GUARD)


def _guard_status():
    """Exercise the installed import block and inspect current module ownership.

    Returns
    -------
    dict
        Bounded observed import counts and successful active guard checks.
    """
    assert _GUARD in sys.meta_path
    assert not _forbidden_modules(), _forbidden_modules()
    for name in (*SCIENTIFIC_PREFIXES, 'matplotlib'):
        before = _ATTEMPTS[name]
        if name in _PROBES:
            _PROBES[name] += 1
        try:
            importlib.import_module(name)
        except (AssertionError if name in _PROBES else ModuleNotFoundError):
            assert _ATTEMPTS[name] == before + 1
        else:
            raise AssertionError('Import guard did not block ' + name)
    assert all(_ATTEMPTS[name] == _PROBES[name] for name in SCIENTIFIC_PREFIXES)
    assert not _forbidden_modules(), _forbidden_modules()
    return {'guard_installed': True, 'active_block_probes_passed': True,
            'forbidden_modules': [],
            'blocked_attempts': {name: count for name, count in _ATTEMPTS.items() if count},
            'scientific_probe_counts': dict(_PROBES)}


# This observer changes no evaluator inputs or outputs. Installing it here,
# rather than only in main(), observes real spawned evaluations too.
from basin_bmp_sim.execution.stream_workers import InventoryWorker

_ORIGINAL_EVALUATE = InventoryWorker.evaluate


def _observed_evaluation(self, inventory_id):
    """Observe a completed worker call without changing its scientific results.

    Parameters
    ----------
    self : InventoryWorker
        Existing worker whose normal evaluation implementation is delegated to.
    inventory_id : int
        Original saved-inventory identifier evaluated by this process.

    Returns
    -------
    tuple
        Unchanged inventory, scientific records and evaluator RNG policy.
    """
    global _OBSERVED
    _guard_status()
    result = _ORIGINAL_EVALUATE(self, inventory_id)
    status = _guard_status()
    directory = Path(os.environ['BMP_INDEPENDENT_AUDIT_DIR'])
    if _OBSERVED.get('directory') != str(directory):
        _OBSERVED = {'directory': str(directory), 'process_id': os.getpid(),
                     'parent_process_id': os.getppid(),
                     'process_start_method': multiprocessing.get_start_method(allow_none=True),
                     'completed_inventories': 0, 'completed_evaluations': 0}
    _OBSERVED['completed_inventories'] += 1
    _OBSERVED['completed_evaluations'] += len(result[1])
    _OBSERVED.update(status)
    # One small overwritten record per participating PID; no per-call log/list.
    (directory / f'{os.getpid()}.json').write_text(
        json.dumps(_OBSERVED, indent=2, allow_nan=False) + '\n', encoding='utf-8',
    )
    return result


InventoryWorker.evaluate = _observed_evaluation


def _file_hashes(root):
    """Fingerprint the fixed fixture files without modifying their contents.

    Parameters
    ----------
    root : pathlib.Path
        Input or observation directory whose regular files are inspected.

    Returns
    -------
    dict of str to str
        Relative filenames mapped to exact byte SHA-256 digests.
    """
    return {path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob('*')) if path.is_file()}


def _check_replicates(mode, configuration, records, inventory_digests):
    """Verify keyed seeds, original inventories and deterministic repeat behavior.

    Parameters
    ----------
    mode : str
        Fixed deterministic, perturbed deterministic or stochastic fixture case.
    configuration : dict
        Submitted evaluation configuration with an explicit crossed experiment.
    records : list of dict
        Complete retained records from the serial execution.
    inventory_digests : dict of int to str
        Exact digests of the original saved physical inventory artifacts.
    """
    from basin_bmp_sim.common.random_streams import experiment_evaluation_seed

    design = configuration['experiment']
    expected = {(outer, identifier, repeat)
                for outer in range(1, design['parameter_sets'] + 1)
                for identifier in inventory_digests
                for repeat in range(1, design['replicates'] + 1)}
    assert {(row['parameter_set_id'], row['realization_id'], row['replicate_id'])
            for row in records} == expected
    assert len(records) == len(expected)
    assert len({row['evaluation_seed'] for row in records}) == len(records)
    groups = {}
    for row in records:
        outer, identifier, repeat = (row['parameter_set_id'], row['realization_id'], row['replicate_id'])
        assert row['inventory_sha256'] == inventory_digests[identifier]
        assert row['evaluation_seed'] == experiment_evaluation_seed(
            configuration['evaluation_base_seed'], outer, identifier, repeat,
        )
        groups.setdefault((outer, identifier), set()).add(json.dumps(row['values'], sort_keys=True))
    assert all(len(values) == (design['replicates'] if mode == 'stochastic' else 1)
               for values in groups.values())
    if mode == 'perturbed':
        for identifier in inventory_digests:
            assert len(set.union(*(groups[(outer, identifier)]
                                  for outer in range(1, design['parameter_sets'] + 1)))) == design['parameter_sets']


def _participants(directory, *, parallel, expected_evaluations):
    """Require observations from processes that actually evaluated inventories.

    Parameters
    ----------
    directory : pathlib.Path
        Directory containing one bounded observation per participating PID.
    parallel : bool
        Whether participants must be spawned children rather than this driver.
    expected_evaluations : int
        Complete retained evaluation count for this execution.

    Returns
    -------
    list of dict
        Verified participant observations suitable for the evidence report.
    """
    rows = [json.loads(path.read_text(encoding='utf-8')) for path in sorted(directory.glob('*.json'))]
    assert rows and len(rows) <= (2 if parallel else 1)
    assert sum(row['completed_inventories'] for row in rows) == 2
    assert sum(row['completed_evaluations'] for row in rows) == expected_evaluations
    for row in rows:
        assert row['guard_installed'] and row['active_block_probes_passed']
        assert row['forbidden_modules'] == []
        if parallel:
            assert row['process_id'] != os.getpid() and row['parent_process_id'] == os.getpid()
            assert row['process_start_method'] == 'spawn'
        else:
            assert row['process_id'] == os.getpid()
    return rows


def run_modes(root):
    """Execute six tiny workflows and publish their bounded success evidence.

    Parameters
    ----------
    root : pathlib.Path
        New directory receiving shared inputs, six runs and JSON observations.

    Returns
    -------
    pathlib.Path
        Small success report; assertion failures leave diagnostic run artifacts.
    """
    import yaml
    from independent_model_support import MODES, evaluation_config, prepare_inventory_source
    from basin_bmp_sim.execution.analyze_inventory import analyze_strategies
    from basin_bmp_sim.execution.stream_inventory import stream_ensemble
    from basin_bmp_sim.execution.study import run_study
    from basin_bmp_sim.outputs.inventory_sources import load_inventory_source
    from basin_bmp_sim.outputs.streaming import (
        iter_retained_evaluations, iter_retained_inventories, load_streaming_summary,
    )

    root = root.resolve()
    root.mkdir()
    _guard_status()
    source_path = prepare_inventory_source(root / 'inputs')
    source = load_inventory_source(source_path)
    original_inventories = [source.read_inventory(identifier)[0] for identifier in source.ids]
    original_files = _file_hashes(root / 'inputs')
    external = root / 'external_model'
    external.mkdir()
    original_model = Path(__file__).resolve().parents[1] / 'src/reference_backend/inventory_demo.py'
    copied_model = external / 'independent_recharge.py'
    copied_model.write_bytes(original_model.read_bytes())
    model_digest = sha256(copied_model.read_bytes()).hexdigest()
    sys.path.insert(0, str(external))
    factory = 'independent_recharge:create_evaluator'
    evidence = {'status': 'complete', 'driver_pid': os.getpid(), 'factory': factory,
                'factory_source_sha256': model_digest, 'execution_runs': 6,
                'scientific_prefixes': list(SCIENTIFIC_PREFIXES),
                'optional_roots': sorted(OPTIONAL_ROOTS),
                'inventory_sha256': source.inventory_digests, 'modes': {}}
    for mode in MODES:
        directory = root / mode
        directory.mkdir()
        configuration = evaluation_config(mode, factory=factory)
        evaluation_path = directory / 'evaluation.yaml'
        evaluation_path.write_text(yaml.safe_dump(configuration), encoding='utf-8')
        study_path = directory / 'study.yaml'
        study_path.write_text(yaml.safe_dump({
            'schema_version': 1, 'evaluation': str(evaluation_path),
            'strategies': [{'name': 'same', 'inventory_source': str(source_path)}],
            'execution': {'retention': 'detailed', 'workers': 2,
                          'batch_size': 2, 'quantile_sample_size': 32},
        }), encoding='utf-8')
        serial_audit, parallel_audit = directory / 'serial_audit', directory / 'spawn_audit'
        serial_audit.mkdir()
        parallel_audit.mkdir()
        os.environ['BMP_INDEPENDENT_AUDIT_DIR'] = str(serial_audit)
        serial = directory / 'serial'
        stream_ensemble(source_path, evaluation_path, serial, source_kind='inventory',
                        retention='detailed', workers=1, batch_size=2, quantile_sample_size=32)
        os.environ['BMP_INDEPENDENT_AUDIT_DIR'] = str(parallel_audit)
        study_output = directory / 'study'
        study_manifest = run_study(study_path, study_output)
        assert json.loads(study_manifest.read_text(encoding='utf-8'))['status'] == 'complete'
        parallel = study_output / 'runs/same'
        first_manifest, first_summary, _ = load_streaming_summary(serial)
        second_manifest, second_summary, _ = load_streaming_summary(parallel)
        first = list(iter_retained_evaluations(serial))
        second = list(iter_retained_evaluations(parallel))
        assert first == second and first_summary == second_summary
        assert first_manifest['sampled_parameters'] == second_manifest['sampled_parameters']
        assert first_manifest['metrics'] == second_manifest['metrics']
        for output, manifest in ((serial, first_manifest), (parallel, second_manifest)):
            assert manifest['status'] == 'complete'
            assert manifest['completed_inventories'] == 2
            assert manifest['completed_evaluations'] == len(first)
            assert list(iter_retained_inventories(output)) == original_inventories
            assert manifest['provenance']['software']['external_factory_source'] == {
                'factory': factory, 'path': str(copied_model), 'sha256': model_digest,
            }
        _check_replicates(mode, configuration, first, source.inventory_digests)
        serial_observations = _participants(serial_audit, parallel=False, expected_evaluations=len(first))
        parallel_observations = _participants(parallel_audit, parallel=True, expected_evaluations=len(first))
        audit_before = (_file_hashes(serial_audit), _file_hashes(parallel_audit))
        analysis_path = directory / 'analysis.yaml'
        analysis_path.write_text(yaml.safe_dump({
            'schema_version': 1, 'analysis_mode': 'records', 'targets': configuration['targets'],
            'strategies': [{'name': 'serial', 'results_dir': str(serial)},
                           {'name': 'spawn', 'results_dir': str(parallel)}],
        }), encoding='utf-8')
        analysis = json.loads(analyze_strategies(
            analysis_path, directory / 'numerical_analysis.json',
        ).read_text(encoding='utf-8'))
        assert analysis['kind'] == 'bmp_inventory_decision_report'
        left, right = analysis['strategies']
        for key in ('metrics', 'metrics_schema', 'uncertainty_metrics', 'decisions', 'sampled_parameters'):
            assert left[key] == right[key]
        assert left['decisions']['n_evaluations'] == len(first)
        assert left['evaluated_implementation']['n_inventories'] == 2
        assert audit_before == (_file_hashes(serial_audit), _file_hashes(parallel_audit))
        assert _file_hashes(root / 'inputs') == original_files
        _guard_status()
        evidence['modes'][mode] = {
            'evaluation_count': len(first), 'parameter_sets': configuration['experiment']['parameter_sets'],
            'replicates': configuration['experiment']['replicates'],
            'records_sha256': sha256(json.dumps(first, sort_keys=True).encode()).hexdigest(),
            'summary_sha256': sha256(json.dumps(first_summary, sort_keys=True).encode()).hexdigest(),
            'sampled_parameters': first_manifest['sampled_parameters'],
            'checks': dict.fromkeys(('records_equal', 'summaries_equal', 'parameter_draws_equal',
                                     'physical_inputs_unchanged', 'seed_and_repeat_behavior',
                                     'numerical_analysis_without_evaluation'), True),
            'serial_participants': serial_observations, 'spawn_participants': parallel_observations,
        }
    assert copied_model.read_bytes() == original_model.read_bytes()
    assert 'reference_backend.inventory_demo' not in sys.modules
    evidence['final_guard'] = _guard_status()
    report = root / 'evidence.json'
    report.write_text(json.dumps(evidence, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    print(run_modes(Path(sys.argv[1])))
