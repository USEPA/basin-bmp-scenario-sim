"""Exercise independent scientific modes in guarded serial and spawn workflows."""
import json
import os
from pathlib import Path
import subprocess
import sys


def test_independent_modes_match_serial_stream_and_spawned_study(tmp_path):
    """Require real worker evidence and exact scientific records without annual code.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory retaining six tiny runs and their diagnostic evidence.
    """
    repository = Path(__file__).resolve().parents[1]
    output = tmp_path / 'guarded_modes'
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join((
        str(repository / 'src'), str(repository / 'tests'),
    )), PYTHONDONTWRITEBYTECODE='1')
    completed = subprocess.run(
        [sys.executable, str(repository / 'tests/independent_model_driver.py'), str(output)],
        cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=180,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads((output / 'evidence.json').read_text(encoding='utf-8'))
    assert report['status'] == 'complete' and report['execution_runs'] == 6
    assert report['factory'] == 'independent_recharge:create_evaluator'
    assert set(report['modes']) == {'deterministic', 'perturbed', 'stochastic'}
    assert {mode: row['evaluation_count'] for mode, row in report['modes'].items()} == {
        'deterministic': 4, 'perturbed': 8, 'stochastic': 8,
    }
    for result in report['modes'].values():
        assert all(result['checks'].values())
        assert result['spawn_participants']
        for participant in result['spawn_participants']:
            assert participant['process_id'] != report['driver_pid']
            assert participant['process_start_method'] == 'spawn'
            assert participant['completed_evaluations'] > 0
            assert participant['guard_installed'] and participant['active_block_probes_passed']
            assert participant['forbidden_modules'] == []
    assert report['final_guard']['forbidden_modules'] == []
