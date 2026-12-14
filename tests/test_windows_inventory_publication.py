"""Regression coverage for Windows atomic publication in independent workflows."""
import json
from pathlib import Path

import pytest
import yaml

from basin_bmp_sim.common import paths
from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.execution.stream_inventory import stream_ensemble
from basin_bmp_sim.outputs.streaming import iter_retained_evaluations
from test_inventory_evaluation import strategy, config


def _windows_denial(code):
    """Create a Windows permission error for the retry regression.

    Parameters
    ----------
    code : object
        Code supplied by the fixture or patched caller.

    Returns
    -------
    PermissionError
        Constructed or selected ``exc`` fixture value.
    """
    exc = PermissionError(13, 'Access is denied')
    exc.winerror = code
    return exc


@pytest.mark.parametrize('workflow', ['generation', 'evaluation', 'streaming'])
@pytest.mark.parametrize('code', [5, 32])
def test_independent_manifest_publication_retries(tmp_path, monkeypatch, workflow, code):
    """Verify independent manifest publication retries.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    workflow : str
        Execution workflow selected for the comparison.
    code : int
        Code selected by the parameterized test.
    """
    s, e = tmp_path / 's.yaml', tmp_path / 'e.yaml'
    s.write_text(yaml.safe_dump(strategy()), encoding='utf-8')
    e.write_text(yaml.safe_dump(config()), encoding='utf-8')
    inv, out = tmp_path / 'inv', tmp_path / 'out'
    if workflow == 'evaluation':
        generate_inventories(s, inv)
    destination = out / 'run_manifest.json'
    original = Path.replace
    attempts, delays = [], []

    def replace(source, target):
        """Inject transient publication failures before calling the real replacement.

        Parameters
        ----------
        source : object
            Input source read, copied or compared by the helper.
        target : object
            Destination or target specification selected for the test.

        Returns
        -------
        object
            Result of the fixture call to ``original``.
        """
        if target == destination:
            attempts.append(source)
            if len(attempts) <= 2:
                if workflow == 'generation':
                    assert json.loads(target.read_text(encoding='utf-8'))['status'] == 'incomplete'
                else:
                    assert not target.exists()
                raise _windows_denial(code)
        return original(source, target)

    monkeypatch.setattr(Path, 'replace', replace)
    monkeypatch.setattr(paths, 'sleep', delays.append)
    if workflow == 'generation':
        manifest = generate_inventories(s, out)
    elif workflow == 'evaluation':
        manifest = stream_ensemble(inv, e, out, source_kind='inventory')
    else:
        manifest = stream_ensemble(s, e, out, retention='compact')
        assert len(list(iter_retained_evaluations(out))) == 3
    assert manifest == destination
    assert json.loads(manifest.read_text(encoding='utf-8'))['status'] == 'complete'
    assert len(attempts) == 3
    assert delays == [0.05, 0.1]
    assert not attempts[-1].exists()


@pytest.mark.parametrize('code,expected_attempts', [(5, 7), (32, 7), (None, 1)])
def test_failed_evaluation_publication_cannot_publish_completion(tmp_path, monkeypatch, code, expected_attempts):
    """Keep completion unpublished after permanent output replacement failure.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    code : None or int
        Code selected by the parameterized test.
    expected_attempts : int
        Expected attempts selected by the parameterized test.
    """
    s, e = tmp_path / 's.yaml', tmp_path / 'e.yaml'
    s.write_text(yaml.safe_dump(strategy()), encoding='utf-8')
    e.write_text(yaml.safe_dump(config()), encoding='utf-8')
    inv, out = tmp_path / 'inv', tmp_path / 'ev'
    generate_inventories(s, inv)
    destination = out / 'run_manifest.json'
    original = Path.replace
    calls, delays = [], []

    def denied(source, target):
        """Inject the failure required by the surrounding regression case.

        Parameters
        ----------
        source : object
            Input source read, copied or compared by the helper.
        target : object
            Destination or target specification selected for the test.

        Returns
        -------
        object
            Result of the fixture call to ``original``.
        """
        if target == destination:
            calls.append(target)
            assert not target.exists()
            if code is None:
                raise PermissionError('ordinary permission denial')
            raise _windows_denial(code)
        return original(source, target)

    monkeypatch.setattr(Path, 'replace', denied)
    monkeypatch.setattr(paths, 'sleep', delays.append)
    with pytest.raises(PermissionError):
        stream_ensemble(inv, e, out, source_kind='inventory')
    assert len(calls) == expected_attempts
    assert len(delays) == expected_attempts - 1
    assert not destination.exists()
