"""Experiment parameter definitions remain independent of scientific execution."""
from pathlib import Path
import subprocess
import sys
import textwrap


def test_parameter_sets_can_be_drawn_without_loading_execution_or_science(tmp_path):
    """Draw reproducible parameters with execution and model imports blocked.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Empty working directory without scientific inputs or output artifacts.
    """
    source = Path(__file__).resolve().parents[1] / 'src'
    code = textwrap.dedent('''
        import importlib.abc
        import math
        import sys

        class BlockExecution(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.startswith(('basin_bmp_sim.execution', 'basin_bmp_sim.science')):
                    raise AssertionError('Parameter sampling imported ' + fullname)
                return None

        sys.path.insert(0, sys.argv[1])
        sys.meta_path.insert(0, BlockExecution())
        from basin_bmp_sim.config.experiments import parse_experiment, draw_parameter_set

        spec = parse_experiment({
            'parameter_sets': 3, 'replicates': 4,
            'parameter_draws': {
                'uniform': {'classification': 'epistemic', 'distribution': 'uniform', 'low': 5, 'high': 15},
                'normal': {'classification': 'epistemic', 'distribution': 'normal', 'mean': 10, 'sd': 2},
                'discrete': {'classification': 'epistemic', 'distribution': 'discrete', 'values': [1, 3, 7]},
            },
        }, {})
        for identifier in range(1, 4):
            values = draw_parameter_set(spec, 42, identifier)
            assert values == draw_parameter_set(spec, 42, identifier)
            assert 5 <= values['uniform'] <= 15
            assert math.isfinite(values['normal'])
            assert values['discrete'] in (1, 3, 7)
        assert not any(name.startswith(('basin_bmp_sim.execution', 'basin_bmp_sim.science'))
                       for name in sys.modules)
    ''')
    subprocess.run([sys.executable, '-I', '-c', code, str(source)], cwd=tmp_path, check=True)
