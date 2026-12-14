"""Analysis configuration boundaries, field presence and early workflow rejection."""
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest
import yaml

from basin_bmp_sim.config.analysis import parse_analysis_options, validate_analysis_criteria
from basin_bmp_sim.config.study import prepare_study
from basin_bmp_sim.contracts.evaluation import parse_metrics
from basin_bmp_sim.execution.analyze_inventory import analyze_strategies
from test_inventory_evaluation import config
from test_study import _study


def test_configuration_parsing_does_not_load_analysis_execution_or_science(tmp_path):
    """Parse scientific and analysis settings with all runtime layers unavailable.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Empty working directory for an isolated Python interpreter.
    """
    source = Path(__file__).resolve().parents[1] / 'src'
    code = textwrap.dedent('''
        import importlib.abc
        import sys

        forbidden = ('basin_bmp_sim.analysis', 'basin_bmp_sim.execution',
                     'basin_bmp_sim.science', 'unavailable_evaluator')

        class BlockRuntime(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.startswith(forbidden):
                    raise AssertionError('Configuration imported runtime code: ' + fullname)
                return None

        sys.path.insert(0, sys.argv[1])
        sys.meta_path.insert(0, BlockRuntime())
        from basin_bmp_sim.config.analysis import parse_analysis_options, validate_analysis_criteria
        from basin_bmp_sim.config.evaluation import parse_evaluation

        metric = dict(name='load', unit='kg', spatial_support='study_area',
                      location_ids=['outlet'], temporal_support='year', paired_baseline=True)
        selector = dict(metric='load', location='outlet', quantity='change')
        target = dict(selector, name='reduction', operator='<=', threshold=-10)
        trajectory = dict(budgets_usd=[0, 100], response_grids=[
            dict(metric='load', location='outlet', direction='decrease',
                 bmp_counts=[0, 1], thresholds_percent=[0, 50], target='reduction')])
        plan = parse_evaluation(dict(schema_version=1, evaluation_base_seed=42,
            factory='unavailable_evaluator:create', metrics=[metric], targets=[target],
            trajectory=trajectory))
        options = parse_analysis_options(dict(analysis_mode='records', budget_usd=0,
            cost_effectiveness=dict(selector, direction='decrease'), trajectory=trajectory))
        parsed = validate_analysis_criteria(options, plan.metrics, plan.targets)
        assert parsed == plan.trajectory
        assert parsed['response_grids'][0]['target_magnitude'] == 10
        assert options['pareto_significant_digits'] == 12
        assert not any(name.startswith(forbidden) for name in sys.modules)
    ''')
    subprocess.run([sys.executable, '-I', '-c', code, str(source)], cwd=tmp_path, check=True)


def test_analysis_defaults_preserve_raw_yaml_and_optional_field_presence():
    """Apply defaults to a copy without rewriting the user's saved configuration."""
    raw = {'analysis_mode': 'records', 'budget_usd': 100, 'trajectory': None}
    original = deepcopy(raw)
    encoded = yaml.safe_dump(raw, sort_keys=False)
    parsed = parse_analysis_options(raw)
    assert raw == original and type(raw['budget_usd']) is int
    assert yaml.safe_dump(raw, sort_keys=False) == encoded
    assert parsed is not raw
    assert type(parsed['budget_usd']) is float and parsed['budget_usd'] == 100
    assert parsed['objectives'] == []
    assert parsed['scientific_comparability_confirmed'] is False
    assert parsed['pareto_significant_digits'] == 12
    assert 'trajectory' in parsed and parsed['trajectory'] is None
    assert 'cost_effectiveness' not in parsed
    defaults = parse_analysis_options({})
    assert defaults['analysis_mode'] == 'summary'
    assert not {'budget_usd', 'cost_effectiveness', 'trajectory'} & defaults.keys()


def test_null_cost_selector_is_not_confused_with_an_absent_option():
    """Keep explicit null invalid while allowing optional settings to be omitted."""
    metrics = parse_metrics(config()['metrics'])
    assert validate_analysis_criteria(parse_analysis_options({}), metrics, []) is None
    parsed = parse_analysis_options({'cost_effectiveness': None})
    assert 'cost_effectiveness' in parsed
    with pytest.raises(ValueError, match='objective'):
        validate_analysis_criteria(parsed, metrics, [])
    with pytest.raises(ValueError, match='budget_usd'):
        parse_analysis_options({'budget_usd': None})


@pytest.mark.parametrize('options, message', [
    ({'analysis_mode': 'unavailable'}, 'analysis_mode'),
    ({'analysis_mode': True}, 'analysis_mode'),
    ({'trajectory': None}, 'analysis_mode: records'),
    ({'budget_usd': None}, 'budget_usd'),
    ({'budget_usd': -1}, 'budget_usd'),
    ({'budget_usd': True}, 'budget_usd'),
    ({'budget_usd': float('inf')}, 'budget_usd'),
    ({'objectives': None}, 'objectives'),
    ({'objectives': {}}, 'objectives'),
    ({'scientific_comparability_confirmed': 'true'}, 'scientific_comparability_confirmed'),
    ({'scientific_comparability_confirmed': 1}, 'scientific_comparability_confirmed'),
    ({'pareto_significant_digits': 0}, 'pareto_significant_digits'),
    ({'pareto_significant_digits': 18}, 'pareto_significant_digits'),
    ({'pareto_significant_digits': True}, 'pareto_significant_digits'),
    ({'pareto_significant_digits': None}, 'pareto_significant_digits'),
])
def test_study_and_standalone_reject_invalid_controls_before_result_access(tmp_path, options, message):
    """Apply the same cheap option checks before output creation or result reads.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated study inputs, analysis document and nonexistent output locations.
    options : dict
        Invalid common controls supplied through each public configuration route.
    message : str
        Expected input-field explanation in both validation failures.
    """
    study, document, _ = _study(tmp_path)
    document['analysis'] = options
    study.write_text(yaml.safe_dump(document), encoding='utf-8')
    study_output = tmp_path / 'study_output'
    with pytest.raises(ValueError, match=message):
        prepare_study(study, study_output)
    assert not study_output.exists()

    # Resolving this source would fail. Invalid controls must be rejected first.
    analysis = tmp_path / 'analysis.yaml'
    analysis.write_text(yaml.safe_dump(dict(schema_version=1,
        strategies=[dict(name='one', results_dir='missing_results')], **options)), encoding='utf-8')
    output = tmp_path / 'new_report_directory' / 'report.json'
    with pytest.raises(ValueError, match=message):
        analyze_strategies(analysis, output)
    assert not output.parent.exists()


def test_study_analysis_block_rejects_document_level_targets(tmp_path):
    """Keep study targets in evaluation YAML while standalone documents own theirs.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated study inputs with an invalid nested document field.
    """
    study, document, _ = _study(tmp_path)
    document['analysis']['targets'] = []
    study.write_text(yaml.safe_dump(document), encoding='utf-8')
    output = tmp_path / 'study_output'
    with pytest.raises(ValueError, match='analysis options: missing or unknown fields'):
        prepare_study(study, output)
    assert not output.exists()


def test_numerical_modules_do_not_reexport_removed_configuration_functions():
    """Expose moved parsers only through their canonical configuration owner."""
    from basin_bmp_sim.analysis import attributed_response_grids, attributed_trajectories, objectives

    assert not hasattr(objectives, 'parse_targets')
    assert not hasattr(objectives, 'validate_objective')
    assert not hasattr(attributed_trajectories, 'parse_trajectory')
    assert not hasattr(attributed_response_grids, 'parse_grids')
