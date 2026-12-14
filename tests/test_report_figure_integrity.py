"""Completed study reports bind the actual figure bytes and their source report."""
import json

import pytest
import yaml

from basin_bmp_sim.analysis.reporting import inventory_figures
from basin_bmp_sim.execution import study
from test_study import _study


@pytest.mark.parametrize('change', ['figure_bytes', 'missing_digest', 'report_identity'])
def test_changed_plot_artifacts_prevent_report_completion(tmp_path, monkeypatch, change):
    """Reject altered plotted output before publishing a completed report marker.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated study and report output locations.
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing the renderer with a post-render mutation wrapper.
    change : str
        Figure or index mutation made after rendering and before completion.
    """
    pytest.importorskip('matplotlib')
    configuration, _, _ = _study(tmp_path)
    root = tmp_path/'study-results'
    study.run_study(configuration, root)
    render = inventory_figures.plot_report

    def changed_plots(*args, **kwargs):
        """Alter one completed plot artifact before returning its index.

        Parameters
        ----------
        *args : object
            Positional renderer arguments from study reporting.
        **kwargs : object
            Plot selection options from the study plan.

        Returns
        -------
        pathlib.Path
            Plot index referencing the deliberately inconsistent artifacts.
        """
        index_path = render(*args, **kwargs)
        index = json.loads(index_path.read_text(encoding='utf-8'))
        assert index['plots']
        if change == 'figure_bytes':
            figure = index_path.parent/index['plots'][0]['file']
            figure.write_bytes(figure.read_bytes() + b'\n<!-- changed after rendering -->\n')
        elif change == 'missing_digest':
            del index['plots'][0]['sha256']
            index_path.write_text(json.dumps(index), encoding='utf-8')
        else:
            index['report_sha256'] = '0' * 64
            index_path.write_text(json.dumps(index), encoding='utf-8')
        return index_path

    monkeypatch.setattr(inventory_figures, 'plot_report', changed_plots)
    with pytest.raises(ValueError, match='Figure differs|Plot index does not match'):
        study.report_study(root)
    assert not (root/'report'/'report_manifest.json').exists()


@pytest.mark.parametrize('change', [None, 'csv_bytes', 'source_identity', 'unsafe_path', 'missing_digest'])
def test_diagnostic_export_identity_is_verified_before_report_completion(tmp_path, monkeypatch, change):
    """Bind actual diagnostic CSV contents and sources before marking completion.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated study and report output locations.
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing plotting with a post-export mutation wrapper.
    change : str or None
        Export mutation to reject, or None for an unchanged successful export.
    """
    pytest.importorskip('matplotlib')
    configuration, specification, evaluation = _study(tmp_path)
    evaluation.update(factory='diagnostic_evaluator_fixture:create_evaluator', diagnostics=True)
    (tmp_path/'evaluation.yaml').write_text(yaml.safe_dump(evaluation), encoding='utf-8')
    specification['execution']['retention'] = 'detailed'
    specification['analysis']['analysis_mode'] = 'records'
    configuration.write_text(yaml.safe_dump(specification), encoding='utf-8')
    root = tmp_path/'study-results'
    study.run_study(configuration, root)
    render = inventory_figures.plot_report

    def changed_diagnostics(report_path, output_dir, **options):
        """Alter an exported CSV or its index after rendering.

        Parameters
        ----------
        report_path : pathlib.Path
            Completed decision report containing its diagnostic export link.
        output_dir : pathlib.Path
            Figure output directory supplied by study reporting.
        **options : object
            Plot selections forwarded to the actual renderer.

        Returns
        -------
        pathlib.Path
            Unchanged figure index, after any requested diagnostic mutation.
        """
        plot_index = render(report_path, output_dir, **options)
        index_path = report_path.parent/'diagnostics'/'index.json'
        index = json.loads(index_path.read_text(encoding='utf-8'))
        table = index['sources'][0]['tables'][0]
        if change == 'csv_bytes':
            path = index_path.parent/table['file']
            path.write_bytes(path.read_bytes() + b'changed after export\n')
        elif change == 'source_identity':
            index['sources'][0]['results_manifest_sha256'] = '0' * 64
        elif change == 'unsafe_path':
            table['file'] = '../outside.csv'
        elif change == 'missing_digest':
            del table['sha256']
        if change in ('source_identity', 'unsafe_path', 'missing_digest'):
            index_path.write_text(json.dumps(index), encoding='utf-8')
        return plot_index

    monkeypatch.setattr(inventory_figures, 'plot_report', changed_diagnostics)
    if change is None:
        manifest = json.loads(study.report_study(root, diagnostics=True).read_text(encoding='utf-8'))
        assert manifest['status'] == 'complete'
        assert 'diagnostics/index.json' in manifest['diagnostics_sha256']
        assert any(name.endswith('.csv') for name in manifest['diagnostics_sha256'])
    else:
        with pytest.raises(ValueError, match='[Dd]iagnostic'):
            study.report_study(root, diagnostics=True)
        assert not (root/'report'/'report_manifest.json').exists()
