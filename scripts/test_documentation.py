"""Opt-in release checks against the maintained guides and bundled examples.

Run from the repository root: python -m pytest scripts/test_documentation.py.
These checks intentionally depend on repository data, unlike ordinary tests.
"""
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EXAMPLES = ROOT / "examples/east_fork"
MODEL_CONFIGS = sorted(EXAMPLES.glob("*/*/formulation.yaml"))


def test_documentation_local_links_exist():
    """Verify documentation local links exist."""
    paths = [ROOT / "readme.md", ROOT / "contributing.md",
             *DOCS.rglob("*.md"), *(ROOT / "examples").rglob("*.md")]
    missing = []
    for path in paths:
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            base = target.split("#", 1)[0]
            if not base or re.match(r"\w+://|mailto:", base):
                continue
            if not (path.parent / base).exists():
                missing.append(f"{path.relative_to(ROOT)}: {target}")
    assert not missing, "\n".join(missing)


def test_independent_documentation_has_no_history():
    """Verify independent documentation has no history."""
    assert not (DOCS / "history").exists()
    assert not (DOCS / "documentation_revision_plan.md").exists()
    assert not list(DOCS.rglob("phase[0-9]*.md"))
    assert not list(DOCS.rglob("architecture_refactor*.md"))
    for path in [ROOT / "readme.md", *DOCS.rglob("*.md")]:
        assert not re.search(r"\]\([^)]*(?:history/|documentation_revision_plan\.md)",
                             path.read_text(encoding="utf-8"))


def test_independent_tutorial(tmp_path):
    """Verify independent tutorial.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    from hashlib import sha256
    import json
    from basin_bmp_sim.execution.generate_inventory import generate_inventories
    from basin_bmp_sim.execution.stream_inventory import stream_ensemble
    from basin_bmp_sim.outputs.streaming import iter_retained_evaluations

    example = ROOT / "examples/independent"
    inventories = tmp_path / "inventories"
    manifest = generate_inventories(example / "strategy.yaml", inventories)
    source = json.loads(manifest.read_text(encoding="utf-8"))
    assert source["status"] == "complete"
    assert source["completed_realizations"] == 12
    inventory_hashes = {
        i: sha256((inventories / f"inventory_{i}.json").read_bytes()).hexdigest()
        for i in range(1, 13)
    }
    manifests = {}
    for filename, output, count in [("evaluation.yaml", "evaluation", 12),
                                    ("parameter_perturbation.yaml", "parameter_perturbation", 36),
                                    ("experiment.yaml", "experiment", 144)]:
        path = stream_ensemble(inventories, example / filename, tmp_path / output,
                               source_kind="inventory", retention="detailed")
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["status"] == "complete"
        assert result["completed_inventories"] == 12
        assert result["completed_evaluations"] == count
        records = list(iter_retained_evaluations(path.parent))
        assert len(records) == count
        assert {row["realization_id"] for row in records} == set(inventory_hashes)
        assert all(row["inventory_sha256"] == inventory_hashes[row["realization_id"]]
                   for row in records)
        manifests[filename] = result
        summary = json.loads((path.parent / "summary.json").read_text(encoding="utf-8"))
        assert summary["bmp_count"]["n"] == 12
        assert summary["decisions"]["targets"]["recharge_goal"]["n"] == count
    assert manifests["parameter_perturbation.yaml"]["sampled_parameters"] == manifests["experiment.yaml"]["sampled_parameters"]
    assert json.loads(manifest.read_text(encoding="utf-8")) == source
    from basin_bmp_sim.execution.analyze_inventory import analyze_strategies
    import yaml
    analysis = yaml.safe_load((example / "analysis.yaml").read_text(encoding="utf-8"))
    analysis["strategies"][0] = {"name": "illustrative_strategy", "results_dir": "experiment"}
    config_path = tmp_path / "analysis.yaml"
    config_path.write_text(yaml.safe_dump(analysis), encoding="utf-8")
    report_path = analyze_strategies(config_path, tmp_path / "decision_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))["strategies"][0]
    assert report["evaluated_implementation"]["n_inventories"] == 12
    assert report["decisions"]["n_evaluations"] == 144
    assert len(report["decisions_by_parameter_set"]) == 3



@pytest.mark.parametrize("path", MODEL_CONFIGS, ids=lambda p: str(p.relative_to(EXAMPLES)))
def test_example_configuration_is_documented_and_valid(path):
    """Verify example configuration is documented and valid.

    Parameters
    ----------
    path : object
        Filesystem location read or written by the helper.
    """
    from basin_bmp_sim.common.io import read_config
    from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths, validate_config

    guide = (ROOT / "examples/east_fork/readme.md").read_text(encoding="utf-8")
    assert path.relative_to(EXAMPLES).as_posix() in guide
    cfg = normalize_config(read_config(path))
    resolve_config_paths(cfg, path)
    validate_config(cfg)
    assert cfg["manure_loading"]["method"] == "mass_based"
    assert cfg["feedlot_bmp_cps"] == [313]
    assert Path(cfg["manure_loading"]["excretion_factors"]).is_file()
    for key in ("domain", "parcels", "outlets", "huc_parameters", "bmp_efficiency",
                "animal_operations"):
        if cfg.get(key):
            assert Path(cfg[key]).is_file(), f"{path.name}: {key}"


def test_east_fork_standalone_geopackage(tmp_path):
    """Real-data GIS smoke test, intentionally outside the ordinary suite.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    import json
    import yaml
    pytest.importorskip('fiona')
    pytest.importorskip('shapely')
    pytest.importorskip('pyproj')
    from basin_bmp_sim.execution.generate_inventory import generate_inventories

    output = tmp_path / 'gis_run'
    path = generate_inventories(ROOT / 'examples/east_fork/statistical/deterministic/strategies/cover_20.yaml', output, gis_tables=True)
    manifest = json.loads(path.read_text(encoding='utf-8'))
    assert manifest['status'] == 'complete' and manifest['completed_realizations'] == 12
    resolved = yaml.safe_load((output / 'resolved_strategy.yaml').read_text(encoding='utf-8'))
    assert len(resolved['parcels']) > 1000
    assert all(p['area_ha'] > 0 and p['perim_m'] > 0 for p in resolved['parcels'])
    assert set(manifest['gis_table_sha256']) == {'placements.csv', 'treatments.csv'}
    assert all(json.loads(p.read_text(encoding='utf-8'))['bmp_count'] == 20
               for p in output.glob('inventory_*.json'))


def test_independent_study_commands(tmp_path):
    """Verify independent study commands.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    import json
    import shlex
    import shutil
    import subprocess
    import sysconfig
    from basin_bmp_sim.outputs.streaming import iter_retained_evaluations

    example = tmp_path / 'examples' / 'independent'
    shutil.copytree(ROOT / 'examples' / 'independent', example)
    guide = (example / 'readme.md').read_text(encoding='utf-8')
    commands = [shlex.split(line) for line in guide.splitlines()
                if line.startswith(('basin-bmp-run ', 'basin-bmp-report '))]
    assert [args[0] for args in commands] == ['basin-bmp-run', 'basin-bmp-report']
    for program, *args in commands:
        executable = shutil.which(program, path=sysconfig.get_path('scripts')) or shutil.which(program)
        assert executable, f'Install the project to run {program}'
        subprocess.run([executable, *args], cwd=tmp_path, check=True)

    study = tmp_path / 'outputs' / 'independent_study'
    assert json.loads((study / 'study_manifest.json').read_bytes())['status'] == 'complete'
    stream = study / 'runs' / 'illustrative_strategy'
    manifest = json.loads((stream / 'run_manifest.json').read_bytes())
    assert manifest['completed_evaluations'] == 144
    assert not list(iter_retained_evaluations(stream))

    report = study / 'report'
    assert json.loads((report / 'report_manifest.json').read_bytes())['status'] == 'complete'
    strategy, = json.loads((report / 'decision_report.json').read_bytes())['strategies']
    assert strategy['evaluated_implementation']['n_inventories'] == 12
    assert strategy['decisions']['targets']['recharge_goal']['n'] == 144
    figures = report / 'figures'
    plots = json.loads((figures / 'plot_index.json').read_bytes())['plots']
    assert plots and all((figures / plot['file']).is_file() for plot in plots)


def test_canonical_east_fork_studies(tmp_path):
    """Verify canonical east fork studies.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    from basin_bmp_sim.config.study import prepare_study
    from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths
    from basin_bmp_sim.common.io import read_config
    import yaml
    assert len(MODEL_CONFIGS) == 4
    assert not (EXAMPLES / 'inputs').exists()
    assert not (EXAMPLES / 'studies').exists()
    assert not (EXAMPLES / 'shared').exists()
    for p in MODEL_CONFIGS:
        cfg = normalize_config(read_config(p))
        resolve_config_paths(cfg, p)
        _, _, plan, assets, _ = prepare_study(p.parent / 'study.yaml', (tmp_path / p.parent.parent.name / p.parent.name).resolve())
        assert Path(cfg['animal_operations']) in assets.values()
        assert Path(cfg['manure_loading']['excretion_factors']) in assets.values()
        ev = yaml.safe_load((p.parent / 'evaluation.yaml').read_text())
        assert ev['parameters']['feedlot_practice_codes'] == [313]
        if p.parent.name == 'deterministic':
            assert ev['experiment']['parameter_sets'] == ev['experiment']['replicates'] == 1
            assert cfg['bmp_fail_rate'] == 0
            assert 'bmp_fail_rate' not in ev['parameters']


@pytest.mark.parametrize("path", MODEL_CONFIGS, ids=lambda p: str(p.relative_to(EXAMPLES)))
def test_east_fork_parameterization_is_portable(path, tmp_path):
    """A copied parameterization contains all inputs needed by its primary study.

    Parameters
    ----------
    path : object
        Filesystem location read or written by the helper.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    import shutil
    from basin_bmp_sim.common.io import read_config
    from basin_bmp_sim.config.annual.settings import normalize_config, resolve_config_paths, validate_config
    from basin_bmp_sim.config.study import prepare_study

    local = tmp_path / "parameterization"
    shutil.copytree(path.parent, local)
    model = local / "formulation.yaml"
    cfg = normalize_config(read_config(model))
    resolve_config_paths(cfg, model)
    validate_config(cfg)
    for key in ("domain", "parcels", "outlets", "huc_parameters", "bmp_efficiency",
                "animal_operations"):
        if cfg.get(key):
            asset = Path(cfg[key]).resolve(strict=True)
            assert asset.is_relative_to(local), key
    excretion = Path(cfg["manure_loading"]["excretion_factors"]).resolve(strict=True)
    assert excretion.is_relative_to(local)
    _, _, plan, assets, _ = prepare_study(local / "study.yaml", tmp_path / "output")
    assert all(asset.is_relative_to(local) for asset in assets.values())
    for key in ("domain", "parcels", "outlets", "animal_operations"):
        assert assets[f"evaluation:{key}"] == Path(cfg[key])
    assert assets["evaluation:manure_loading.excretion_factors"] == excretion
    assert (local / "reference/BMP Efficiency References Doc 082023.pdf").is_file()
