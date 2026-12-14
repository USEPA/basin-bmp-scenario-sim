"""GIS ingestion and export use synthetic data in temporary directories."""
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3

import pytest
import yaml

from basin_bmp_sim.execution.generate_inventory import generate_inventories
from basin_bmp_sim.outputs.inventories import inventory_source
from basin_bmp_sim.config.parcel_source import resolve_parcel_source
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy


@pytest.fixture
def source(tmp_path):
    """Write a GeoPackage landscape with explicit eligibility and weights.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.

    Returns
    -------
    tuple
        Fixture values in the order ``package``, ``config``, ``cfg``.
    """
    package = tmp_path / 'landscape.gpkg'
    with closing(sqlite3.connect(package)) as c:
        c.executescript('''
            CREATE TABLE gpkg_contents(table_name TEXT, data_type TEXT);
            CREATE TABLE parcels(pid TEXT, area_ha REAL, perim_m REAL);
            INSERT INTO parcels VALUES ('003', 3, 600), ('001', 2, 400), ('002', 4, 800);
            CREATE TABLE eligibility(pid TEXT, cps INTEGER);
            INSERT INTO eligibility VALUES ('002', 656), ('001', 340);
            CREATE TABLE weights(pid TEXT, value REAL);
            INSERT INTO weights VALUES ('003', 0), ('002', 1), ('001', 1);
            CREATE TABLE parcel_down(pid TEXT, pid_down TEXT);
            INSERT INTO parcel_down VALUES ('003', '002'), ('001', '002');
        ''')
        c.commit()
    cfg = {'schema_version': 1, 'base_seed': 42, 'n_realizations': 3, 'max_placements': 2,
           'practices': [{'cps': 340, 'weight': 1}, {'cps': 656, 'weight': 1, 'design_family': 'wetland'}],
           'parcel_source': {'path': package.name, 'eligibility_table': 'eligibility',
                             'weight_table': 'weights', 'downstream_table': 'parcel_down'}}
    config = tmp_path / 'strategy.yaml'
    config.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    return package, config, cfg


def test_resolved_domain_and_export(source, tmp_path):
    """Verify resolved domain and export.

    Parameters
    ----------
    source : object
        Input source read, copied or compared by the helper.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    package, config, cfg = source
    original = package.read_bytes()
    resolved = resolve_parcel_source(cfg, config.parent)
    assert [p['pid'] for p in resolved['parcels']] == ['001', '002', '003']
    assert resolved['parcels'][2] == {'pid': '003', 'area_ha': 3, 'perim_m': 600,
                                       'weight': 0, 'eligible_cps': [], 'downstream_pid': '002'}
    assert resolved['parcels'][1]['downstream_pid'] is None
    output = tmp_path / 'run'
    manifest = json.loads(generate_inventories(config, output, gis_tables=True).read_text())
    assert manifest['status'] == 'complete'
    assert manifest['parcel_source']['path'] == str(package)
    assert set(manifest['gis_table_sha256']) == {'placements.csv', 'treatments.csv'}
    assert yaml.safe_load((output / 'resolved_strategy.yaml').read_text()) == resolved
    assert package.read_bytes() == original
    assert (output / 'strategy.yaml').read_bytes() == config.read_bytes()
    for i, seed in enumerate(BMPStrategy(resolved).worker_seeds(), 1):
        assert json.loads((output / f'inventory_{i}.json').read_text()) == BMPStrategy(resolved).generate(i, seed)
    with (output / 'placements.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and {r['pid'] for r in rows} == {'001', '002'}
    assert all(r['cost_usd'] == '' for r in rows)
    with (output / 'treatments.csv').open(newline='', encoding='utf-8') as f:
        treatments = list(csv.DictReader(f))
    expected = {(str(i), str(p['placement_id']), p['pid'], t['pid'], t['fraction'])
                for i in range(1, 4) for p in json.loads((output / f'inventory_{i}.json').read_text())['placements']
                for t in p['design']['treated']}
    assert {(r['realization_id'], r['placement_id'], r['host_pid'], r['pid'], float(r['fraction'])) for r in treatments} == expected
    package.unlink()  # Completed physical inventories need no original database.
    inventory_source(output)
    replay = tmp_path / 'replay'
    generate_inventories(output / 'resolved_strategy.yaml', replay)
    assert all((replay / f'inventory_{i}.json').read_bytes() == (output / f'inventory_{i}.json').read_bytes() for i in range(1, 4))
    (output / 'resolved_strategy.yaml').write_text('altered')
    with pytest.raises(ValueError, match='Resolved inventory strategy hash mismatch'):
        inventory_source(output)


@pytest.mark.parametrize('sql,match', [
    ("INSERT INTO parcels VALUES ('001', 2, 400)", 'Duplicate parcel'),
    ("INSERT INTO eligibility VALUES ('001', 340)", 'duplicate eligibility'),
    ("INSERT INTO eligibility VALUES ('unknown', 340)", 'unknown parcel'),
    ("INSERT INTO eligibility VALUES ('001', 9999)", 'unknown eligible CPS'),
    ("DELETE FROM weights WHERE pid='003'", 'one weight per parcel'),
    ("INSERT INTO weights VALUES ('003', 1)", 'duplicate weight'),
    ("INSERT INTO parcel_down VALUES ('003', '001')", 'duplicate downstream'),
    ("INSERT INTO parcel_down VALUES ('002', '003')", 'cycle'),
    ("UPDATE parcel_down SET pid_down='unknown'", 'unknown parcel'),
    ("UPDATE parcels SET area_ha=0", 'positive'),
    ("ALTER TABLE parcels RENAME COLUMN perim_m TO other", 'missing columns'),
])
def test_invalid_database_rows(source, sql, match):
    """Verify invalid database rows.

    Parameters
    ----------
    source : object
        Input source read, copied or compared by the helper.
    sql : str
        Sql selected by the parameterized test.
    match : str
        Pattern expected in the reported error or diagnostic text.
    """
    package, config, cfg = source
    with closing(sqlite3.connect(package)) as c:
        c.execute(sql)
        c.commit()
    with pytest.raises(ValueError, match=match):
        BMPStrategy(resolve_parcel_source(cfg, config.parent))


def test_explicit_default_eligibility_and_no_weights(source):
    """Verify explicit default eligibility and no weights.

    Parameters
    ----------
    source : object
        Input source read, copied or compared by the helper.
    """
    _, config, cfg = source
    cfg['parcel_source'].pop('eligibility_table')
    cfg['parcel_source'].pop('weight_table')
    cfg['parcel_source']['default_eligible_cps'] = [340]
    resolved = resolve_parcel_source(cfg, config.parent)
    assert all(p['weight'] == 1 and p['eligible_cps'] == [340] for p in resolved['parcels'])
    cfg['parcel_source'].pop('downstream_table')
    with pytest.raises(ValueError, match='downstream_pid'):
        BMPStrategy(resolve_parcel_source(cfg, config.parent))
    cfg['parcel_source']['eligibility_table'] = 'eligibility'
    with pytest.raises(ValueError, match='exactly one'):
        resolve_parcel_source(cfg, config.parent)


def test_source_overlap_and_active_journal(source, tmp_path):
    """Verify source overlap and active journal.

    Parameters
    ----------
    source : object
        Input source read, copied or compared by the helper.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    package, config, _ = source
    with pytest.raises(ValueError, match='overlap'):
        generate_inventories(config, package)
    with pytest.raises(ValueError, match='overlap'):
        generate_inventories(config, Path(str(package) + '-wal'))
    with closing(sqlite3.connect(package)) as c:
        c.execute('PRAGMA journal_mode=WAL')
        c.execute("UPDATE weights SET value=2 WHERE pid='001'")
        c.commit()
        with pytest.raises(ValueError, match='active WAL or journal'):
            generate_inventories(config, tmp_path / 'run')
    assert not (tmp_path / 'run').exists()


def test_mutation_invalidates_completion(source, tmp_path, monkeypatch):
    """Verify mutation invalidates completion.

    Parameters
    ----------
    source : object
        Input source read, copied or compared by the helper.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    package, config, _ = source
    generate = BMPStrategy.generate
    def changed(self, *args):
        """Change a source asset during execution to exercise integrity checks.

        Parameters
        ----------
        self : BMPStrategy
            Strategy instance whose generation method is temporarily patched.
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.

        Returns
        -------
        object
            Constructed or selected ``result`` fixture value.
        """
        result = generate(self, *args)
        with closing(sqlite3.connect(package)) as c:
            c.execute("UPDATE weights SET value=value+1 WHERE pid='001'")
            c.commit()
        return result
    monkeypatch.setattr(BMPStrategy, 'generate', changed)
    with pytest.raises(ValueError, match='Parcel source changed'):
        generate_inventories(config, tmp_path / 'run')
    assert json.loads((tmp_path / 'run/run_manifest.json').read_text())['status'] == 'incomplete'


@pytest.mark.parametrize('filename,message', [
    ('treatments.csv', 'Exported inventory files changed'),
    ('resolved_strategy.yaml', 'Resolved strategy changed'),
])
def test_changed_staged_files_prevent_publication(source, tmp_path, monkeypatch, filename, message):
    """Verify changed staged files prevent publication.

    Parameters
    ----------
    source : object
        Input source read, copied or compared by the helper.
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    filename : str
        Path used for the filename fixture or test output.
    message : str
        Diagnostic message or expected error text for the test case.
    """
    from basin_bmp_sim.execution import generate_inventory

    _, config, _ = source
    output = tmp_path / 'run'
    stage = generate_inventory.stage_inventory_ensemble

    def alter_staged_file(*args, **kwargs):
        """Change a staged output before its final integrity verification.

        Parameters
        ----------
        *args : tuple
            Positional arguments accepted by the fixture or patched callable.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.

        Returns
        -------
        object
            Constructed or selected ``staged`` fixture value.
        """
        staged = stage(*args, **kwargs)
        with (output / filename).open('ab') as file:
            file.write(b'changed\n')
        return staged

    monkeypatch.setattr(generate_inventory, 'stage_inventory_ensemble', alter_staged_file)
    with pytest.raises(ValueError, match=message):
        generate_inventories(config, output, gis_tables=True)
    assert json.loads((output / 'run_manifest.json').read_bytes())['status'] == 'incomplete'


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("source_crs,text_pid", [
    ("EPSG:26917", None), ("EPSG:4326", None), ("EPSG:26917", "0002"),
])
def test_geometry_dimensions_and_pid(tmp_path, source_crs, text_pid):
    """Verify geometry dimensions and PID.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    source_crs : str
        Source crs selected by the parameterized test.
    text_pid : None or str
        Text pid selected by the parameterized test.
    """
    fiona = pytest.importorskip('fiona')
    pyproj = pytest.importorskip('pyproj')
    pytest.importorskip('shapely')
    path = tmp_path / 'geometry.gpkg'
    ring = [(500000, 4300000), (500100, 4300000), (500100, 4300100),
            (500000, 4300100), (500000, 4300000)]
    to_source = pyproj.Transformer.from_crs('EPSG:26917', source_crs, always_xy=True)
    ring = [to_source.transform(x, y) for x, y in ring]
    # A single surviving feature has FID 2, or carries a distinct text PID.
    schema = {'geometry': 'Polygon', 'properties': {'pid': 'str'} if text_pid else {}}
    with fiona.open(path, 'w', driver='GPKG', layer='parcels', crs=source_crs,
                    schema=schema, FID='fid' if text_pid else 'pid') as layer:
        polygon = {'type': 'Polygon', 'coordinates': [ring]}
        if text_pid:
            layer.write({'geometry': polygon, 'properties': {'pid': text_pid}})
        else:
            layer.write({'geometry': polygon, 'properties': {}})
            layer.write({'geometry': polygon, 'properties': {}})
    if text_pid is None:
        with closing(sqlite3.connect(path)) as db:
            db.execute('DELETE FROM parcels WHERE pid = 1')
            db.commit()
    cfg = {'parcel_source': {'path': path.name, 'geometry_crs': 'EPSG:26917', 'default_eligible_cps': [340]}}
    row, = resolve_parcel_source(cfg, tmp_path)['parcels']
    assert row['pid'] == (text_pid or '2')
    assert row['area_ha'] == pytest.approx(1) and row['perim_m'] == pytest.approx(400)
    cfg['parcel_source']['geometry_crs'] = 'EPSG:4326'
    with pytest.raises(ValueError, match='projected CRS'):
        resolve_parcel_source(cfg, tmp_path)


def test_domain_clipping_matches_native_dimensions_and_filters_edges(tmp_path):
    """Verify domain clipping matches native dimensions and filters edges.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    import geopandas as gpd
    from shapely.geometry import box
    import logging
    from basin_bmp_sim.config.annual.spatial import _load_domain, _load_parcels
    package = tmp_path / 'parcels.gpkg'
    boundary = tmp_path / 'boundary.gpkg'
    gpd.GeoDataFrame({'pid':[1,2,3]}, geometry=[box(0,0,100,100), box(100,0,200,100),
        box(200,0,300,100)], crs='EPSG:5070').to_file(package, layer='parcels', engine='pyogrio', FID='pid')
    gpd.GeoDataFrame(geometry=[box(50,-10,190,110)], crs='EPSG:5070').to_file(boundary, layer='domain')
    with closing(sqlite3.connect(package)) as db:
        db.executescript('CREATE TABLE parcel_down(pid INTEGER,pid_down INTEGER);'
                         'INSERT INTO parcel_down VALUES (1,2),(2,3);')
        db.commit()
    strategy = {'parcel_source':{'path':package.name, 'domain_path':boundary.name,
                                 'downstream_table':'parcel_down','default_eligible_cps':[340]}}
    resolved = resolve_parcel_source(strategy,tmp_path)
    assert resolved['complete_landscape'] is True
    rows = resolved['parcels']
    assert [r['pid'] for r in rows] == ['1','2']
    assert [r['downstream_pid'] for r in rows] == ['2',None]
    assert [r['area_ha'] for r in rows] == pytest.approx([.5,.9])
    native = {'domain':str(boundary),'parcels':str(package)}
    logger = logging.getLogger(__name__)
    frame = _load_parcels(native,_load_domain(native,logger),logger)
    assert {str(r.pid):(r.area_ha,r.perim_m) for r in frame.itertuples()} == {
        r['pid']:(r['area_ha'],r['perim_m']) for r in rows}
