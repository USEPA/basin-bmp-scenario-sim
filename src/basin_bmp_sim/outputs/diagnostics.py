"""Export verified model diagnostic tables from completed shared-engine results."""
from __future__ import annotations

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from basin_bmp_sim.common.json_io import canonical_json, write_json
from basin_bmp_sim.common.provenance import _file_content_sha256


def diagnostic_tables(records):
    """Attach scientific grid identities to every retained diagnostic table row.

    Parameters
    ----------
    records : sequence of dict
        Complete validated scientific records. Every record must contain the
        diagnostics requested by its evaluation configuration.

    Returns
    -------
    dict of str to list of dict
        Table names mapped to flattened rows. Evaluation coordinates use an
        ``evaluation.`` prefix; model columns use ``diagnostic.`` to avoid
        collisions. Nested JSON cell values retain their full contents.

    Raises
    ------
    ValueError
        Any evaluation lacks complete retained diagnostics.
    """
    tables = {}
    for record in records:
        if 'diagnostics' not in record:
            raise ValueError('Diagnostic export requires diagnostics for every evaluated record')
        details = record['diagnostics']
        identity = {
            'evaluation.inventory_id': record['realization_id'],
            'evaluation.parameter_set_id': record.get('parameter_set_id', 1),
            'evaluation.replicate_id': record.get('replicate_id', 1),
            'evaluation.model': details['model'],
        }
        for name, rows in details['tables'].items():
            target = tables.setdefault(name, [])
            for position, row in enumerate(rows, 1):
                target.append({**identity, 'evaluation.table_row': position,
                               **{f'diagnostic.{key}': value for key, value in row.items()}})
    return tables


def write_diagnostic_tables(output_dir, sources):
    """Publish separate CSV diagnostic tables and an index with source identities.

    Parameters
    ----------
    output_dir : str or pathlib.Path
        New destination directory already checked against all protected inputs.
    sources : sequence of dict
        Validated export bundles containing strategy ``name``, ``results_dir``,
        ``results_manifest_sha256`` and the ``tables`` from diagnostic_tables.

    Returns
    -------
    pathlib.Path
        Published index documenting strategy/table names, filenames, row counts,
        column names, content digests and completed source identities.
    """
    destination = Path(output_dir)
    if destination.exists():
        raise ValueError('Diagnostic output must be a new directory')
    destination.parent.mkdir(parents=True, exist_ok=True)
    index = {'schema_version': 1, 'kind': 'bmp_diagnostic_tables', 'sources': []}
    with TemporaryDirectory(prefix='.diagnostic-export-', dir=destination.parent) as temporary:
        staging = Path(temporary) / 'tables'
        staging.mkdir()
        for number, source in enumerate(sources, 1):
            entry = {key: source[key] for key in ('name', 'results_dir', 'results_manifest_sha256')}
            entry['tables'] = []
            for table_number, (name, rows) in enumerate(sorted(source['tables'].items()), 1):
                columns = sorted({key for row in rows for key in row})
                filename = f'strategy_{number:04d}_table_{table_number:04d}.csv'
                path = staging / filename
                with path.open('w', encoding='utf-8', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=columns)
                    writer.writeheader()
                    for row in rows:
                        writer.writerow({key: canonical_json(value) if isinstance(value, (dict, list)) else value
                                         for key, value in row.items()})
                entry['tables'].append({'name': name, 'file': filename, 'n_rows': len(rows),
                                        'columns': columns, 'sha256': _file_content_sha256(path)})
            index['sources'].append(entry)
        write_json(staging / 'index.json', index)
        staging.rename(destination)
    return destination / 'index.json'
