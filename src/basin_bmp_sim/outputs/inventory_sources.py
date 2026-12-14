"""Read reusable physical inventories from verified completed run artifacts.

Sources retain their original identifiers, physical seeds, designs and costs.
Opening a source never invokes the generator or resolves its original GIS and
cost inputs. Descriptors contain no open files or database connections and can
therefore be passed to spawned evaluator processes.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import re
import sqlite3

from basin_bmp_sim.common.money import inventory_cost_usd
from basin_bmp_sim.common.io import decode_yaml
from basin_bmp_sim.common.json_io import decode_json
from basin_bmp_sim.common.provenance import (
    _require_stable_database, read_verified_bytes, source_file_sha256,
)
from basin_bmp_sim.common.validation import finite, integer, list_value, text
from basin_bmp_sim.domain.inventory import validate_design_dimensions, validate_inventory
from basin_bmp_sim.domain.landscape import landscape_fingerprint, normalize_landscape_id
from basin_bmp_sim.domain.parcel_graph import immediate_upstream_indices, validate_acyclic_downstream_map
from basin_bmp_sim.domain.practices import design_family
from basin_bmp_sim.outputs.inventories import _inventory_manifest, inventory_filename, read_inventory
from basin_bmp_sim.outputs.streaming import CompletedStream, open_completed_stream


@dataclass(frozen=True)
class SavedInventorySource:
    """Spawn-safe description of immutable, individually readable inventories.

    Attributes
    ----------
    root : pathlib.Path
        Resolved source directory to protect from output writes.
    kind : {'standalone', 'streaming'}
        Physical artifact storage layout.
    ids : tuple of int
        Available original realization IDs, in ascending order.
    resolved_strategy : dict
        Self-contained parcel, practice and feature snapshot used for summaries.
    strategy_bytes : bytes
        Original strategy configuration bytes retained by the source run.
    seed_policy : str
        Recorded physical inventory seed policy; no physical draws are repeated.
    landscape_sha256 : str
        Verified identity of the snapshot's parcel landscape.
    identity : dict
        Manifest and artifact digests used for checkpoint provenance and guards.
    inventory_digests : dict of int to str
        Original inventory identities, including source-specific serialization
        when recorded by the producing run.
    """

    root: Path
    kind: str
    ids: tuple[int, ...]
    resolved_strategy: dict
    strategy_bytes: bytes
    seed_policy: str
    landscape_sha256: str
    identity: dict
    inventory_digests: dict[int, str]
    _payload_digests: dict[int, str] = field(repr=False)
    _domain: dict = field(repr=False)

    def select_ids(self, requested=None) -> tuple[int, ...]:
        """Select available original IDs without renumbering a retained subset.

        Parameters
        ----------
        requested : iterable of int or None, optional
            Distinct positive inventory IDs; None selects every available record.

        Returns
        -------
        tuple of int
            Selected original IDs in ascending order.

        Raises
        ------
        ValueError
            The selection is empty, duplicated, invalid or absent from the source.
        """
        if requested is None:
            return self.ids
        try:
            selected = tuple(integer(i, 'inventory_id', 1) for i in requested)
        except TypeError as exc:
            raise ValueError('inventory_ids must be an iterable of positive integers') from exc
        if not selected or len(set(selected)) != len(selected):
            raise ValueError('inventory_ids must be nonempty and distinct')
        if set(selected) - self.inventory_digests.keys():
            raise ValueError('Requested inventory_id is not retained in the saved inventory source')
        return tuple(sorted(selected))

    def read_inventory(self, realization_id: int) -> tuple[dict, str]:
        """Read and validate one saved physical record without regeneration.

        Parameters
        ----------
        realization_id : int
            Original ID of an available retained physical inventory.

        Returns
        -------
        tuple of dict and str
            Freshly decoded inventory and its preserved physical identity digest.

        Raises
        ------
        ValueError
            The ID is unavailable or the record changed since source validation.
        """
        identifier = integer(realization_id, 'inventory_id', 1)
        if identifier not in self.inventory_digests:
            raise ValueError('Requested inventory_id is not retained in the saved inventory source')
        if self.kind == 'standalone':
            inventory, digest = read_inventory(
                self.root, identifier,
                {inventory_filename(identifier): self.inventory_digests[identifier]},
            )
        else:
            path = self.root / 'stream.sqlite'
            _require_stable_database(path)
            with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as database:
                row = database.execute(
                    'SELECT payload FROM inventories WHERE inventory_id=?', (identifier,),
                ).fetchone()
            _require_stable_database(path)
            if row is None or sha256(row[0].encode('utf-8')).hexdigest() != self._payload_digests[identifier]:
                raise ValueError('Retained inventory payload changed since source verification')
            inventory, digest = decode_json(row[0]), self.inventory_digests[identifier]
        _validate_physical_identity(inventory, identifier, self.landscape_sha256, self._domain)
        return inventory, digest

    def check_unchanged(self) -> bool:
        """Recheck all source artifacts without consulting historical external inputs.

        Returns
        -------
        bool
            Whether manifest, configuration, inventory and database bytes still
            match the captured source; missing files or active SQLite writes
            return False. No files are modified.
        """
        try:
            if self.kind == 'standalone' and {
                path.name for path in self.root.glob('inventory_*.json')
            } != {inventory_filename(i) for i in self.ids}:
                return False
            return all(
                (self.root / name).resolve().is_relative_to(self.root)
                and source_file_sha256(self.root / name) == digest
                for name, digest in self.identity['files'].items()
            )
        except (OSError, ValueError):
            return False


def _digest(value, label) -> str:
    """Validate a recorded lowercase SHA-256 identity.

    Parameters
    ----------
    value : object
        Candidate digest from an artifact manifest or evaluation envelope.
    label : str
        Identity name included in a validation error.

    Returns
    -------
    str
        Unchanged 64-character lowercase hexadecimal digest.
    """
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        raise ValueError(f'Invalid saved source {label}')
    return value


def _validate_physical_identity(inventory, identifier, landscape_sha256, domain) -> None:
    """Check a retained record's schema, original ID and landscape membership.

    Parameters
    ----------
    inventory : dict
        Decoded physical inventory, including ordered designs and costs.
    identifier : int
        ID supplied by the source file name or SQLite row key.
    landscape_sha256 : str
        Landscape digest recorded by the completed source manifest.
    domain : dict
        Prepared snapshot indices, eligibility, design families and physical
        dimensions, without generator or scientific evaluator state.
    """
    validate_inventory(inventory)
    if inventory['realization_id'] != identifier:
        raise ValueError('Retained inventory ID does not match its source record')
    if inventory.get('landscape_sha256', landscape_sha256) != landscape_sha256:
        raise ValueError('Retained inventory landscape differs from its source')
    for placement in inventory['placements']:
        pid, cps, design = placement['pid'], placement['cps'], placement['design']
        if pid not in domain['index'] or cps not in domain['families']:
            raise ValueError('Retained inventory contains an unknown parcel or practice')
        if design['family'] != domain['families'][cps]:
            raise ValueError('Retained inventory design family differs from its saved practice')
        feature = placement.get('feature_id')
        if feature is not None:
            row = domain['features'].get(feature)
            if (row is None or row['pid'] != pid or cps not in row['eligible_cps']
                    or design['metadata'] != row['dimensions']):
                raise ValueError('Retained feature placement differs from its saved definition')
        elif cps not in domain['eligible'][pid]:
            raise ValueError('Retained placement is absent from the saved parcel eligibility')
        if any(row['pid'] not in domain['index'] for row in design['treated']):
            raise ValueError('Retained inventory treats an unknown parcel')
        treated = [(domain['index'][row['pid']], row['fraction']) for row in design['treated']]
        validate_design_dimensions(
            design['family'], design['metadata'], design['cost_quantity_ha'], domain['index'][pid],
            treated, domain['ids'], domain['areas'], domain['perimeters'], domain['upstream'],
        )


def _strategy_snapshot(root, files, landscape_sha256, *, snapshots=None) -> tuple[dict, bytes, dict]:
    """Read a self-contained physical snapshot without opening its original inputs.

    Parameters
    ----------
    root : pathlib.Path
        Completed source directory containing verified configuration copies.
    files : dict of str to str
        Expected artifact hashes keyed by names relative to root.
    landscape_sha256 : str
        Expected parcel landscape identity from the source manifest.
    snapshots : dict of str to bytes or None, optional
        Configuration bytes already verified by an active completed-result
        session. None reads and verifies standalone source files directly.

    Returns
    -------
    tuple of dict, bytes and dict
        Resolved physical strategy, original strategy bytes and a prepared
        physical domain for validating retained placements.

    Raises
    ------
    ValueError
        A snapshot is missing, still depends on external physical files, or
        describes a different parcel landscape.
    """
    strategy_bytes = (read_verified_bytes(root / 'strategy.yaml', files['strategy.yaml'])
                      if snapshots is None else snapshots['strategy.yaml'])
    name = 'resolved_strategy.yaml' if 'resolved_strategy.yaml' in files else 'strategy.yaml'
    resolved = decode_yaml(read_verified_bytes(root / name, files[name]) if snapshots is None else snapshots[name])
    if not isinstance(resolved, dict) or {'parcel_source', 'cost_table'} & resolved.keys():
        raise ValueError('Saved inventories require a self-contained resolved strategy snapshot')
    parcels = list_value(resolved.get('parcels'), 'saved strategy parcels', nonempty=True)
    practices = list_value(resolved.get('practices'), 'saved strategy practices', nonempty=True)
    try:
        ids = [normalize_landscape_id(row['pid']) for row in parcels]
        areas = [finite(row['area_ha'], 'saved parcel area_ha', nonnegative=True) for row in parcels]
        perimeters = [finite(row['perim_m'], 'saved parcel perim_m', nonnegative=True) for row in parcels]
        downstream = {
            pid: None if row.get('downstream_pid') is None else normalize_landscape_id(row['downstream_pid'])
            for pid, row in zip(ids, parcels, strict=True)
        }
        actual = landscape_fingerprint(ids, areas, perimeters, downstream)
        codes = [integer(row['cps'], 'saved practice CPS', 1) for row in practices]
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError('Invalid saved physical strategy snapshot') from exc
    if actual != landscape_sha256 or len(ids) != len(set(ids)) or len(codes) != len(set(codes)):
        raise ValueError('Saved strategy landscape or practice identity is inconsistent')
    if min(areas) <= 0 or min(perimeters) <= 0:
        raise ValueError('Saved parcel area and perimeter must be positive')
    validate_acyclic_downstream_map(downstream)
    index = {pid: i for i, pid in enumerate(ids)}
    families = {row['cps']: row.get('design_family', design_family(row['cps'])) for row in practices}
    eligible = {
        pid: set(integer(cps, 'saved eligible CPS', 1) for cps in list_value(row.get('eligible_cps'), 'saved eligibility'))
        for pid, row in zip(ids, parcels, strict=True)
    }
    if any(values - families.keys() for values in eligible.values()):
        raise ValueError('Saved parcel eligibility refers to an unknown practice')
    features = {}
    for row in list_value(resolved.get('features', []), 'saved features'):
        fid = normalize_landscape_id(row.get('feature_id'), 'saved feature_id')
        pid = normalize_landscape_id(row.get('pid'), 'saved feature host')
        feature_codes = set(integer(cps, 'saved feature CPS', 1)
                            for cps in list_value(row.get('eligible_cps'), 'saved feature eligibility'))
        dimensions = {name: finite(row[name], name, nonnegative=True)
                      for name in ('area_ha', 'length_m') if name in row}
        if (fid in features or pid not in index or not dimensions or min(dimensions.values()) <= 0
                or any(families.get(cps) != 'feature' for cps in feature_codes)):
            raise ValueError('Invalid saved feature definition')
        features[fid] = {'pid': pid, 'eligible_cps': feature_codes, 'dimensions': dimensions}
    domain = dict(ids=ids, areas=areas, perimeters=perimeters, index=index,
                  upstream=immediate_upstream_indices(downstream, index),
                  families=families, eligible=eligible, features=features)
    return resolved, strategy_bytes, domain


def _stream_record_digests(database, physical, experiment) -> dict[int, str]:
    """Recover physical digests in one bounded pass over retained detail envelopes.

    Parameters
    ----------
    database : sqlite3.Connection
        Read-only connection to a verified completed streaming database.
    physical : dict of int to dict
        Original IDs mapped to small validated physical identity records, not
        complete placement payloads.
    experiment : dict or None
        Source experiment metadata, or None for one ordinary evaluation.

    Returns
    -------
    dict of int to str
        Consistent source-recorded inventory digests, preserving original JSON
        formatting and platform newline identity. Only one scientific payload
        is decoded at a time; no SQLite JSON extension is required.

    Raises
    ------
    ValueError
        Retained evaluations are missing, incomplete or inconsistent with the
        inventory or with one another.
    """
    outer = integer(experiment['parameter_sets'], 'source parameter_sets', 1) if experiment else 1
    replicates = integer(experiment['replicates'], 'source replicates', 1) if experiment else 1
    counts, digests, previous = {identifier: 0 for identifier in physical}, {}, None
    previous_cost = None
    for identifier, parameter_set, replicate, payload in database.execute(
        'SELECT e.inventory_id,e.parameter_set_id,e.replicate_id,e.payload FROM evaluations e '
        'JOIN inventories i ON i.inventory_id=e.inventory_id '
        'ORDER BY e.inventory_id,e.parameter_set_id,e.replicate_id',
    ):
        inventory = physical[integer(identifier, 'source inventory_id', 1)]
        row = decode_json(payload)
        if (not isinstance(row, dict) or row.get('kind') != 'bmp_inventory_evaluation'
                or type(row.get('schema_version')) is not int or row['schema_version'] != 1
                or not {'realization_id', 'inventory_seed', 'bmp_count', 'total_cost_usd'} <= row.keys()
                or any(type(row[key]) is not int for key in ('realization_id', 'inventory_seed', 'bmp_count'))
                or isinstance(row['total_cost_usd'], bool)
                or any(row.get(key) != inventory[value] for key, value in (
                    ('realization_id', 'realization_id'), ('inventory_seed', 'seed'),
                    ('bmp_count', 'bmp_count'),
                ))
                or row['total_cost_usd'] not in (inventory['total_cost_usd'], inventory['booked_usd'])
                or (experiment is not None and not {'parameter_set_id', 'replicate_id'} <= row.keys())
                or (experiment is None and {'parameter_set_id', 'replicate_id'} & row.keys())
                or integer(row.get('parameter_set_id', 1), 'source record parameter_set_id', 1, outer) != parameter_set
                or integer(row.get('replicate_id', 1), 'source record replicate_id', 1, replicates) != replicate):
            raise ValueError('Retained evaluation identity differs from its physical inventory')
        coordinate = (identifier, integer(parameter_set, 'source parameter_set_id', 1, outer),
                      integer(replicate, 'source replicate_id', 1, replicates))
        if previous is not None and coordinate <= previous:
            raise ValueError('Retained evaluation contains duplicate experiment coordinates')
        if previous is not None and identifier == previous[0] and previous_cost != row['total_cost_usd']:
            raise ValueError('Retained evaluation cost changed across replicates of one inventory')
        previous, previous_cost = coordinate, row['total_cost_usd']
        counts[identifier] += 1
        digest = _digest(row.get('inventory_sha256'), 'inventory_sha256')
        if identifier in digests and digests[identifier] != digest:
            raise ValueError('Retained inventory evaluation coverage or digest is inconsistent')
        digests[identifier] = digest
    if any(count != outer * replicates for count in counts.values()):
        raise ValueError('Retained inventory evaluation coverage or digest is inconsistent')
    return digests


def load_inventory_source(root: str | Path | CompletedStream) -> SavedInventorySource:
    """Verify a completed inventory artifact and describe its reusable records.

    Parameters
    ----------
    root : str, pathlib.Path or CompletedStream
        Completed standalone inventory directory or completed streaming run
        containing retained physical inventories. An active completed-result
        session reuses its verified artifacts and SQLite read transaction.

    Returns
    -------
    SavedInventorySource
        Spawn-safe descriptor containing identifiers and digests, not all
        inventory payloads. Streaming detail subsets preserve their original IDs.

    Raises
    ------
    ValueError
        Completion, hashes, record identity or snapshots are invalid, no physical
        records were retained, or a source changes during verification.
    """
    if isinstance(root, CompletedStream):
        return _read_inventory_source(root.root, root)
    root = Path(root).resolve(strict=True)
    manifest = decode_json((root / 'run_manifest.json').read_bytes())
    if isinstance(manifest, dict) and manifest.get('kind') == 'bmp_streaming_ensemble':
        with open_completed_stream(root) as completed:
            return _read_inventory_source(root, completed)
    return _read_inventory_source(root)


def _read_inventory_source(root, completed=None):
    """Build a spawn-safe physical descriptor from current verified artifacts.

    Parameters
    ----------
    root : pathlib.Path
        Resolved completed source directory.
    completed : CompletedStream or None, optional
        Active shared-engine read session. None selects the standalone physical
        inventory format, whose individual files are verified directly.

    Returns
    -------
    SavedInventorySource
        Descriptor containing physical identity metadata and no live connection
        or retained scientific payloads.
    """
    if completed is None:
        raw = (root / 'run_manifest.json').read_bytes()
        manifest, manifest_digest = decode_json(raw), sha256(raw).hexdigest()
    else:
        manifest, manifest_digest = completed.manifest, completed.manifest_sha256
    if not isinstance(manifest, dict):
        raise ValueError('Expected completed standalone or streaming inventory source')
    files = {'run_manifest.json': manifest_digest}
    payload_digests, inventory_digests = {}, {}
    kind = manifest.get('kind')
    if kind == 'bmp_inventory_ensemble':
        manifest, verified_digest = _inventory_manifest(root)
        if verified_digest != manifest_digest:
            raise ValueError('Inventory source manifest changed during verification')
        files['strategy.yaml'] = _digest(manifest.get('strategy_sha256'), 'strategy_sha256')
        if 'resolved_strategy_sha256' in manifest:
            files['resolved_strategy.yaml'] = _digest(manifest['resolved_strategy_sha256'], 'resolved_strategy_sha256')
        files.update(manifest['inventory_sha256'])
        if 'gis_table_sha256' in manifest:
            tables = manifest['gis_table_sha256']
            if not isinstance(tables, dict) or set(tables) != {'placements.csv', 'treatments.csv'}:
                raise ValueError('Invalid saved inventory GIS companion manifest')
            files.update({name: _digest(value, name) for name, value in tables.items()})
        ids = tuple(range(1, manifest['requested_realizations'] + 1))
        policy = text(manifest.get('seed_policy'), 'saved inventory seed_policy')
        kind = 'standalone'
    elif kind == 'bmp_streaming_ensemble':
        if completed is None:
            raise ValueError('Streaming sources require an active completed-result session')
        files.update(manifest['configuration_sha256'])
        files['summary.json'] = _digest(manifest['summary_sha256'], 'summary_sha256')
        files['stream.sqlite'] = _digest(manifest['database_sha256'], 'database_sha256')
        policy = text(manifest.get('inventory_seed_policy'), 'saved inventory seed_policy')
        kind = 'streaming'
    else:
        raise ValueError('Expected completed standalone or streaming inventory source')
    landscape = _digest(manifest.get('landscape_sha256'), 'landscape_sha256')
    resolved, strategy_bytes, domain = _strategy_snapshot(
        root, files, landscape, snapshots=None if completed is None else completed.configuration_bytes,
    )
    if kind == 'standalone':
        for identifier in ids:
            inventory, digest = read_inventory(root, identifier, manifest['inventory_sha256'])
            _validate_physical_identity(inventory, identifier, landscape, domain)
            inventory_digests[identifier] = digest
    else:
        expected = completed.full_inventory_ids
        physical = {}
        for identifier, payload in completed.database.execute('SELECT inventory_id,payload FROM inventories ORDER BY inventory_id'):
            integer(identifier, 'retained inventory_id', 1)
            inventory = decode_json(payload)
            _validate_physical_identity(inventory, identifier, landscape, domain)
            physical[identifier] = {key: inventory[key] for key in ('realization_id', 'seed', 'bmp_count', 'total_cost_usd')}
            physical[identifier]['booked_usd'] = inventory_cost_usd(inventory)
            payload_digests[identifier] = sha256(payload.encode('utf-8')).hexdigest()
        ids = tuple(physical)
        if set(ids) != expected:
            raise ValueError('Retained inventory IDs differ from the source retention declaration')
        if not ids:
            raise ValueError('Streaming source retained no physical inventories; use detailed retention or detail_ids')
        inventory_digests = _stream_record_digests(completed.database, physical, manifest.get('experiment'))
    identity = {
        'kind': kind, 'manifest_sha256': manifest_digest, 'files': files,
        'inventory_ids': list(ids),
    }
    source = SavedInventorySource(
        root, kind, ids, resolved, strategy_bytes, policy, landscape, identity,
        inventory_digests, payload_digests, domain,
    )
    if completed is None and not source.check_unchanged():
        raise ValueError('Saved inventory source changed during verification')
    return source
