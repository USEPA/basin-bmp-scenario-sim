"""Write, publish and verify file-based physical BMP inventories."""
from contextlib import ExitStack
import csv
from hashlib import sha256
import re

import yaml

from basin_bmp_sim.common.json_io import decode_json, replace_reserved_json, write_json
from basin_bmp_sim.common.provenance import (
    _file_content_sha256, read_bytes_with_sha256, read_verified_bytes, source_file_sha256,
)
from basin_bmp_sim.common.validation import integer
from basin_bmp_sim.domain.inventory import INVENTORY_SCHEMA_VERSION


INVENTORY_PATTERN = "inventory_{realization_id}.json"


def inventory_filename(realization_id: int) -> str:
    """Construct the canonical physical inventory filename.

    Parameters
    ----------
    realization_id : int
        Positive one-based physical inventory identifier.

    Returns
    -------
    str
        JSON filename encoding the positive realization ID.
    """
    return INVENTORY_PATTERN.format(realization_id=realization_id)


def stage_inventory_ensemble(
    root, inventories, *, strategy_bytes, resolved_strategy, base_seed, seed_policy,
    requested, landscape_sha256, software, sources, gis_tables,
):
    """Reserve an empty directory and write one generated inventory at a time.

    The on-disk manifest remains incomplete until the caller rechecks its live
    inputs and publishes the staged files.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    inventories : iterable of dict
        Physical inventory records in consecutive one-based realization order.
    strategy_bytes : bytes
        Exact source physical-strategy YAML bytes retained in the output.
    resolved_strategy : dict or None
        Resolved physical strategy to retain alongside the source configuration,
        or None when no resolved snapshot is supplied.
    base_seed : int
        Unsigned 64-bit base seed used to derive physical inventory streams.
    seed_policy : str
        Identifier of the physical inventory seed-derivation policy.
    requested : int
        Number of physical inventories requested.
    landscape_sha256 : str
        Digest identifying the resolved physical landscape.
    software : dict
        Recorded framework source hashes and runtime dependency versions.
    sources : dict
        Declared physical input paths and their content digests.
    gis_tables : bool
        Whether to write placement and treatment CSV tables for GIS joins.

    Returns
    -------
    dict
        Incomplete manifest recording configuration snapshots, physical records
        and their content hashes.
    """
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("Standalone output directory must be new or empty")
    root.mkdir(parents=True, exist_ok=True)
    record = {"schema_version": INVENTORY_SCHEMA_VERSION, "kind": "bmp_inventory_ensemble",
              "status": "incomplete", "strategy_sha256": sha256(strategy_bytes).hexdigest(),
              "base_seed": base_seed, "seed_policy": seed_policy, "requested_realizations": requested,
              "software": software, "landscape_sha256": landscape_sha256}
    if "domain_source" in sources:
        record["domain_source"] = sources["domain_source"]
    record["rng_streams"] = "seedsequence-spawn-physical-cost-v1"
    for key in ("parcel_source", "cost_source"):
        if key in sources:
            record[key] = sources[key]
    if resolved_strategy is not None:
        snapshot = yaml.safe_dump(resolved_strategy, sort_keys=False, allow_unicode=True).encode("utf-8")
        record["resolved_strategy_sha256"] = sha256(snapshot).hexdigest()
    write_json(root / "run_manifest.json", record)
    if resolved_strategy is not None:
        with (root / "resolved_strategy.yaml").open("xb") as stream:
            stream.write(snapshot)
    with (root / "strategy.yaml").open("xb") as stream:
        stream.write(strategy_bytes)
    hashes = {}
    with ExitStack() as stack:
        if gis_tables:
            placements = csv.writer(stack.enter_context(
                (root / "placements.csv").open("x", newline="", encoding="utf-8")))
            treatments = csv.writer(stack.enter_context(
                (root / "treatments.csv").open("x", newline="", encoding="utf-8")))
            placements.writerow(["realization_id", "placement_id", "pid", "cps", "design_family",
                                 "cost_quantity_ha", "cost_usd", "feature_id"])
            treatments.writerow(["realization_id", "placement_id", "host_pid", "cps", "pid", "fraction"])
        for i, inventory in enumerate(inventories, 1):
            if inventory["realization_id"] != i:
                raise ValueError("Inventory ID does not match filename")
            path = root / inventory_filename(i)
            write_json(path, inventory)
            hashes[path.name] = _file_content_sha256(path)
            if gis_tables:
                for placement in inventory["placements"]:
                    design = placement["design"]
                    placements.writerow([i, placement["placement_id"], placement["pid"], placement["cps"],
                                         design["family"], design["cost_quantity_ha"],
                                         placement["cost_usd"], placement.get("feature_id")])
                    for treated in design["treated"]:
                        treatments.writerow([i, placement["placement_id"], placement["pid"], placement["cps"],
                                             treated["pid"], treated["fraction"]])
    if len(hashes) != requested:
        raise ValueError("Inventory ensemble realization count mismatch")
    record.update(completed_realizations=requested, inventory_pattern=INVENTORY_PATTERN,
                  inventory_sha256=hashes)
    if gis_tables:
        record["gis_table_sha256"] = {
            name: _file_content_sha256(root / name) for name in ("placements.csv", "treatments.csv")
        }
    return record


def publish_inventory_ensemble(root, staged):
    """Verify staged snapshots and records before atomically marking the run complete.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    staged : dict
        Incomplete manifest containing the snapshots and hashes prepared for
        publication.

    Returns
    -------
    pathlib.Path
        Completed inventory manifest after staged artifact integrity checks.
    """
    if ("resolved_strategy_sha256" in staged
            and _file_content_sha256(root / "resolved_strategy.yaml") != staged["resolved_strategy_sha256"]):
        raise ValueError("Resolved strategy changed during inventory generation")
    inventories = staged["inventory_sha256"]
    expected = inventories | staged.get("gis_table_sha256", {})
    if (_file_content_sha256(root / "strategy.yaml") != staged["strategy_sha256"]
            or {p.name for p in root.glob("inventory_*.json")} != set(inventories)
            or any(_file_content_sha256(root / name) != digest for name, digest in expected.items())):
        raise ValueError("Exported inventory files changed during generation")
    manifest = root / "run_manifest.json"
    replace_reserved_json(manifest, {**staged, "status": "complete"})
    return manifest


def read_inventory(root, realization_id, hashes):
    """Read a single inventory from the exact bytes referenced by its manifest.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.
    realization_id : int
        Positive one-based physical inventory identifier.
    hashes : mapping of str to str
        Expected artifact SHA-256 digests keyed by filename.

    Returns
    -------
    tuple of dict and str
        Validated physical inventory and the digest verified against its
        recorded source hash.
    """
    name = inventory_filename(realization_id)
    expected = hashes[name]
    inventory = decode_json(read_verified_bytes(root / name, expected))
    if not isinstance(inventory, dict) or inventory.get("realization_id") != realization_id:
        raise ValueError(f"Inventory ID does not match filename: {name}")
    return inventory, expected


def _inventory_manifest(root):
    """Validate the completed inventory manifest and configuration snapshots.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.

    Returns
    -------
    tuple of dict and str
        Manifest and digest of its exact bytes; individual inventory contents
        are checked by the caller.
    """
    raw, manifest_digest = read_bytes_with_sha256(root / "run_manifest.json")
    manifest = decode_json(raw)
    if (not isinstance(manifest, dict) or manifest.get("kind") != "bmp_inventory_ensemble"
            or type(manifest.get("schema_version")) is not int or manifest["schema_version"] != INVENTORY_SCHEMA_VERSION
            or manifest.get("status") != "complete"):
        raise ValueError("Expected complete physical BMP inventory ensemble v1")
    n = integer(manifest.get("requested_realizations"), "requested_realizations", 1)
    if integer(manifest.get("completed_realizations"), "completed_realizations", 1) != n:
        raise ValueError("Inventory ensemble realization count mismatch")
    hashes = manifest.get("inventory_sha256")
    names = {inventory_filename(i) for i in range(1, n + 1)}
    if not isinstance(hashes, dict) or set(hashes) != names or any(
            not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v) for v in hashes.values()):
        raise ValueError("Inventory manifest must contain all inventory SHA-256 hashes; regenerate with the current generator")
    if {p.name for p in root.glob("inventory_*.json")} != names:
        raise ValueError("Inventory file set does not match manifest")
    if source_file_sha256(root / "strategy.yaml") != manifest.get("strategy_sha256"):
        raise ValueError("Inventory strategy hash mismatch")
    if "parcel_source" in manifest or "resolved_strategy_sha256" in manifest:
        digest = manifest.get("resolved_strategy_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest) or source_file_sha256(root / "resolved_strategy.yaml") != digest:
            raise ValueError("Resolved inventory strategy hash mismatch")
    return manifest, manifest_digest


def inventory_source(root):
    """Verify the inventory file set and contents without loading all records.

    Parameters
    ----------
    root : pathlib.Path
        Resolved directory containing the run artifacts.

    Returns
    -------
    tuple of int, dict and str
        Inventory count, record-file digest mapping and verified inventory
        manifest digest.
    """
    manifest, digest = _inventory_manifest(root)
    hashes = manifest["inventory_sha256"]
    for name, expected in hashes.items():
        if source_file_sha256(root / name) != expected:
            raise ValueError(f"Inventory hash mismatch: {name}")
    return manifest["requested_realizations"], hashes, digest
