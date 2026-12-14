"""File-based CLI for standalone BMP inventory generation."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml

from basin_bmp_sim.common.io import decode_yaml
from basin_bmp_sim.common.paths import validate_output_paths
from basin_bmp_sim.common.provenance import (
    _file_content_sha256, scientific_software_manifest, source_file_sha256, sqlite_companions,
)
from basin_bmp_sim.config.parcel_source import domain_source_path, parcel_source_path
from basin_bmp_sim.config.strategy import absolute_strategy_paths, cost_source_path, resolve_strategy, strategy_sources
from basin_bmp_sim.bmp_generation.strategy import BMPStrategy, SEED_POLICY
from basin_bmp_sim.outputs.inventories import stage_inventory_ensemble, publish_inventory_ensemble


def generate_inventories(strategy_path: str | Path, output_dir: str | Path, *, gis_tables: bool = False) -> Path:
    """Validate a strategy and stream inventories to a fresh output directory.

    Parameters
    ----------
    strategy_path : str or pathlib.Path
        Path to the physical inventory strategy YAML.
    output_dir : str or pathlib.Path
        Destination directory for workflow outputs.
    gis_tables : bool, optional
        Whether to write placement and treatment CSV tables suitable for GIS
        joins.

    Returns
    -------
    pathlib.Path
        Completed physical inventory manifest after verifying the declared
        inputs remained unchanged.
    """
    source = Path(strategy_path).resolve(strict=True)
    raw = source.read_bytes()
    config = decode_yaml(raw)
    package = parcel_source_path(config, source.parent)
    domain = domain_source_path(config, source.parent)
    cost = cost_source_path(config, source.parent)
    out = Path(output_dir).resolve()
    protected = [source, Path(__file__).resolve().parents[1]]
    if package is not None:
        protected.extend((package, *sqlite_companions(package)))
    if domain is not None:
        protected.extend((domain, *sqlite_companions(domain)))
    if cost is not None:
        protected.append(cost)
    validate_output_paths([out], protected)
    package_hash = source_file_sha256(package) if package is not None else None
    domain_hash = source_file_sha256(domain) if domain is not None else None
    cost_hash = source_file_sha256(cost) if cost is not None else None
    software = scientific_software_manifest()
    sources = [p for p in (package, domain, cost) if p is not None]
    absolute = absolute_strategy_paths(config, source.parent)
    if strategy_sources(absolute, source.parent) != sources:
        raise ValueError("Strategy input paths changed during preparation")
    resolved = resolve_strategy(absolute, source.parent)
    if package is not None and source_file_sha256(package) != package_hash:
        raise ValueError("Parcel source changed during strategy preparation")
    if domain is not None and source_file_sha256(domain) != domain_hash:
        raise ValueError("Domain source changed during strategy preparation")
    if cost is not None and source_file_sha256(cost) != cost_hash:
        raise ValueError("Cost table changed during strategy preparation")
    strategy = BMPStrategy(resolved)
    sources_used = {
        name: {"path": str(path), "sha256": digest}
        for name, path, digest in (("domain_source", domain, domain_hash),
                                   ("parcel_source", package, package_hash),
                                   ("cost_source", cost, cost_hash))
        if path is not None
    }
    inventories = (strategy.generate(i, seed) for i, seed in enumerate(strategy.worker_seeds(), 1))
    staged = stage_inventory_ensemble(
        out, inventories, strategy_bytes=raw,
        resolved_strategy=resolved if package is not None or cost is not None else None,
        base_seed=strategy.base_seed, seed_policy=SEED_POLICY, requested=strategy.n_realizations,
        landscape_sha256=strategy.landscape_sha256, software=software,
        sources=sources_used, gis_tables=gis_tables,
    )
    if package is not None and source_file_sha256(package) != package_hash:
        raise ValueError("Parcel source changed during inventory generation")
    if domain is not None and source_file_sha256(domain) != domain_hash:
        raise ValueError("Domain source changed during inventory generation")
    if (strategy_sources(config, source.parent) != sources
            or _file_content_sha256(source) != staged["strategy_sha256"]):
        raise ValueError("Strategy source changed during inventory generation")
    if cost is not None and source_file_sha256(cost) != cost_hash:
        raise ValueError("Cost table changed during inventory generation")
    if scientific_software_manifest() != software:
        raise ValueError("Framework or software environment changed during inventory generation")
    return publish_inventory_ensemble(out, staged)


def main(argv=None):
    """Generate a physical inventory ensemble from CLI strategy configuration.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Command-line arguments; None uses the process command line.

    Returns
    -------
    int
        Zero on success; invalid configuration or output errors terminate
        through argparse.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strategy", help="Standalone strategy YAML file")
    parser.add_argument("output_dir", help="New or empty output directory")
    parser.add_argument("--gis-tables", action="store_true", help="Export normalized placement and treatment CSV tables")
    args = parser.parse_args(argv)
    try:
        manifest = generate_inventories(args.strategy, args.output_dir, gis_tables=args.gis_tables)
    except (OSError, ValueError, UnicodeError, yaml.YAMLError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    print(manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
