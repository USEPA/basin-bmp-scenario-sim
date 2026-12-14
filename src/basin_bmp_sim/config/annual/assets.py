"""Declared file dependencies of the bundled annual formulations.

Discovery reads configuration and resolves known input fields. It does not
instantiate a model or sample scientific or physical inputs. Generic execution
imports this module only when a bundled annual evaluator is selected.
"""
from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import Any, Iterable
from basin_bmp_sim.common.provenance import _files_for_path, _require_stable_database, _file_content_sha256

from basin_bmp_sim.common.io import read_config
from basin_bmp_sim.config.keys import CONFIG_PATH_KEYS, ci_get

_INPUT_PATH_KEYS = tuple(key for key in CONFIG_PATH_KEYS if key != "outputs")


def bundled_excretion_reference():
    """Locate the manure nutrient reference CSV distributed with the framework.

    Returns
    -------
    importlib.resources.abc.Traversable
        Resource handle for the distributed manure excretion reference CSV.
    """
    return files("basin_bmp_sim").joinpath("data", "afo", "manure_excretion_reference.csv")


def _path_values(value: Any, label: str) -> Iterable[tuple[str, str]]:
    """Yield scalar/list scientific path references; inline mappings are not files.

    Parameters
    ----------
    value : str, pathlib.Path, sequence, mapping or None
        Declared scientific input path or nested path list; mappings represent
        inline inputs and produce no file reference.
    label : str
        Logical configuration key, extended with list indices for nested path
        entries.

    Yields
    ------
    tuple of str and str
        Logical asset label and its raw filesystem path text.
    """
    if isinstance(value, (str, Path)):
        if not str(value).strip():
            raise ValueError(f"Scientific input {label} has a blank path")
        yield label, str(value)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _path_values(item, f"{label}[{index}]")
    elif value is not None and not isinstance(value, dict):
        raise ValueError(f"Scientific input {label} has an unsupported path value")



def scientific_input_references(cfg: dict, base: Path,
                                additional_files: tuple[Path, ...] = ()) -> list[tuple[str, Path]]:
    """Identify file and directory roots without reading or hashing their contents.

    Parameters
    ----------
    cfg : mapping
        Annual scientific configuration with resolved input paths and the
        scientific settings required by this loader or evaluator.
    base : Path
        Base directory used to resolve relative input paths.
    additional_files : tuple[Path, ...]
        Additional scientific assets to include in the input dependency
        inventory.

    Returns
    -------
    list of tuple of str and pathlib.Path
        Stable asset labels paired with resolved scientific file/directory
        roots, including configured dependencies and any bundled manure
        reference required by the selected inputs.
    """
    references: list[tuple[str, Path]] = []
    for key in _INPUT_PATH_KEYS:
        for label, raw in _path_values(ci_get(cfg, key), key):
            references.append((label, (base / Path(raw).expanduser()).resolve()))
    manure = ci_get(cfg, "manure_loading")
    if isinstance(manure, dict):
        for label, raw in _path_values(ci_get(manure, "excretion_factors"),
                                       "manure_loading.excretion_factors"):
            references.append((label, (base / Path(raw).expanduser()).resolve()))
        if (ci_get(cfg, "animal_operations") is not None and
                str(ci_get(manure, "method") or "concentration_increment").lower() == "mass_based" and
                ci_get(manure, "excretion_factors") is None):
            reference = bundled_excretion_reference()
            references.append(("bundled_afo_excretion_factors", Path(str(reference))))
    for index, path in enumerate(additional_files):
        references.append((f"additional_files[{index}]", path.resolve()))

    return references



def discover_evaluation_assets(assets: dict[str, Path]) -> dict[str, Path]:
    """Expand resolved explicit assets with the annual formulation's references.

    Physical selection and costing inputs are intentionally excluded from
    fixed-inventory evaluation. Existing explicit paths and labels are kept.
    The caller fingerprints the resulting complete scientific asset inventory.

    Parameters
    ----------
    assets : dict[str, Path]
        Explicitly declared scientific asset roots, keyed by stable labels.

    Returns
    -------
    dict of str to pathlib.Path
        Explicit asset declarations combined with resolved nested assets
        referenced by the annual scientific configuration.
    """
    from basin_bmp_sim.config.annual.settings import normalize_config

    assets = assets.copy()
    if 'model_config' not in assets:
        raise ValueError('Annual evaluator requires input_files.model_config (formulation YAML)')
    source = assets['model_config']
    cfg = normalize_config(read_config(source))
    for label, path in scientific_input_references(cfg, source.parent):
        if label == 'bundled_afo_excretion_factors':
            continue  # covered by the framework software/data fingerprint
        path = path.resolve(strict=True)
        if any(path == a or (a.is_dir() and path.is_relative_to(a)) for a in assets.values()):
            continue
        # Avoid overwriting an explicitly declared asset with the same label.
        key = label if label not in assets else 'discovered:' + label
        if key in assets:
            raise ValueError(f'Conflicting scientific input label {key}')
        assets[key] = path
    return assets


def scientific_input_manifest(model_config: Path,
                              additional_files: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Record content hashes of file-backed scientific inputs without sampling.

    Paths are absolute, so the inventory is independent of the caller's CWD.
    Identical paths used by multiple config keys are recorded once, with all
    referencing labels. Scientific input contents (not mtimes) determine
    the run fingerprint. The YAML's own SHA is handled by the caller.

    Parameters
    ----------
    model_config : Path
        Bundled formulation YAML whose dependencies are inspected.
    additional_files : tuple[Path, ...]
        Additional scientific assets to include in the input dependency
        inventory.

    Returns
    -------
    dict
        Asset records containing relative labels, file sizes, and SHA-256
        content identities for the complete annual scientific input set.
    """
    model_config = model_config.resolve()
    from basin_bmp_sim.config.annual.settings import normalize_config
    references = scientific_input_references(normalize_config(read_config(model_config)), model_config.parent,
                                             additional_files)
    labels_by_path: dict[Path, set[str]] = {}
    for label, source in references:
        for data_file in _files_for_path(source):
            resolved = data_file.resolve()
            _require_stable_database(resolved)
            labels_by_path.setdefault(resolved, set()).add(label)
    inventory = [
        {"path": str(path), "labels": sorted(labels),
         "size_bytes": path.stat().st_size, "sha256": _file_content_sha256(path)}
        for path, labels in sorted(labels_by_path.items(), key=lambda pair: str(pair[0]))
    ]
    return {"schema_version": 1, "files": inventory}
