"""Scientific assets used by the native annual formulation are fingerprinted."""
from pathlib import Path

from basin_bmp_sim.config.annual.assets import scientific_input_manifest


def test_input_inventory_tracks_known_paths_without_tracking_outputs(tmp_path):
    """Verify input inventory tracks known paths without tracking outputs.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    (tmp_path / "basin_bmp_sim.csv").write_text("1\n", encoding="utf-8")
    (tmp_path / "factors.csv").write_text("2\n", encoding="utf-8")
    (tmp_path / "shape.shp").write_bytes(b"geometry")
    (tmp_path / "shape.dbf").write_bytes(b"attributes")
    (tmp_path / "shape.SHX").write_bytes(b"index")
    (tmp_path / "folder").mkdir()
    (tmp_path / "folder" / "data.txt").write_text("fields", encoding="utf-8")
    config = tmp_path / "model.yaml"
    config.write_text(
        "parcels: shape.shp\n"
        "outlets: [basin_bmp_sim.csv, folder]\n"
        "manure_loading:\n  excretion_factors: factors.csv\n"
        "outputs: never-created-output\n", encoding="utf-8",
    )
    inventory = scientific_input_manifest(config)
    paths = {Path(item["path"]).name: item for item in inventory["files"]}
    assert inventory["schema_version"] == 1
    assert set(paths) == {"basin_bmp_sim.csv", "factors.csv", "shape.shp", "shape.dbf",
                          "shape.SHX", "data.txt"}
    assert paths["shape.dbf"]["labels"] == ["parcels"]
    assert paths["data.txt"]["labels"] == ["outlets[1]"]
    assert all(len(item["sha256"]) == 64 for item in inventory["files"])
    assert scientific_input_manifest(config) == inventory
    (tmp_path / "shape.dbf").write_bytes(b"different attributes")
    assert scientific_input_manifest(config) != inventory


def test_default_afo_reference_is_fingerprinted_when_mass_based(tmp_path):
    """Verify default AFO reference is fingerprinted when mass based.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated temporary directory provided by pytest.
    """
    config = tmp_path / "watershed.yaml"
    (tmp_path / "afo.gpkg").write_bytes(b"sample")
    config.write_text("animal_operations: afo.gpkg\nmanure_loading:\n  method: mass_based\n")
    manifest = scientific_input_manifest(config)
    names = {Path(entry["path"]).name: entry["labels"] for entry in manifest["files"]}
    assert names["manure_excretion_reference.csv"] == ["bundled_afo_excretion_factors"]
    assert names["afo.gpkg"] == ["animal_operations"]
