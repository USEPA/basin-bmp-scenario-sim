"""Offline WhiteboxTools stub for CLI orchestration tests only."""
from pathlib import Path

import numpy as np
import rasterio


def fake_whitebox_file_pipeline(monkeypatch):
    """Simulate a valid Whitebox D8 pointer raster for an eastward slope.

    This stub checks CLI I/O and aggregation, *not* the WhiteboxTools binary.
    Actual Whitebox method calls are covered by separate mock-interaction tests.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for temporarily replacing attributes, paths or environment values.
    """
    from utils import whitebox_parcel_routing

    def run(dem_file, output_dir, **kwargs):
        """Execute the deterministic Whitebox replacement used by routing tests.

        Parameters
        ----------
        dem_file : object
            Dem file supplied by the fixture or patched caller.
        output_dir : pathlib.Path
            Path used for the output dir fixture or test output.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.

        Returns
        -------
        pathlib.Path
            Constructed or selected ``pointer`` fixture value.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        pointer = output_dir / 'pointer.tif'
        with rasterio.open(dem_file) as basin_bmp_sim:
            meta = basin_bmp_sim.profile.copy()
            arr = np.zeros(basin_bmp_sim.shape, dtype=np.uint16)
            arr[:, :-1] = 2  # Whitebox convention: E = 2
            meta.update(dtype='uint16', nodata=65535)
            with rasterio.open(pointer, 'w', **meta) as dst:
                dst.write(arr, 1)
        return pointer

    monkeypatch.setattr(whitebox_parcel_routing, 'run_whitebox_d8', run)
