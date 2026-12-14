"""Suppress only the NumPy 2.5 raster-read shape deprecation."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from utils.rasterio_compat import read_band, read_mask


_SHAPE_MESSAGE = "Setting the shape on a NumPy array has been deprecated in NumPy 2.5."


class WarningDataset:
    """Test double implementing Warning Dataset."""
    def read(self, band, **kwargs):
        """Emit the configured raster-reader deprecation warning.

        Parameters
        ----------
        band : int
            Raster band index requested by the reader.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.

        Returns
        -------
        numpy.ndarray
            Result of the fixture call to ``np.array``.
        """
        warnings.warn(_SHAPE_MESSAGE, DeprecationWarning, stacklevel=2)
        return np.array([[12., 13.]], dtype=np.float32)

    def read_masks(self, band, **kwargs):
        """Return the synthetic valid-data mask for the requested raster band.

        Parameters
        ----------
        band : int
            Raster band index requested by the reader.
        **kwargs : dict
            Keyword options used to configure the synthetic input or patched call.

        Returns
        -------
        numpy.ndarray
            Result of the fixture call to ``np.array``.
        """
        warnings.warn(_SHAPE_MESSAGE, DeprecationWarning, stacklevel=2)
        return np.array([[255, 0]], dtype=np.uint8)


def test_numpy25_shape_deprecation_is_filtered_only_during_raster_reads():
    """Verify numpy25 shape deprecation is filtered only during raster reads."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert read_band(WarningDataset()).tolist() == [[12., 13.]]
        assert read_mask(WarningDataset()).tolist() == [[255, 0]]
        with pytest.raises(DeprecationWarning, match="NumPy 2.5"):
            WarningDataset().read(1)


def test_other_deprecations_are_not_hidden():
    """Verify other deprecations are not hidden."""
    class OtherWarningDataset:
        """Test double implementing Other Warning Dataset."""
        def read(self, band, **kwargs):
            """Emit the configured raster-reader deprecation warning.

            Parameters
            ----------
            band : int
                Raster band index requested by the reader.
            **kwargs : dict
                Keyword options used to configure the synthetic input or patched call.
            """
            warnings.warn("A distinct deprecation", DeprecationWarning, stacklevel=2)
        def read_masks(self, band, **kwargs):
            """Return the synthetic valid-data mask for the requested raster band.

            Parameters
            ----------
            band : int
                Raster band index requested by the reader.
            **kwargs : dict
                Keyword options used to configure the synthetic input or patched call.
            """
            warnings.warn("A distinct deprecation", DeprecationWarning, stacklevel=2)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        with pytest.raises(DeprecationWarning, match="distinct"):
            read_band(OtherWarningDataset())
        with pytest.raises(DeprecationWarning, match="distinct"):
            read_mask(OtherWarningDataset())


def test_read_exceptions_are_not_suppressed():
    """Verify read exceptions are not suppressed."""
    class BadDataset:
        """Test double implementing Bad Dataset."""
        def read(self, band, **kwargs):
            """Raise the synthetic raster read failure.

            Parameters
            ----------
            band : int
                Raster band index requested by the reader.
            **kwargs : dict
                Keyword options used to configure the synthetic input or patched call.
            """
            raise OSError("DEM read failed")
    with pytest.raises(OSError, match="DEM read failed"):
        read_band(BadDataset())
