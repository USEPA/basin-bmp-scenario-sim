"""Prevent overlap between imported PLET manure and operation-level additions."""
import sqlite3

import pandas as pd
import pytest

from basin_bmp_sim.config.annual.inputs import load_and_validate_all
from test_afo import _package
from test_afo_mass import _mass_package
from test_input_scopes import Logger, inputs, plet_domain_tables, write_tables


def test_workbook_manure_uses_effective_receivers(inputs, tmp_path):
    """Only effective, configured surface rows on possible receivers conflict.

    Parameters
    ----------
    inputs : tuple
        Five parcels with IDs 1 and 2 in the first watershed.
    tmp_path : pathlib.Path
        Temporary operation input directory.
    """
    cfg, paths, _, _ = inputs
    afo = _package(tmp_path / "afo.gpkg")
    with sqlite3.connect(afo) as db:
        db.execute("DELETE FROM afo_manure_concentration_increments WHERE pollutant='TP'")
    cfg.update(load_generation={"mode": "plet_rusle"}, animal_operations=str(afo))
    write_tables(paths["domain"], **plet_domain_tables())
    write_tables(paths["huc_parameters"], input_surface_concentration=[
        dict(huc_id="05090202", land_cover="cropland", pollutant=pol,
             mean=4., sd=.1, plet_manure_months=6) for pol in ("TN", "TP")
    ])
    with pytest.raises(ValueError, match=r"pid 1.*TN.*--manure-source external"):
        load_and_validate_all(cfg, Logger())

    # Override only TN on parcel 1. Parcel 2 is outside the explicit list
    # (1 and 3) and TP is not a configured pollutant.
    write_tables(paths["parcels"], input_surface_concentration=[
        dict(pid=1, pollutant="TN", value=2.)
    ])
    load_and_validate_all(cfg, Logger())
    with sqlite3.connect(afo) as db:
        db.execute("DELETE FROM afo_manure_fields")
        db.execute("UPDATE afo_operations SET allocation='sampled', selection='random'")
    with pytest.raises(ValueError, match=r"pid 2.*TN.*--manure-source external"):
        load_and_validate_all(cfg, Logger())


def test_mass_based_manure_checks_phosphorus_and_allows_zeros(inputs, tmp_path):
    """Check a TP-only overlap, zero months and legacy unmarked inputs.

    Parameters
    ----------
    inputs : tuple
        Temporary scientific input files.
    tmp_path : pathlib.Path
        Temporary operation input directory.
    """
    cfg, paths, _, _ = inputs
    cfg.update(load_generation={"mode": "plet_rusle"}, pollutants=["TN", "TP"],
               animal_operations=str(_mass_package(tmp_path)), manure_loading={"method": "mass_based"})
    pd.DataFrame([dict(cps=340, pollutant=pol, pathway="surface", value=.5)
                  for pol in cfg["pollutants"]]).to_csv(cfg["bmp_efficiency"], index=False)
    tables = plet_domain_tables()
    for path in ("surface", "subsurface"):
        tables[f"input_{path}_concentration"].append(dict(pollutant="TP", value=.3))
    write_tables(paths["domain"], **tables)
    load_and_validate_all(cfg, Logger())
    row = dict(pid=3, pollutant="TP", value=.5, plet_manure_months=0)
    write_tables(paths["parcels"], input_surface_concentration=[row])
    load_and_validate_all(cfg, Logger())
    write_tables(paths["parcels"], input_surface_concentration=[dict(row, plet_manure_months=1)])
    with pytest.raises(ValueError, match=r"pid 3.*TP.*--manure-source external"):
        load_and_validate_all(cfg, Logger())
