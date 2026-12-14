"""Exercise numerical and provenance edge cases found in the runtime audit."""
from hashlib import sha256
from pathlib import Path
import sqlite3

import pandas as pd
import pytest

from basin_bmp_sim.common import provenance
from basin_bmp_sim.common.io import read_geopackage_table
from basin_bmp_sim.common.json_io import decode_json
from basin_bmp_sim.common.numerics import _safe_mass_ratio


@pytest.mark.parametrize("number", ["1e400", "-1e400", "NaN", "Infinity", "-Infinity"])
def test_strict_json_rejects_nonfinite_numbers(number):
    """Reject both nonstandard constants and overflowed JSON numeric tokens.

    Parameters
    ----------
    number : str
        Encoded token that would otherwise decode to a nonfinite float.
    """
    with pytest.raises(ValueError, match="Nonfinite JSON"):
        decode_json('{"response": ' + number + '}')


def test_strict_json_preserves_finite_numbers_and_exact_integers():
    """Retain finite floating-point values and exact Python integer identities."""
    assert decode_json('{"large": 1e308, "small": 1e-300, "pid": 9007199254740993}') == {
        "large": 1e308, "small": 1e-300, "pid": 9007199254740993,
    }


def test_sql_attribute_reader_preserves_large_nullable_integer_ids(tmp_path):
    """Keep neighboring 64-bit identifiers distinct when a table also has NULL.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for the SQLite-backed attribute table.
    """
    source = tmp_path / "attributes.gpkg"
    ids = [2**53, 2**53 + 1, None]
    with sqlite3.connect(source) as database:
        database.execute("CREATE TABLE relationships (pid INTEGER, coefficient REAL)")
        database.executemany("INSERT INTO relationships VALUES (?, ?)",
                             [(identifier, 0.25) for identifier in ids])
    frame = read_geopackage_table(source, "relationships")
    assert [int(value) for value in frame['pid'].iloc[:2]] == ids[:2]
    assert pd.isna(frame['pid'].iloc[2])
    assert frame['coefficient'].tolist() == [0.25, 0.25, 0.25]


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_asset_snapshot_rechecks_database_journal_after_hashing(tmp_path, monkeypatch, suffix):
    """Reject a database whose active journal appears while its bytes are hashed.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Isolated directory for the database and simulated write journal.
    monkeypatch : pytest.MonkeyPatch
        Fixture replacing the digest reader with a concurrent-write simulation.
    suffix : str
        SQLite sidecar suffix whose nonempty contents indicate active writes.
    """
    source = tmp_path / "inputs.gpkg"
    source.write_bytes(b"unchanged database bytes")

    def hash_while_writer_starts(path):
        """Create a journal after reading the database and return its digest.

        Parameters
        ----------
        path : pathlib.Path
            Main database file being fingerprinted.

        Returns
        -------
        str
            SHA-256 digest of the database before the simulated writer starts.
        """
        digest = sha256(path.read_bytes()).hexdigest()
        Path(str(path) + suffix).write_bytes(b"new uncheckpointed data")
        return digest

    monkeypatch.setattr(provenance, "_file_content_sha256", hash_while_writer_starts)
    with pytest.raises(ValueError, match="active WAL or journal"):
        provenance.snapshot_assets({"scientific_input": source})


@pytest.mark.parametrize("numerator", [1e308, -1e308])
def test_mass_ratio_overflow_is_undefined(numerator):
    """Represent a nonfinite quotient as undefined even when its inputs are finite.

    Parameters
    ----------
    numerator : float
        Finite signed mass whose quotient overflows floating-point range.
    """
    assert _safe_mass_ratio(numerator, 1e-308) is None
    assert _safe_mass_ratio(numerator, 1e308) == numerator / 1e308
@pytest.mark.parametrize("dtype", ["Float64", "Int64"])
def test_nullable_numeric_bounds_reject_missing_values_with_context(dtype):
    """Report missing nullable numeric values as domain validation errors.

    Parameters
    ----------
    dtype : str
        Pandas nullable numeric dtype used for the input column.
    """
    import pandas as pd

    from basin_bmp_sim.common.parameter_bounds import (
        NONNEGATIVE_DOMAIN, validate_numeric_columns_in_domain,
    )

    valid = pd.DataFrame({"rate": pd.Series([1, 2], dtype=dtype)})
    validate_numeric_columns_in_domain(valid, ["rate"], NONNEGATIVE_DOMAIN, "fixture")
    invalid = pd.DataFrame({"rate": pd.Series([1, None], dtype=dtype)})
    with pytest.raises(ValueError, match="fixture row 1 rate=.*outside"):
        validate_numeric_columns_in_domain(invalid, ["rate"], NONNEGATIVE_DOMAIN, "fixture")
