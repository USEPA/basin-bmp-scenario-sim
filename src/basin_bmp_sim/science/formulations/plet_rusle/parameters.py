"""Parameter names, class labels, defaults and parcel overrides for PLET/RUSLE."""
from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Mapping, Optional, Sequence, Union

from basin_bmp_sim.common.columns import COL_PID

if TYPE_CHECKING:
    import pandas as pd


PLET_REQUIRED_PARAMETERS = frozenset({"land_cover"})

# PLET/RUSLE parameter schema and lookup metadata
PLET_CLASSIFICATION_PARAMETERS = ("land_cover", "hsg")
PLET_LAND_COVERS = ("urban", "cropland", "pastureland", "forest", "user_defined")
PLET_HSG_VALUES = ("A", "B", "C", "D")
PLET_DERIVED_PARAMETERS = ("cn", "infiltration_fraction")
PLET_REQUIRED_INPUTS = (
    "avg_rain_in",
    "rain_days",
    "runoff_day_fraction",
    "land_cover",
    "hsg",
)
PLET_REQUIRED_RESOLVED_INPUTS = (
    "rain_days",
    "runoff_day_fraction",
    "cn",
    "infiltration_fraction",
)
RUSLE_REQUIRED_INPUTS = ("r", "k", "ls", "c", "p")
PLET_LAND_COVER_ALIASES = {
    "urban": "urban",
    "developed": "urban",
    "cropland": "cropland",
    "crop": "cropland",
    "row_crop": "cropland",
    "row_crops": "cropland",
    "pasture": "pastureland",
    "pastureland": "pastureland",
    "forest": "forest",
    "forested": "forest",
    "woodland": "forest",
    "woods": "forest",
    "user_defined": "user_defined",
    "userdefined": "user_defined",
}
PLET_PARAMETER_ALIASES = {
    "annual_rainfall_in": "annual_precip_in",
    "avg_rain": "avg_rain_in",
    "average_rain": "avg_rain_in",
    "average_rain_in": "avg_rain_in",
    "average_rainfall": "avg_rain_in",
    "average_rainfall_in": "avg_rain_in",
    "annual_precipitation_in": "annual_precip_in",
    "ar": "annual_precip_in",
    "rdays": "rain_days",
    "rainfall_correction": "rain_correction_fraction",
    "rcor": "rain_correction_fraction",
    "rain_day_correction": "runoff_day_fraction",
    "rdcor": "runoff_day_fraction",
    "curve_number": "cn",
    "land_use": "land_cover",
    "landuse": "land_cover",
    "land_cover_class": "land_cover",
    "land_cover_classification": "land_cover",
    "hydrologic_soil_group": "hsg",
    "soil_hydrologic_group": "hsg",
    "soil_group": "hsg",
    "hsg_classification": "hsg",
    "shg": "hsg",
    "initial_abstraction_ratio": "ia_ratio",
    "alpha": "ia_ratio",
    "rusle_r": "r",
    "rusle_k": "k",
    "rusle_ls": "ls",
    "rusle_c": "c",
    "rusle_p": "p",
    "delivery_ratio": "sdr",
    "sediment_delivery_ratio": "sdr",
    "soil_n_percent": "sediment_n_pct",
    "soil_p_percent": "sediment_p_pct",
    "enrichment": "enrichment_ratio",
    "infiltration_frac": "infiltration_fraction",
    "infiltration_factor": "infiltration_fraction",
    "gw_infiltration_fraction": "infiltration_fraction",
    "groundwater_infiltration_fraction": "infiltration_fraction",
    "shallow_subsurface_fraction": "fraction_subsurface_shallow",
    "fraction_shallow_subsurface": "fraction_subsurface_shallow",
    "subsurface_shallow_fraction": "fraction_subsurface_shallow",
}

RUSLE_PARAMETER_NAMES = (
    "r", "k", "ls", "c", "p", "sdr",
    "sediment_n_pct", "sediment_p_pct", "enrichment_ratio",
)

PLET_PATHWAY_VALUES = ("surface", "subsurface")

def canonical_parameter_name(value: Any) -> str:
    """Normalize an input parameter label to the internal canonical name.

    The loader accepts multiple spellings and aliases for user-authored input
    tables. This helper collapses those variants to a single lowercase,
    underscore-delimited key so the rest of the module can work with one
    consistent naming scheme.

    Parameters
    ----------
    value : Any
        Raw parameter name from an input table.

    Returns
    -------
    str
        Canonical parameter name.
    """

    label = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    return PLET_PARAMETER_ALIASES.get(label, label)


def normalize_plet_land_cover(value: Any) -> str:
    """Normalize a PLET land-cover classification.

    Parameters
    ----------
    value : Any
        Raw land-cover label from a PLET input row.

    Returns
    -------
    str
        One of the canonical values in ``PLET_LAND_COVERS``.

    Raises
    ------
    ValueError
        If the classification is empty or is not represented in PLET's
        reference curve-number table.
    """

    label = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    canonical = PLET_LAND_COVER_ALIASES.get(label)
    if canonical is None:
        allowed = ", ".join(PLET_LAND_COVERS)
        raise ValueError(
            f"Unsupported PLET land_cover classification {value!r}; "
            f"expected one of: {allowed}"
        )
    return canonical


def normalize_plet_hsg(value: Any) -> str:
    """Normalize a PLET hydrologic soil group classification.

    Parameters
    ----------
    value : Any
        Raw hydrologic soil group label.

    Returns
    -------
    str
        One of ``A``, ``B``, ``C``, or ``D``.

    Raises
    ------
    ValueError
        If the supplied value is not a single PLET HSG class.
    """

    label = str(value).strip().upper()
    if label not in PLET_HSG_VALUES:
        raise ValueError(
            f"Unsupported PLET hsg classification {value!r}; expected one of: "
            f"{', '.join(PLET_HSG_VALUES)}"
        )
    return label


def _plet_parameter_defaults(pollutants: Sequence[str]) -> Dict[str, float]:
    """Return the centralized PLET/RUSLE parameter defaults.

    Parameters
    ----------
    pollutants : Sequence[str]
        Pollutant names in model order.

    Returns
    -------
    Dict[str, float]
        Centralized default PLET/RUSLE parameter values.
    """
    defaults: Dict[str, float] = {
        # Required PLET inputs are intentionally excluded. Missing required
        # variables must fail validation rather than being synthesized.
        "ia_ratio": 0.0,
        "runoff_multiplier": 1.0,
        "groundwater_multiplier": 1.0,
        "sediment_multiplier": 1.0,
        "sediment_delivery_multiplier": 1.0,
        "enrichment_ratio": 2.0,
        "sediment_n_pct": 0.0,
        "sediment_p_pct": 0.0,
    }
    for pollutant in pollutants:
        defaults[f"load_multiplier_{str(pollutant).lower()}"] = 1.0
    return defaults


def apply_plet_parameter_defaults(
    parameters: Mapping[str, Any],
    pollutants: Sequence[str] = (),
) -> Dict[str, Any]:
    """Return a parameter mapping with centralized PLET/RUSLE defaults applied.

    Parameters
    ----------
    parameters : Mapping[str, Any]
        Model parameter values keyed by canonical parameter name.
    pollutants : Sequence[str]
        Pollutant names in model order.

    Returns
    -------
    Dict[str, Any]
        Parameter mapping with centralized defaults applied.
    """
    out = dict(parameters)
    for parameter, value in _plet_parameter_defaults(pollutants).items():
        if parameter not in out or out[parameter] is None:
            out[parameter] = value
    return out


class _ParcelRowIndex:
    """Select parcel rows using transient positions into an unchanged table.

    Numeric and textual PID indexes retain the lookup's original pandas
    conversion rules. ``keys`` optionally identifies duplicate rows; its
    values are not scientific statistics and no sampling occurs here.
    """

    def __init__(self, table: Optional[pd.DataFrame], keys=None) -> None:
        """Prepare default row positions for one table-processing call.

        Parameters
        ----------
        table : pandas.DataFrame or None
            Unchanged source rows. Null PIDs supply defaults; ``None`` or an
            empty table supplies no row positions.
        keys : pandas.Series or None, optional
            Duplicate keys aligned positionally with the source table. The
            last matching occurrence survives when rows are selected.
        """
        self.table = table
        self.keys = keys
        self._numeric = None
        self._text = None
        self._row_values = None
        self._row_columns = None
        self._row_attrs = None
        self._row_allows_duplicate_labels = True
        self._row_canonical_parameters = False
        if table is None or table.empty:
            self.defaults = ()
            self._nonnull = ()
        else:
            nulls = table[COL_PID].isna().to_numpy()
            self.defaults = tuple(i for i, missing in enumerate(nulls) if missing)
            self._nonnull = tuple(i for i, missing in enumerate(nulls) if not missing)

    def _group_positions(self, values):
        """Group source positions while preserving the converted PID dtype.

        Parameters
        ----------
        values : pandas.Series
            Numeric or textual PID values aligned with the source rows.

        Returns
        -------
        tuple
            Unique pandas PID labels and their source-position tuples. Rows
            whose original PID is null remain separate default positions.
        """
        import pandas as pd

        codes, labels = pd.factorize(values, sort=False)
        groups = [[] for _ in labels]
        for position in self._nonnull:
            code = codes[position]
            if code >= 0:
                groups[code].append(position)
        return pd.Index(labels), tuple(tuple(group) for group in groups)

    def positions(self, pid) -> tuple[int, ...]:
        """Return defaults followed by exact matches in their source order.

        Parameters
        ----------
        pid : int or str
            Query identifier. Integer-convertible queries use pandas numeric
            matching; other queries use the original string comparison.

        Returns
        -------
        tuple of int
            Default and exact source-row positions before duplicate removal.
        """
        if self.table is None or self.table.empty:
            return ()
        import pandas as pd

        try:
            target = int(pid)
            if self._numeric is None:
                self._numeric = self._group_positions(
                    pd.to_numeric(self.table[COL_PID], errors="coerce")
                )
            labels, groups = self._numeric
            # pandas Boolean comparisons accept numeric zero/one, whereas
            # a Boolean Index deliberately rejects integer get_loc keys.
            if pd.api.types.is_bool_dtype(labels.dtype):
                if target not in (0, 1):
                    return self.defaults
                target = bool(target)
        except (TypeError, ValueError):
            if self._text is None:
                self._text = self._group_positions(self.table[COL_PID].astype(str))
            labels, groups = self._text
            target = str(pid)
        try:
            exact = groups[labels.get_loc(target)]
        except KeyError:
            exact = ()
        return self.defaults + exact

    def _selected_positions(self, pid) -> list[tuple[int, int]]:
        """Resolve survivor ranks and source positions without materializing rows.

        Duplicates retain their order within defaults followed by exact rows.
        Series.duplicated keeps pandas' raw-label/null handling for callers
        whose keys are not canonical parameter strings.

        Parameters
        ----------
        pid : int or str
            Parcel identifier whose matching table rows are requested.

        Returns
        -------
        list of tuple of int
            Each survivor's rank in the combined default/exact sequence and
            its position in the source table, in retained order.
        """
        positions = self.positions(pid)
        ranks = range(len(positions))
        if self.keys is not None and positions:
            keep = ~self.keys.iloc[list(positions)].duplicated(keep="last").to_numpy()
            ranks = [i for i, retained in enumerate(keep) if retained]
        return [(rank, positions[rank]) for rank in ranks]

    def select(self, pid):
        """Copy surviving rows with their original combined-sequence ranks.

        Parameters
        ----------
        pid : int or str
            Parcel identifier whose matching table rows are requested.

        Returns
        -------
        pandas.DataFrame
            Independent selected frame with unchanged columns and column
            dtypes. Requires a DataFrame source.
        """
        selected_positions = self._selected_positions(pid)
        selected = self.table.iloc[[position for _, position in selected_positions]].copy()
        selected.index = [rank for rank, _ in selected_positions]
        return selected

    def iter_rows(self, pid, *, canonical_parameters: bool = False) -> Iterator[pd.Series]:
        """Yield fresh rows using one iterrows-compatible matrix per pass.

        Parameters
        ----------
        pid : int or str
            Parcel identifier whose surviving rows are requested.
        canonical_parameters : bool, optional
            Add or replace ``_canonical_parameter`` before pandas combines
            column dtypes, matching parameter-row iteration. Concentration
            rows retain the source frame's unmodified common dtype.

        Yields
        ------
        pandas.Series
            A copied surviving row named by its combined-sequence rank, with
            independent values and metadata matching the previous iterrows
            path. No distribution statistics are parsed here.

        Notes
        -----
        The matrix is initialized only for a nonempty selection and belongs
        to this transient index. Source tables must remain unchanged during
        the processing pass. A fresh column index for each selection prevents
        row-index metadata edits from reaching the source or later selections.
        """
        selected_positions = self._selected_positions(pid)
        if not selected_positions:
            return
        import pandas as pd

        if self._row_values is None or self._row_canonical_parameters != canonical_parameters:
            frame = self.table
            if canonical_parameters:
                frame = frame.assign(
                    _canonical_parameter=frame["parameter"].map(canonical_parameter_name)
                )
            self._row_values = frame.values
            self._row_columns = frame.columns
            self._row_attrs = deepcopy(frame.attrs)
            self._row_allows_duplicate_labels = frame.flags.allows_duplicate_labels
            self._row_canonical_parameters = canonical_parameters
        values = self._row_values
        attrs = self._row_attrs
        allows_duplicate_labels = self._row_allows_duplicate_labels
        columns = self._row_columns.copy(deep=True)
        for rank, position in selected_positions:
            row = pd.Series(values[position], index=columns, name=rank, copy=True)
            if attrs:
                row.attrs = deepcopy(attrs)
            row.flags.allows_duplicate_labels = allows_duplicate_labels
            yield row


def _parameter_row_index(table: Optional[pd.DataFrame]) -> _ParcelRowIndex:
    """Index canonical parameter keys once for a parcel-processing loop.

    Parameters
    ----------
    table : pandas.DataFrame or None
        Parameter rows containing PID and parameter labels, if available.

    Returns
    -------
    _ParcelRowIndex
        Transient row-selection metadata with canonical duplicate keys.
    """
    keys = (None if table is None or table.empty
            else table["parameter"].map(canonical_parameter_name))
    return _ParcelRowIndex(table, keys)


def _rows_for_pid(
    table: Optional[pd.DataFrame], pid: Union[int, str], *,
    row_index: Optional[_ParcelRowIndex] = None,
) -> List[pd.Series]:
    """Resolve NULL default rows plus parcel-specific overrides for one parcel.

    Parameters
    ----------
    table : pandas.DataFrame or None
        Long-form parameter table containing ``pid``; null-PID rows provide
        defaults and exact PID rows provide overrides.
    pid : int or str
        Parcel identifier whose default and overriding parameter rows are
        requested.
    row_index : _ParcelRowIndex or None, optional
        Transient index prepared once for this table and processing loop.

    Returns
    -------
    List[pd.Series]
        One effective row per canonical parameter, with parcel-specific rows
        taking precedence over matching NULL-PID defaults.
    """
    if table is None or table.empty:
        return []

    index = row_index if row_index is not None else _parameter_row_index(table)
    return list(index.iter_rows(pid, canonical_parameters=True))
