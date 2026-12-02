from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd
from formulaic import FactorValues
from formulaic.parser.types import Factor
from formulaic.transforms import encode_contrasts
from formulaic.transforms.contrasts import TreatmentContrasts
from formulaic.utils.sentinels import UNSET

if TYPE_CHECKING:
    from formulaic.model_spec import ModelSpec


def factor_interaction(
    data: Any,
    var2: Any = None,
    *args: Any,
    ref: Hashable | None = None,
    ref2: Hashable | None = None,
    bin: dict | None = None,
    bin2: dict | None = None,
    **kwargs: Any,
) -> FactorValues:
    r"""
    Encode categorical regressors and interactions with `i()` in a model formula.

    Write `i(...)` inside a formula passed to `pf.feols()` or another
    estimation function rather than calling `factor_interaction()` directly.

    Parameters
    ----------
    data : array-like
        Categorical variable to encode.
    var2 : array-like, optional
        Optional second variable to interact with. A numeric or Boolean `var2`
        gives continuous slopes; any other `var2` is encoded categorically.
        Wrap a numeric or Boolean `var2` in `C()`, as in `i(f, C(k))`, to
        encode it categorically.
    ref : Hashable, optional
        Reference level to drop from the first variable after any binning.
        Without an explicit reference, contrast coding depends on the intercept
        and whether an interaction is present.
    ref2 : Hashable, optional
        Reference level to drop from a categorical `var2`, after any binning.
        Raises `ValueError` for a continuous `var2`.
    bin : dict, optional
        Mapping `{new_level: [old_levels]}` combining levels in the first
        variable. Unlisted values stay unchanged; `ref` refers to the binned
        labels.
    bin2 : dict, optional
        Same binning rule for a categorical `var2`. Raises `ValueError` for a
        continuous `var2`.

    Returns
    -------
    FactorValues
        Encoded categorical values for Formulaic model-matrix construction.

    Examples
    --------
    Create level indicators with an explicit reference level (see the
    [formula syntax tutorial](/tutorials/formula-syntax.qmd) for event-study
    patterns):

    ```{python}
    import pyfixest as pf

    data = pf.get_data(seed=1234)

    fit = pf.feols("Y ~ i(f1, ref=0)", data)
    fit.tidy().head()
    ```

    Interacting with a continuous variable gives level-specific slopes:

    ```{python}
    pf.feols("Y ~ i(f1, X2, ref=0)", data).tidy().head()
    ```

    Categorical interactions can specify reference levels on both variables:

    ```{python}
    # C() marks the numeric column as categorical.
    data["group"] = data["f2"] % 2
    pf.feols("Y ~ i(X1, C(group), ref=0, ref2=0)", data).tidy()
    ```

    Bin the first variable before constructing indicators:

    ```{python}
    pf.feols("Y ~ i(X1, ref='low', bin={'low': [0, 1]})", data).tidy()
    ```

    Notes
    -----
    Generated column names follow the pattern:

        i(f1)            -> f1::<level>
        i(f1, X2)        -> f1::<level>:X2
        i(f1, C(f2))     -> f1::<level>:f2::<level>

    Passing `ref` or `ref2` drops those reference levels before estimation;
    otherwise, the intercept and collinearity checks determine which level or
    interaction is omitted.

    See Also
    --------
    [pf.iplot()](/reference/report.iplot.qmd) : Plot coefficients created by `i()`.
    [Formula syntax](/tutorials/formula-syntax.qmd) : Indicator references, interactions, and event studies.
    [create_model_matrix()](/reference/estimation.formula.model_matrix.create_model_matrix.qmd) : Inspect materialized coefficient columns.
    """
    factor_name = _get_series_name(data, default="factor")
    var2_name = _get_series_name(var2, default="var") if var2 is not None else None

    def encoder(
        values: Any,
        reduced_rank: bool,
        drop_rows: list[int],
        encoder_state: dict[str, Any],
        model_spec: ModelSpec,
    ) -> FactorValues:
        """Run encoder callback during materialization."""
        # Validated here rather than at the call: formulaic wraps an error raised
        # while evaluating `i(...)` in a FactorEvaluationError, hiding the
        # ValueError from the caller.
        _validate_i_arguments(
            args=args, kwargs=kwargs, var2=var2, ref2=ref2, bin=bin, bin2=bin2
        )
        return _encode_i(
            values=values,
            factor_name=factor_name,
            var2_name=var2_name,
            ref=ref,
            ref2=ref2,
            bin=bin,
            bin2=bin2,
            reduced_rank=reduced_rank,
            drop_rows=drop_rows,
            encoder_state=encoder_state,
            model_spec=model_spec,
        )

    # When var2 is provided, wrap both variables in a dict so that find_nulls()
    # will check both for null values. This ensures drop_rows is correctly populated.
    wrapped_data = {"__data__": data, "__var2__": var2} if var2 is not None else data

    var2_is_factor = var2 is not None and _is_factor_interaction(var2=var2)
    # Only a complete set of factor levels or interaction cells spans the
    # intercept. Explicit references remove groups, and slopes on a numeric
    # second variable never span it, so later terms keep their full rank.
    spans_intercept = ref is None and ref2 is None and (var2 is None or var2_is_factor)
    return FactorValues(
        wrapped_data,
        kind="categorical",
        spans_intercept=spans_intercept,
        encoder=encoder,
    )


def _validate_i_arguments(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    var2: Any,
    ref2: Hashable | None,
    bin: Any,
    bin2: Any,
) -> None:
    """Reject unsupported `i()` forms with an error that names the supported ones."""
    supported = "i(var, var2, ref=, ref2=, bin=, bin2=)"
    if args:
        raise ValueError(
            f"i() takes at most two positional arguments, `var` and `var2`; got "
            f"{len(args) + 2}. Pass the reference level by keyword, as in "
            f"`i(f, X, ref='a2')`. The supported form is `{supported}`."
        )
    if kwargs:
        names = ", ".join(f"`{name}`" for name in kwargs)
        hint = (
            " `keep` is not supported; drop levels with `ref`, `bin` or a "
            "subsample instead."
            if "keep" in kwargs
            else ""
        )
        raise ValueError(
            f"i() does not support the argument(s) {names}.{hint} "
            f"The supported form is `{supported}`."
        )
    for name, value in (("bin", bin), ("bin2", bin2)):
        if value is not None and not isinstance(value, Mapping):
            raise ValueError(
                f"`{name}` of i() must be a dict that maps each new level to the "
                f"values it bins, as in `{name}={{'low': ['a', 'b']}}`; got "
                f"{value!r}. Strings such as 'bin::2' and lists of levels are not "
                "supported."
            )
    if var2 is None:
        for name, value in (("ref2", ref2), ("bin2", bin2)):
            if value is not None:
                raise ValueError(
                    f"`{name}` of i() applies to the second variable, but no "
                    f"`var2` was supplied. Use `i(var, var2, {name}=...)`, or "
                    f"`{name[:-1]}` to refer to `var`."
                )


def _get_series_name(data: Any, default: str = "var") -> str:
    """Extract name from Series/DataFrame column, or return default."""
    if data is None:
        return default
    if isinstance(data, FactorValues):
        data = unwrap_factor_values(data)
    if isinstance(data, pd.Series) and data.name is not None:
        return str(data.name)
    return default


def _encode_i(
    values: Any,
    factor_name: str,
    var2_name: str | None,
    ref: Hashable | None,
    ref2: Hashable | None,
    bin: dict | None,
    bin2: dict | None,
    reduced_rank: bool,
    drop_rows: list[int],
    encoder_state: dict[str, Any],
    model_spec: ModelSpec,
) -> FactorValues:
    """
    Actual encoding logic, called during materialization.

    Uses formulaic's native encode_contrasts + TreatmentContrasts for the core
    dummy encoding, then applies fixest-style naming and handles interactions.
    """
    # Extract values - may be wrapped in dict for null detection
    unwrapped = unwrap_factor_values(values)
    data = unwrapped["__data__"] if var2_name is not None else unwrapped
    var2 = unwrapped.get("__var2__") if var2_name is not None else None
    data = pd.Series(data)
    data.name = factor_name
    data = _observed_levels(data, bins=bin, encoder_state=encoder_state)
    data = data.drop(index=data.index[drop_rows])
    var2_is_numeric = False
    if var2 is not None:
        var2_is_numeric = not _is_factor_interaction(var2=var2)
        if var2_is_numeric and (ref2 is not None or bin2 is not None):
            raise ValueError(
                f"`ref2` and `bin2` apply only to a categorical second variable "
                f"of i(), but `{var2_name}` is numeric and gives continuous "
                f"slopes. To interact two factors, wrap it in `C()`, as in "
                f"`i({factor_name}, C({var2_name}), ref2=...)`."
            )
        var2 = pd.Series(unwrap_factor_values(var2))
        var2.name = var2_name
        if not var2_is_numeric:
            var2 = _observed_levels(var2, bins=bin2, encoder_state=encoder_state)
        var2 = var2.drop(index=var2.index[drop_rows])
    dummies = _encode_factor(
        data,
        ref=ref,
        reduced_rank=reduced_rank and var2 is None,
        encoder_state=encoder_state,
        model_spec=model_spec,
    )
    if var2 is None:
        dummies = dummies.rename(
            columns={level: f"{factor_name}::{level}" for level in dummies.columns}
        )
        return FactorValues(
            dummies,
            kind="categorical",
            # spans_intercept is True only when no reference level was dropped
            # (i.e., ref is None and reduced_rank is False)
            spans_intercept=(ref is None and not reduced_rank),
            column_names=tuple(dummies.columns),
            format="{field}",
        )
    elif var2_is_numeric:
        result = dummies.multiply(var2.to_numpy(dtype=np.float64), axis=0)
        result = result.rename(
            columns={
                level: f"{factor_name}::{level}:{var2_name}"
                for level in dummies.columns
            }
        )
        return FactorValues(
            result,
            kind="numerical",
            spans_intercept=False,
            column_names=tuple(result.columns),
            format="{field}",
        )
    else:
        assert var2_name is not None
        dummies2 = _encode_factor(
            data=var2,
            ref=ref2,
            reduced_rank=False,
            encoder_state=encoder_state,
            model_spec=model_spec,
            ref_name="ref2",
        )
        interacted = pd.DataFrame(
            _interact_dummies(
                left=dummies.to_numpy(),
                right=dummies2.to_numpy(),
            ),
            columns=[
                f"{factor_name}::{l1}:{var2_name}::{l2}"
                for l1 in dummies.columns
                for l2 in dummies2.columns
            ],
            index=dummies.index,
        )
        # Without ref/ref2 the cells span the intercept. Drop the first cell
        # only when the model already spans it (intercept or an earlier
        # full-rank term); otherwise keep every cell.
        spans_intercept = ref is None and ref2 is None
        if spans_intercept and reduced_rank:
            first = get_contrast_levels(encoder_state, factor_name)[0]
            first2 = get_contrast_levels(encoder_state, var2_name)[0]
            interacted = interacted.drop(
                f"{factor_name}::{first}:{var2_name}::{first2}",
                axis=1,
                errors="ignore",
            )
        return FactorValues(
            interacted,
            kind="categorical",
            spans_intercept=spans_intercept and not reduced_rank,
            column_names=tuple(interacted.columns),
            format="{field}",
        )


def _observed_levels(
    series: pd.Series, bins: dict | None, encoder_state: dict[str, Any]
) -> pd.Series:
    """
    Bin a factor and restrict its levels to the values in the supplied data.

    Like fixest, i() fixes the levels before the model drops rows with missing
    values: a level seen only on dropped rows remains a level (and can be the
    reference), while unused categories of a pandas Categorical are not levels.
    """
    if bins is not None:
        series = _apply_binning(series, bins, encoder_state)
    return series.astype("category").cat.remove_unused_categories()


def _encode_factor(
    data: pd.Series,
    ref: Hashable | None,
    reduced_rank: bool,
    encoder_state: dict[str, Any],
    model_spec: ModelSpec,
    ref_name: str = "ref",
) -> pd.DataFrame:
    contrasts_state = get_or_create_contrast_state(encoder_state, str(data.name))
    if (
        isinstance(ref, bool | np.bool_)
        and "levels" not in contrasts_state
        and ref not in data.cat.categories
    ):
        raise ValueError(
            f"`{ref_name}={ref}` of i() is not a level of `{data.name}`. fixest's "
            f"`{ref_name}=TRUE` is not supported; name the level to omit, as in "
            f"`{ref_name}='a2'`."
        )
    dummies = encode_contrasts_with_state(
        data,
        ref=ref,
        levels=contrasts_state.get("levels"),
        reduced_rank=reduced_rank or ref is not None,
        state=contrasts_state,
        model_spec=model_spec,
    )
    if "levels" not in contrasts_state:
        # Store the full category list (including the reference level dropped by
        # reduced_rank) so that during prediction encode_contrasts can correctly
        # identify and drop the same reference level rather than dropping the
        # first level of the already-reduced set.
        levels = contrasts_state.get("categories", dummies.columns.tolist())
        set_contrast_levels(encoder_state, str(data.name), levels)
    return dummies


def _interact_dummies(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.reshape(
        left[:, :, None] * right[:, None, :],
        (len(left), -1),
    )


def _is_factor_interaction(var2: Any) -> bool:
    """Return whether `i(f, var2)` interacts two factors rather than a slope.

    `C(var2)` marks a numeric second variable as a factor.
    """
    marked_factor = (
        isinstance(var2, FactorValues)
        and var2.__formulaic_metadata__.kind is Factor.Kind.CATEGORICAL
    )
    return marked_factor or not _is_numeric(pd.Series(unwrap_factor_values(var2)))


def _is_numeric(series: pd.Series) -> bool:
    """Check whether a second variable encodes numeric slopes.

    Booleans count as numeric: fixest interacts a logical second variable as a
    0/1 slope, not as a factor, including object columns of booleans.
    """
    return pd.api.types.is_numeric_dtype(series) or (
        pd.api.types.is_object_dtype(series)
        and pd.api.types.infer_dtype(series, skipna=True) == "boolean"
    )


def _apply_binning(series: pd.Series, bins: dict, state: dict) -> pd.Series:
    """
    Apply binning: bin={'low': ['a','b'], 'high': ['c','d']}.

    Values not in the mapping are kept unchanged. The mapping is validated and
    cached when it is first built from the estimation data, so prediction reuses
    it; the cache key is per variable, so ``bin`` and ``bin2`` do not collide.
    """
    bin_key = bin_mapping_state_key(str(series.name))
    if bin_key not in state:
        if not bins:
            raise ValueError(
                f"The binning of i() for the variable `{series.name}` is empty. "
                "Map each new level to the values it bins, as in "
                "{'low': ['a', 'b']}."
            )
        mapping = {}
        duplicated = []
        for new_level, old_levels in bins.items():
            if isinstance(old_levels, str) or not isinstance(old_levels, Iterable):
                old_levels = [old_levels]
            old_levels = list(old_levels)
            if not old_levels:
                raise ValueError(
                    f"The binning of i() assigns no values of the variable "
                    f"`{series.name}` to the bin {new_level!r}. "
                    "Supply at least one observed level for that bin."
                )
            for old in old_levels:
                if old in mapping and old not in duplicated:
                    duplicated.append(old)
                mapping[old] = new_level
        if duplicated:
            raise ValueError(
                f"The binning of i() assigns the values {duplicated!r} of the "
                f"variable `{series.name}` to more than one bin. Each value may "
                "belong to only one bin."
            )
        observed = set(series.dropna().unique())
        unmatched = [old for old in mapping if old not in observed]
        if unmatched:
            raise ValueError(
                f"The binning of i() names values that do not occur in the "
                f"variable `{series.name}`. No match was found for {unmatched!r}. "
                "Correct these entries or remove levels you do not wish to bin."
            )
        state[bin_key] = mapping
    return series.replace(state[bin_key])


def get_or_create_contrast_state(
    encoder_state: dict[str, Any], variable: str
) -> dict[str, Any]:
    """Return the nested formulaic encoder state used for one i() contrast."""
    return encoder_state.setdefault(contrast_state_key(variable), {})


def unwrap_factor_values(value: Any) -> Any:
    """Return raw values from formulaic's FactorValues proxy."""
    # formulaic internal: FactorValues is a wrapt proxy; `.__wrapped__` exposes
    # the object consumed by pyfixest's custom encoders.
    return value.__wrapped__ if isinstance(value, FactorValues) else value


def contrast_state_key(variable: str) -> str:
    """Return pyfixest's formulaic encoder-state key for i() contrasts."""
    return f"{_CONTRASTS_PREFIX}{variable}{_CONTRASTS_SUFFIX}"


def is_i_contrast_state_key(key: str) -> bool:
    """Return whether a key stores pyfixest i() contrast state."""
    return key.startswith(_CONTRASTS_PREFIX) and key.endswith(_CONTRASTS_SUFFIX)


def variable_from_contrast_state_key(key: str) -> str:
    """Extract the variable name from a pyfixest i() contrast state key."""
    return key[len(_CONTRASTS_PREFIX) : -len(_CONTRASTS_SUFFIX)]


def get_contrast_levels(encoder_state: Mapping[str, Any], variable: str) -> list[Any]:
    """Return stored i() contrast levels for a variable."""
    return encoder_state[contrast_state_key(variable)]["levels"]


def set_contrast_levels(
    encoder_state: Mapping[str, Any], variable: str, levels: list[Any]
) -> None:
    """Store i() contrast levels in pyfixest's nested formulaic encoder state."""
    encoder_state[contrast_state_key(variable)].update({"levels": levels})


def bin_mapping_state_key(variable: str) -> str:
    """Return pyfixest's formulaic encoder-state key for binned i() levels."""
    return f"{_BIN_MAPPING_PREFIX}{variable}{_BIN_MAPPING_SUFFIX}"


def encode_contrasts_with_state(
    data: pd.Series,
    *,
    ref: Hashable | None,
    levels: Iterable[Any] | None,
    reduced_rank: bool,
    state: dict[str, Any],
    model_spec: ModelSpec,
) -> pd.DataFrame:
    """Call formulaic encode_contrasts with explicit state injection."""
    # formulaic internal: `_state`/`_spec` are normally supplied by formulaic's
    # stateful_transform machinery; pyfixest calls the transform directly.
    encoded = encode_contrasts(
        data,
        contrasts=TreatmentContrasts(base=ref if ref is not None else UNSET),
        levels=levels,
        reduced_rank=reduced_rank,
        output="pandas",
        _state=state,
        _spec=model_spec,
    )
    return unwrap_factor_values(encoded)


_CONTRASTS_PREFIX: Final[str] = "__contrasts_"
_CONTRASTS_SUFFIX: Final[str] = "__"
_BIN_MAPPING_PREFIX: Final[str] = "__bin_mapping_"
_BIN_MAPPING_SUFFIX: Final[str] = "__"
