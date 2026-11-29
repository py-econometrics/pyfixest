"""Typed state of a fitted model; see ADR 0001.

Frozen dataclasses prevent field rebinding, not mutation of contained NumPy
arrays. Mark shared arrays read-only where ownership requires it, and copy only
at ownership boundaries. A published field keeps its type and domain for the
fit's lifetime: solver scratch never replaces demeaned data, and observation
weights stay unchanged after preparation, with working weights held separately.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, get_args

import numpy as np
from numpy.typing import NDArray

from pyfixest.demeaners import AnyDemeaner, LsmrDemeaner
from pyfixest.estimation.internals.literals import (
    QuantregMethodOptions,
    SolverOptions,
    VcovFamilyOptions,
    VcovTypeOptions,
    WaldDistributionOptions,
    WeightsTypeOptions,
)
from pyfixest.estimation.internals.retention import RetentionPolicy
from pyfixest.utils.utils import Ssc

if TYPE_CHECKING:
    from pyfixest.estimation.formula.model_matrix import _ModelSpecMapping
    from pyfixest.estimation.formula.parse import Formula
    from pyfixest.estimation.internals.families import InferenceDist
    from pyfixest.estimation.models.feols_ import Feols
_VCOV_STRINGS: tuple[str, ...] = get_args(VcovTypeOptions)
_VCOV_CLUSTER_KEYS = ("CRV1", "CRV3")
_VCOV_KWARGS_KEYS = ("lag", "time_id", "panel_id")
_HAC_KWARGS_HINT = {
    "NW": (
        "Pass it as vcov_kwargs={'time_id': 'year', 'lag': 2}, adding "
        "'panel_id' for panel data; 'lag' is required without 'panel_id'."
    ),
    "DK": "Pass vcov_kwargs={'time_id': 'year', 'panel_id': 'unit'}, optionally with 'lag'.",
}


@dataclass(frozen=True, slots=True, kw_only=True)
class EstimationOptions:
    """Estimation options a fitted model was built with.

    Access as ``fit.options``. Retained with both ``store_data=False`` and ``lean=True``.

    Every model class publishes one value as
    ``fit.options``, so the options a result was produced with can be read
    back from the result itself. GLM and quantile fits publish the
    estimator-specific extensions below. The value survives
    ``store_data=False`` and ``lean=True``, which it describes through
    `retention`.

    Parameters
    ----------
    ssc : Ssc
        Small-sample correction options, as built by
        [ssc()](/reference/utils.utils.ssc.qmd).
    drop_singletons : bool
        Whether singleton fixed-effect levels were dropped
        (``fixef_rm="singleton"``).
    drop_intercept : bool
        Whether the intercept was removed from the design.
    weights : str or None
        Name of the observation-weight column, or ``None`` for an unweighted
        fit.
    weights_type : str or None
        Configured weight interpretation: ``"aweights"`` (analytic) or
        ``"fweights"`` (frequency). An unweighted fit can still retain
        ``"aweights"`` here; check ``weights`` or ``has_weights`` to determine
        whether observation weights were supplied.
    offset : str or None
        Offset column name or expression for a GLM fit, or ``None``.
    collin_tol : float
        Tolerance of the rank check that drops collinear columns.
    solver : str
        Linear solver used for the least-squares steps.
    demeaner : MapDemeaner or LsmrDemeaner
        Resolved fixed-effect demeaner configuration.
    store_data : bool
        Whether the estimation data and formula state were retained.
    copy_data : bool
        Whether input data was copied before fitting. ``False`` allows
        estimation to modify the caller's data.
    lean : bool
        Whether the large fit products were dropped after estimation.
    context : Mapping[str, Any]
        Variables available to Formulaic when materializing the model
        matrix, resolved from the public ``context`` argument.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 | f1", pf.get_data(), weights="weights")
    fit.options.weights, fit.options.weights_type, fit.options.demeaner
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd),
    [model storage](/reference-guide/model-storage.qmd).
    """

    ssc: Ssc
    drop_singletons: bool
    drop_intercept: bool
    weights: str | None
    weights_type: WeightsTypeOptions | None
    offset: str | None
    collin_tol: float
    solver: SolverOptions
    demeaner: AnyDemeaner
    store_data: bool
    copy_data: bool
    lean: bool
    context: Mapping[str, Any]

    @property
    def has_weights(self) -> bool:
        """Whether the fit used user-supplied observation weights."""
        return self.weights is not None

    @property
    def fixef_tol(self) -> float:
        """Stopping tolerance of the demeaner.

        LSMR takes two tolerances; the backends that expose only one collapse
        them to their maximum, as `LsmrDemeaner` documents.
        """
        demeaner = self.demeaner
        if isinstance(demeaner, LsmrDemeaner):
            return max(demeaner.fixef_atol, demeaner.fixef_btol)
        return demeaner.fixef_tol

    @property
    def retention(self) -> RetentionPolicy:
        """Storage policy the fitted model was cleaned up under."""
        return RetentionPolicy(store_data=self.store_data, lean=self.lean)


@dataclass(frozen=True, slots=True, kw_only=True)
class GlmEstimationOptions(EstimationOptions):
    """Estimation options of a GLM fit, including the IWLS options.

    Access as ``fit.options``. Includes the shared fields described by ``EstimationOptions``.

    Published as ``fit.options`` by `feglm()` and `fepois()` fits. The family
    itself is not an option and is not carried here.

    Parameters
    ----------
    maxiter : int
        Maximum number of IWLS iterations.
    tol : float
        Convergence tolerance of the IWLS iteration.
    separation_check : list[str] or None
        Separation-detection methods run before estimation, or ``None`` when
        the check was skipped.
    accelerate : bool
        Whether the accelerated demeaning path of Stammann (2018) was used.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.fepois("Y ~ X1 | f1", pf.get_data(model="Fepois"))
    fit.options.maxiter, fit.options.tol
    ```

    See Also
    --------
    [EstimationOptions](/reference/estimation.state.EstimationOptions.qmd),
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    maxiter: int
    tol: float
    separation_check: list[str] | None
    accelerate: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class QuantregEstimationOptions(EstimationOptions):
    """Estimation options of a quantile-regression fit.

    Access as ``fit.options``. Includes the shared fields described by ``EstimationOptions``.

    Published as ``fit.options`` by `quantreg()` fits.

    Parameters
    ----------
    quantile : float
        The quantile of the conditional distribution that was fitted.
    method : str
        ``"fn"`` for Frisch-Newton, or ``"pfn"`` for its preprocessed variant.
    quantile_tol : float
        Convergence tolerance of the interior point solver.
    quantile_maxiter : int or None
        Maximum number of solver iterations; ``None`` defers to the solver's
        sample-size-dependent default.
    seed : int or None
        Seed of the subsampling draws of the ``"pfn"`` method.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.quantreg("Y ~ X1", pf.get_data(), quantile=0.25)
    fit.options.quantile, fit.options.method
    ```

    See Also
    --------
    [EstimationOptions](/reference/estimation.state.EstimationOptions.qmd),
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    quantile: float
    method: QuantregMethodOptions
    quantile_tol: float
    quantile_maxiter: int | None
    seed: int | None


@dataclass(frozen=True)
class SampleSplit:
    """The sample one model of a `split` or `fsplit` estimation is fitted on.

    Access as ``fit.model.sample_split``. The value is ``None`` on an unsplit result.

    Parameters
    ----------
    var : str
        Name of the `split` or `fsplit` variable by which the estimation
        sample was split.
    value : str, int, float, or None
        Value of `var` the model was fit on. ``None`` for the full-sample
        fit of an `fsplit` estimation, which keeps every row where `var`
        is not missing.

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    var: str
    value: str | int | float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelDescription:
    """What a fitted model estimates: its formula, estimator, and design names.

    Access as ``fit.model``. Retained with both ``store_data=False`` and ``lean=True``.

    Every fitted model publishes one value as ``fit.model``. The formula-time
    fields are known when estimation starts. The matrix-time fields
    (`depvar`, `fixed_effects`, `interacted_covariates`, and `model_spec`) are
    only known once the model matrix exists, and are empty (``""``, ``()``,
    and ``None``) until the description is republished with them. The value
    survives ``store_data=False`` and ``lean=True``.

    Parameters
    ----------
    parsed_formula : Formula
        The parsed formula, with its stages, fixed effects, and instruments.
    method : str
        Name of the estimator: the estimation function that fitted the model
        (``"feols"``, ``"fepois"``, ``"feglm-logit"``, ``"quantreg_fn"``, and
        so on), or the DiD estimator for fits returned by `event_study()`
        (``"twfe"``, ``"saturated"``) and `did2s()` (``"did2s"``), which
        republish the description of their underlying `feols()` fit with it.
        `summary()` labels the estimation with it, and refits such as the
        CRV3 jackknife dispatch on it.
    is_iv : bool
        Whether a model with instrumental variables was fitted.
    model_name : str
        Key the model is stored under in a multiple-estimation result.
    sample_split : SampleSplit or None
        The variable and value by which the estimation sample was split.
        ``None`` for an unsplit fit.
    inference_dist : InferenceDist
        Reference distribution of the coefficient p-values and confidence
        bounds: Student's t for OLS, IV, quantile, and Gaussian GLM fits, the
        normal distribution for the other GLM families.
    depvar : str
        Name of the dependent-variable column of the model matrix.
    fixed_effects : tuple[str, ...]
        Names of the absorbed fixed effects in formula order, as fixest's
        `fixef_vars`; empty when the model has none.
    interacted_covariates : tuple[str, ...]
        Names of the coefficients generated by the `i()` interaction syntax,
        which `iplot()` plots; empty when the formula has no `i()` term.
    model_spec : Mapping[str, formulaic.ModelSpec] or None
        Formulaic specification of each model-matrix stage, which `predict()`
        and `fixef()` materialize `newdata` with. It is left out of the repr
        because it prints the full encoder state of every stage.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 + i(f2) | f1", pf.get_data())
    fit.model.method, fit.model.depvar, fit.model.fixed_effects
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    parsed_formula: Formula
    method: str
    is_iv: bool
    model_name: str
    sample_split: SampleSplit | None
    inference_dist: InferenceDist
    depvar: str = ""
    fixed_effects: tuple[str, ...] = ()
    interacted_covariates: tuple[str, ...] = ()
    model_spec: _ModelSpecMapping | None = field(default=None, repr=False)

    @property
    def formula(self) -> str:
        """The expanded formula, preserving quoting, expressions, and intercepts."""
        return self.parsed_formula.render()

    @property
    def has_fixef(self) -> bool:
        """Whether the model absorbs fixed effects."""
        return bool(self.fixed_effects)

    @property
    def fixef(self) -> str:
        """The fixed effects in the ``+``-joined spelling of the formula.

        Empty when the model has none.
        """
        return "+".join(self.fixed_effects)


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservationWeights:
    """Canonical observation weights retained by a fitted model.

    Access as ``fit.observation_weights``. Removed by ``lean=True``.

    ``values`` are always user-scale weights; ``None`` means no weights.
    Observation counts, including the frequency-weight sum, live in
    ``EstimationSample``.

    Parameters
    ----------
    values : NDArray[np.float64] or None
        Flat, user-scale observation weights. ``None`` for an unweighted fit.
    weights_type : str or None
        ``"aweights"`` (analytic), ``"fweights"`` (frequency), or ``None``
        for an unweighted fit.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1", pf.get_data(), weights="weights")
    fit.observation_weights.values[:3]
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd),
    [model storage](/reference-guide/model-storage.qmd).
    """

    values: NDArray[np.float64] | None
    weights_type: WeightsTypeOptions | None

    def __post_init__(self) -> None:
        # `unweighted()` and `from_values()` are the only constructors used by
        # the estimators; this guard catches direct misconstruction.
        if self.values is not None and self.weights_type is None:
            raise ValueError("Weighted observations must declare a `weights_type`.")

    @classmethod
    def unweighted(cls) -> ObservationWeights:
        """Construct the representation of an unweighted fit."""
        return cls(values=None, weights_type=None)

    @classmethod
    def from_values(
        cls,
        weights: NDArray[np.float64],
        *,
        weights_type: WeightsTypeOptions,
    ) -> ObservationWeights:
        """Construct canonical weighted state from user-scale weights."""
        observation_weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        return cls(values=observation_weights, weights_type=weights_type)

    @property
    def is_weighted(self) -> bool:
        """Whether this state contains user-supplied observation weights."""
        return self.values is not None


@dataclass(frozen=True, slots=True, kw_only=True)
class DroppedRowCounts:
    """Counts of rows removed at each sample-filtering stage.

    Access as ``fit.sample_info.dropped_by_stage``. Retained with both storage options.

    Counts are mutually exclusive and stages run in field order, matching
    ``DropStageOptions``. Sample splitting is not a filtering stage.

    Parameters
    ----------
    missing : int
        Rows with a missing value in any formula variable.
    infinite : int
        Rows with an infinite value in a materialized column.
    zero_weight : int
        Rows with an observation weight of zero.
    singleton : int
        Rows removed as singleton fixed-effect levels (``fixef_rm="singleton"``).
    separation : int
        Rows removed by the GLM separation check.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 | f1", pf.get_data())
    fit.sample_info.dropped_by_stage
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    missing: int = 0
    infinite: int = 0
    zero_weight: int = 0
    singleton: int = 0
    separation: int = 0

    @property
    def total(self) -> int:
        """Number of dropped rows over all stages."""
        return (
            self.missing
            + self.infinite
            + self.zero_weight
            + self.singleton
            + self.separation
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class EstimationSample:
    """Summary of the sample used to fit a model.

    Access as ``fit.sample_info``. Retained with both storage options.

    ``dropped_row_index`` holds zero-based row positions within the estimator
    input after sample splitting.

    Parameters
    ----------
    dropped_row_index : frozenset[int]
        Positions of the rows dropped by any filtering stage.
    n_rows : int
        Number of physical fitted rows.
    n_obs : int or float
        ``n_rows``, or the weight sum for frequency weights.
    dropped_by_stage : DroppedRowCounts
        Dropped rows by filtering stage; their total equals
        ``len(dropped_row_index)``.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 | f1", pf.get_data())
    fit.sample_info.n_rows, fit.sample_info.n_obs, fit.sample_info.dropped_by_stage.missing
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    dropped_row_index: frozenset[int]
    n_rows: int
    n_obs: int | float
    dropped_by_stage: DroppedRowCounts

    def __post_init__(self) -> None:
        if self.dropped_by_stage.total != len(self.dropped_row_index):
            raise ValueError(
                "Dropped-row counts must sum to the size of the dropped row index."
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class FixedEffectCounts:
    """Level counts of the absorbed fixed effects in the estimation sample.

    Access as ``fit.fixef_counts``. Retained with both storage options.

    Parameters
    ----------
    n_levels_by_fe : tuple[int, ...]
        Number of levels of each fixed effect after sample filtering, in the
        order of `ModelDescription.fixed_effects`. A fixed effect left with a
        single level, e.g. by the GLM separation check, still counts.
    has_intercept_by_fe : tuple[bool, ...]
        Whether each fixed effect has level-specific intercepts. Slope-only
        effects such as `f1[[z]]` have none.
    n_slopes_by_fe : tuple[int, ...]
        Number of varying-slope variables of each fixed effect; `f1[z1, z2]`
        has two.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 | f1 + f2", pf.get_data())
    counts = fit.fixef_counts
    counts.n_levels_by_fe, counts.n_fixef, counts.n_levels, counts.fixef_dof
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    n_levels_by_fe: tuple[int, ...] = ()
    has_intercept_by_fe: tuple[bool, ...] = ()
    n_slopes_by_fe: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not (
            len(self.n_levels_by_fe)
            == len(self.has_intercept_by_fe)
            == len(self.n_slopes_by_fe)
        ):
            raise ValueError("Fixed-effect counts must describe every fixed effect.")

    @property
    def n_fixef(self) -> int:
        """Number of fixed effects with intercepts; ``Y ~ X | f1 + f2[[z]]`` has one."""
        return sum(self.has_intercept_by_fe)

    @property
    def n_levels(self) -> int:
        """Levels summed over the fixed effects with intercepts."""
        return sum(
            n_levels
            for n_levels, has_intercept in zip(
                self.n_levels_by_fe, self.has_intercept_by_fe, strict=True
            )
            if has_intercept
        )

    @property
    def n_slope_coefficients(self) -> int:
        """Number of varying-slope coefficients, one per level and slope."""
        return sum(
            n_levels * n_slopes
            for n_levels, n_slopes in zip(
                self.n_levels_by_fe, self.n_slopes_by_fe, strict=True
            )
        )

    @property
    def fixef_dof(self) -> int:
        """Degrees of freedom consumed by the fixed effects.

        Intercepts consume ``sum(n_levels - 1) + 1`` over the effects with
        intercepts; every varying-slope coefficient consumes one more.
        """
        intercept_dof = self.n_levels - self.n_fixef + 1 if self.n_fixef else 0
        return intercept_dof + self.n_slope_coefficients


@dataclass(frozen=True, slots=True, kw_only=True)
class CollinearityCheck:
    """Result of one rank check that removes collinear design columns.

    Access as ``fit.collinearity``. IV fits also expose ``fit.collinearity_instruments``.

    Parameters
    ----------
    dropped_coef_names : tuple[str, ...]
        Names of the columns removed, in input order. Empty when the design
        had full rank.
    mask : tuple[bool, ...]
        One entry per checked column, ``True`` where the column was dropped.
    coefnames : tuple[str, ...]
        Names of the retained columns, in input order.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    data = pf.get_data()
    fit = pf.feols("Y ~ X1 + f1 | f1", data)
    fit.collinearity.dropped_coef_names, fit.collinearity.coefnames
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    dropped_coef_names: tuple[str, ...]
    mask: tuple[bool, ...]
    coefnames: tuple[str, ...]

    @property
    def any_dropped(self) -> bool:
        """Whether the check removed at least one column."""
        return bool(self.dropped_coef_names)

    def select(self, columns: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return `columns` without the columns this check dropped.

        The argument must have one column per entry of ``mask``, in the same
        order as the checked matrix. Returns the input unchanged when the
        design had full rank.
        """
        if not self.any_dropped:
            return columns
        return np.delete(columns, np.asarray(self.mask), axis=1)


@dataclass(frozen=True, slots=True, kw_only=True)
class WithinLinearData:
    """Response and regressors after demeaning by the fixed effects.

    Access as ``fit.within_data``. Used by OLS and quantile results; removed by ``lean=True``.

    Without fixed effects, the arrays retain their original values. When
    observation weights are supplied, demeaning uses those weights.
    These arrays have not been multiplied by square-root observation weights.

    Parameters
    ----------
    response : NDArray[np.float64]
        Demeaned response, shape `(n_rows, 1)`.
    design : NDArray[np.float64]
        Demeaned regressors after removing collinear columns,
        shape `(n_rows, n_coefficients)`.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 | f1", pf.get_data())
    fit.within_data.design.shape
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd),
    [model storage](/reference-guide/model-storage.qmd).
    """

    response: NDArray[np.float64]
    design: NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True)
class WithinIvData(WithinLinearData):
    """Response, regressors, and instruments after demeaning by the fixed effects.

    Access as ``fit.within_data``. Available on IV results; removed by ``lean=True``.

    ``design`` is the design matrix, including the endogenous regressors.
    ``instruments`` is the instrument matrix, which includes the exogenous
    regressors.
    Every array is demeaned using the observation weights when supplied, but
    is not multiplied by their square roots. Without fixed effects, the
    arrays retain their original values.

    Parameters
    ----------
    response : NDArray[np.float64]
        Demeaned response, shape `(n_rows, 1)`.
    design : NDArray[np.float64]
        Demeaned regressors, including endogenous regressors, after removing
        collinear columns, shape `(n_rows, n_coefficients)`.
    instruments : NDArray[np.float64]
        Demeaned instruments, including exogenous regressors, after removing
        collinear columns, shape `(n_rows, n_instruments)`.
    endogenous : NDArray[np.float64]
        Demeaned endogenous regressor, shape `(n_rows, 1)`.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X2 + [X1 ~ Z1] | f1", pf.get_data())
    fit.within_data.instruments.shape
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd),
    [model storage](/reference-guide/model-storage.qmd).
    """

    instruments: NDArray[np.float64]
    endogenous: NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True)
class GlmWorkingState:
    """Final GLM IWLS state in within scale.

    Access as ``fit.working_state``. Available on GLM and Poisson results; removed by ``lean=True``.

    ``working_weights`` are the IWLS weights of the last iteration,
    ``W_i = w_i / (g'(mu_i)^2 V(mu_i))``, where ``w_i`` is the user-supplied
    observation weight (one when unweighted). They therefore already contain
    the observation weights, which live separately and unchanged in
    ``ObservationWeights``; nothing downstream multiplies by ``w`` again. For
    the Gaussian family ``W`` equals ``w``. Square-root weighted arrays are
    solver-local temporaries and deliberately absent.

    Parameters
    ----------
    working_response_within : NDArray[np.float64]
        Final within-scale working response, shape `(n_rows,)`.
    design_within : NDArray[np.float64]
        Demeaned working regressors after removing collinear columns,
        shape `(n_rows, n_coefficients)`.
    working_weights : NDArray[np.float64]
        Final IWLS weights including observation weights, shape `(n_rows,)`.
    eta : NDArray[np.float64]
        Linear predictor including any offset, shape `(n_rows,)`.
    mu : NDArray[np.float64]
        Response mean, shape `(n_rows,)`.
    response_residuals : NDArray[np.float64]
        Observed response minus its mean, shape `(n_rows,)`.
    working_residuals : NDArray[np.float64]
        Within working response minus design times coefficients, shape `(n_rows,)`.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feglm("Y ~ X1", pf.get_data(), family="gaussian")
    fit.working_state.mu[:3]
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd),
    [model storage](/reference-guide/model-storage.qmd).
    """

    working_response_within: NDArray[np.float64]
    design_within: NDArray[np.float64]
    working_weights: NDArray[np.float64]
    eta: NDArray[np.float64]
    mu: NDArray[np.float64]
    response_residuals: NDArray[np.float64]
    working_residuals: NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True)
class FittedValues:
    """In-sample fitted values on the link and response scales.

    Access as ``fit.fitted_values``. Removed by ``lean=True``; arrays follow retained estimation-row order.

    Parameters
    ----------
    link : NDArray[np.float64]
        Prediction on the scale of the linear predictor, including the
        fixed-effect contribution and any offset, shape `(n_rows,)`.
    response : NDArray[np.float64]
        Prediction on the dependent-variable scale, shape `(n_rows,)`.
        Represents a fitted conditional mean for linear/GLM estimators
        and a conditional quantile for quantile regression.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 | f1", pf.get_data())
    fit.fitted_values.response[:3]
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd),
    [model storage](/reference-guide/model-storage.qmd).
    """

    link: NDArray[np.float64]
    response: NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True)
class SandwichComponents:
    """Components used to compute a sandwich variance-covariance matrix.

    Access as ``fit.sandwich``. Removed by ``lean=True``; absent on quantile and fixed-effects-only OLS fits.


    Parameters
    ----------
    scores : NDArray[np.float64]
        Weighted scores ``W X * u``, shape `(n_rows, n_coefficients)`.
    hessian : NDArray[np.float64]
        Weighted cross-product ``X' W X``, shape `(n_coefficients,
        n_coefficients)`.
    bread : NDArray[np.float64]
        Inverse of ``hessian``, shape `(n_coefficients, n_coefficients)`.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 | f1", pf.get_data())
    fit.sandwich.bread
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd),
    [model storage](/reference-guide/model-storage.qmd).
    """

    scores: NDArray[np.float64]
    hessian: NDArray[np.float64]
    bread: NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True)
class VcovSpec:
    """The requested variance estimator, parsed from the ``vcov`` argument.

    Access as ``fit.variance_covariance.spec``. Retained with both storage options.

    Parameters
    ----------
    vcov_type : str
        Estimator family: ``"iid"``, ``"hetero"``, ``"HAC"``, ``"CRV"``, or
        ``"nid"``.
    vcov_type_detail : str
        Requested estimator, for example ``"HC1"``, ``"NW"``, or ``"CRV1"``.
    clustervar : tuple[str, ...]
        Cluster variables; empty unless clustered.
    lag : int or None
        Newey-West or Driscoll-Kraay lag; ``None`` unless HAC.
    time_id : str or None
        Time variable of HAC inference; ``None`` unless HAC.
    panel_id : str or None
        Panel variable of HAC inference; ``None`` unless HAC.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 | f1", pf.get_data(), vcov={"CRV1": "f1+f2"})
    fit.variance_covariance.spec
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    vcov_type: VcovFamilyOptions
    vcov_type_detail: str
    clustervar: tuple[str, ...] = ()
    lag: int | None = None
    time_id: str | None = None
    panel_id: str | None = None

    @property
    def is_clustered(self) -> bool:
        """Whether the estimator clusters on at least one variable."""
        return bool(self.clustervar)

    @classmethod
    def from_user_input(
        cls,
        vcov: str | dict[str, str],
        vcov_kwargs: Mapping[str, str | int] | None = None,
    ) -> VcovSpec:
        """Parse and validate the ``vcov`` and ``vcov_kwargs`` arguments.

        The check is syntactic, so the estimation functions run it before
        fitting and ``vcov()`` runs it on each call. Whether a fitted model
        supports the parsed estimator is checked by the model.

        Raises ``TypeError`` for input of the wrong type and ``ValueError`` for
        unknown or incomplete values. ``vcov_kwargs`` is only accepted with
        ``vcov="NW"`` or ``vcov="DK"``; other estimators reject it.
        """
        lag, time_id, panel_id = _parse_vcov_kwargs(vcov_kwargs)

        is_hac = isinstance(vcov, str) and vcov in ("NW", "DK")
        if vcov_kwargs is not None and not is_hac:
            raise ValueError(
                "vcov_kwargs is only supported with vcov='NW' or vcov='DK'; "
                f"got vcov={vcov!r}."
            )

        if isinstance(vcov, dict):
            if len(vcov) != 1 or next(iter(vcov)) not in _VCOV_CLUSTER_KEYS:
                raise ValueError(
                    f"A vcov dict must have exactly one key, one of {_VCOV_CLUSTER_KEYS}; got {vcov!r}."
                )
            detail, cluster_input = next(iter(vcov.items()))
            if not isinstance(cluster_input, str):
                raise TypeError(
                    f"The cluster variable in a vcov dict must be a string such as 'f1' or 'f1+f2'; got {cluster_input!r}."
                )
            clustervar = tuple(x.replace(" ", "") for x in cluster_input.split("+"))
            if "" in clustervar:
                raise ValueError(
                    f"vcov={vcov!r} contains an empty clustering term. "
                    "Pass a column name, such as vcov={'CRV1': 'cluster'}, "
                    "or join column names with '+'."
                )
            repeated = sorted({x for x in clustervar if clustervar.count(x) > 1})
            if repeated:
                raise ValueError(
                    f"vcov={vcov!r} repeats the cluster variables {repeated!r}. "
                    "Name each cluster variable once, as in vcov={'CRV1': 'f1+f2'}."
                )
            if any("^" in x for x in clustervar):
                raise ValueError(
                    f"Clustering on an interaction such as {cluster_input!r} is not supported. "
                    "Add the interacted variable as a column of the data and cluster on that column."
                )
            return cls(vcov_type="CRV", vcov_type_detail=detail, clustervar=clustervar)

        if not isinstance(vcov, str):
            raise TypeError(
                f"vcov must be a string or a dict such as {{'CRV1': 'f1'}}; got {type(vcov).__name__}."
            )
        if vcov not in _VCOV_STRINGS:
            robust_hint = (
                " Heteroskedasticity-robust inference is vcov='hetero'."
                if vcov == "robust"
                else ""
            )
            raise ValueError(
                f"vcov must be one of {_VCOV_STRINGS}; got {vcov!r}. "
                "Cluster-robust inference is requested with a dict such as "
                "vcov={'CRV1': 'cluster_var'}, or {'CRV1': 'a + b'} for multiway clustering."
                + robust_hint
            )

        if vcov in ("NW", "DK"):
            if time_id is None:
                raise ValueError(
                    f"Missing required 'time_id' for vcov={vcov!r}. "
                    + _HAC_KWARGS_HINT[vcov]
                )
            if vcov == "DK" and panel_id is None:
                raise ValueError(
                    "Missing required 'panel_id' for vcov='DK'. "
                    + _HAC_KWARGS_HINT[vcov]
                )
            return cls(
                vcov_type="HAC",
                vcov_type_detail=vcov,
                lag=lag,
                time_id=time_id,
                panel_id=panel_id,
            )

        vcov_type: VcovFamilyOptions = (
            "iid" if vcov == "iid" else "nid" if vcov == "nid" else "hetero"
        )
        return cls(vcov_type=vcov_type, vcov_type_detail=vcov)


def _parse_vcov_kwargs(
    vcov_kwargs: Mapping[str, str | int] | None,
) -> tuple[int | None, str | None, str | None]:
    """Validate ``vcov_kwargs`` and return its ``(lag, time_id, panel_id)``."""
    if vcov_kwargs is None:
        return None, None, None
    if not isinstance(vcov_kwargs, Mapping):
        raise TypeError(
            f"vcov_kwargs must be a dict with keys {_VCOV_KWARGS_KEYS}; got {type(vcov_kwargs).__name__}."
        )
    unknown = set(vcov_kwargs) - set(_VCOV_KWARGS_KEYS)
    if unknown:
        raise ValueError(
            f"vcov_kwargs accepts the keys {_VCOV_KWARGS_KEYS}; got {sorted(unknown)}."
        )
    lag = vcov_kwargs.get("lag")
    if "lag" in vcov_kwargs and (
        not isinstance(lag, int) or isinstance(lag, bool) or lag < 0
    ):
        raise ValueError(f"'lag' must be a non-negative integer; got {lag!r}.")
    time_id = vcov_kwargs.get("time_id")
    if "time_id" in vcov_kwargs and not isinstance(time_id, str):
        raise ValueError(f"'time_id' must be a column name; got {time_id!r}.")
    panel_id = vcov_kwargs.get("panel_id")
    if "panel_id" in vcov_kwargs and not isinstance(panel_id, str):
        raise ValueError(f"'panel_id' must be a column name; got {panel_id!r}.")
    return (
        lag if isinstance(lag, int) else None,
        time_id if isinstance(time_id, str) else None,
        panel_id if isinstance(panel_id, str) else None,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class VarianceCovariance:
    """Variance-covariance estimate of the coefficients and its building blocks.

    Access as ``fit.variance_covariance``. Published by estimation and ``vcov()``; retained with both storage options.

    Parameters
    ----------
    vcov : NDArray[np.float64]
        Small-sample-adjusted variance-covariance matrix, shape `(n_coefficients,
        n_coefficients)`.
    meat : NDArray[np.float64] or None
        Adjusted meat of the sandwich, shape `(n_coefficients,
        n_coefficients)`, so that ``vcov == bread @ meat @ bread`` with the
        bread of ``fit.sandwich``. For multiway clustering the per-dimension
        meats enter with their signs and adjustment factors. ``None`` where
        no sandwich exists: ``"iid"``, ``"CRV3"``, and quantile regression.
    ssc : NDArray[np.float64]
        Adjustment factors. Length one, or one entry per cluster
        combination for CRV inference: ``2**n_clusters - 1`` entries.
    df_k : int
        Number of parameters counted by the ``k_adj`` adjustment.
    df_t : int or float
        Degrees of freedom of the t reference distribution.
    spec : VcovSpec
        The requested estimator: family, detail, cluster variables, and HAC
        arguments.
    G : tuple[int, ...]
        Cluster counts per dimension after the ``G_df`` rule; empty unless
        clustered.

    Examples
    --------
    ```{python}
    import numpy as np
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 | f1", pf.get_data(), vcov={"CRV1": "f1"})
    cov = fit.variance_covariance
    cov.spec.vcov_type_detail, cov.G, cov.df_t, cov.ssc
    ```

    ```{python}
    bread = fit.sandwich.bread
    np.allclose(cov.vcov, bread @ cov.meat @ bread)
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    vcov: NDArray[np.float64]
    meat: NDArray[np.float64] | None
    ssc: NDArray[np.float64]
    df_k: int
    df_t: int | float
    spec: VcovSpec
    G: tuple[int, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class FirstStageDiagnostics:
    """Instrument-strength diagnostics of a 2SLS first stage.

    Access as ``fit.first_stage.diagnostics``. Available on IV results; effective F is computed on request.

    Parameters
    ----------
    f_stat : float
        Wald F statistic of the joint null that every instrument has
        a zero first-stage coefficient. It inherits the first stage's
        variance estimator, so it is heteroskedasticity- or cluster-robust
        whenever the second stage is.
    p_value : float
        P-value of `f_stat`.
    eff_f : float or None
        Effective F statistic of
        [Olea and Pflueger (2013)](https://doi.org/10.1080/00401706.2013.806694),
        computed with heteroskedasticity-robust covariance for an iid fit
        and with the current first-stage covariance otherwise. ``None``
        until `IV_Diag()` or `eff_F()` computes it.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X2 + [X1 ~ Z1] | f1", pf.get_data())
    fit.first_stage.diagnostics
    ```

    See Also
    --------
    [IV_Diag()](/reference/estimation.models.feiv_.Feiv.IV_Diag.qmd),
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    f_stat: float
    p_value: float
    eff_f: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class FirstStage:
    """First-stage regression retained by a fitted 2SLS model.

    Access as ``fit.first_stage``. Available on IV results. The nested model follows the fit's storage policy.

    The first stage regresses the endogenous regressor on the exogenous
    regressors and the instruments, on the second stage's retained
    rows and with its fixed effects, weights, variance estimator, and
    small-sample correction.

    Parameters
    ----------
    coefficients : NDArray[np.float64]
        First-stage coefficients `pi_hat`, one per first-stage regressor.
    fitted_values : NDArray[np.float64]
        Within-scale fitted values ``design @ coefficients``, shape `(n_rows,)`.
    residuals : NDArray[np.float64]
        First-stage residuals `v_hat`, shape `(n_rows,)`.
    model : Feols
        The fitted first-stage model. It follows the second stage's
        `store_data` and `lean` policy, so it drops the same state.
    instruments : tuple[str, ...]
        Names of the instruments, in first-stage design order.
    diagnostics : FirstStageDiagnostics
        Instrument-strength statistics of that first stage.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X2 + [X1 ~ Z1] | f1", pf.get_data())
    fit.first_stage.instruments
    ```

    ```{python}
    fit.first_stage.model.tidy()
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    coefficients: NDArray[np.float64]
    fitted_values: NDArray[np.float64]
    residuals: NDArray[np.float64]
    model: Feols
    instruments: tuple[str, ...]
    diagnostics: FirstStageDiagnostics


@dataclass(frozen=True, slots=True, kw_only=True)
class WaldTest:
    """Wald test of a linear hypothesis `R @ beta = q`.

    Access as ``fit.wald``. Created by ``wald_test()``; automatic only for non-IV OLS fits with coefficients.

    Mirrors the return value of R `fixest`'s `wald()`: `stat` is the statistic
    of the reference distribution actually used, `df1` and `df2` are its
    degrees of freedom, and `vcov_type` names the variance estimator the
    quadratic form was built with.

    Parameters
    ----------
    stat : float
        Test statistic under `distribution`: the F-scaled `f_statistic` for
        ``"F"``, the unscaled `wald_statistic` for ``"chi2"``.
    pvalue : float
        P-value of `stat` under `distribution`.
    df1 : int
        Numerator degrees of freedom, the number of restrictions in R.
    df2 : int or float
        Denominator degrees of freedom: the number of clusters minus one
        under clustered inference, otherwise the number of observations minus
        the number of estimated coefficients and fixed effects.
    distribution : str
        Reference distribution: ``"F"`` or ``"chi2"``. ``"F"`` is only used for the joint null that
        every coefficient is zero; any other restriction falls back to
        ``"chi2"``.
    vcov_type : str
        Variance estimator the test was computed with, as
        `VarianceCovariance.spec.vcov_type_detail`.
    wald_statistic : float
        Wald quadratic form `W = (R @ beta - q)' (R V R')^-1 (R @ beta - q)`.
    f_statistic : float
        F-scaled statistic W / `df1`, available under either distribution.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 + X2 | f1", pf.get_data(), vcov={"CRV1": "f1"})
    fit.wald
    ```

    Non-IV `feols()` fits with coefficients run the joint test automatically;
    IV fits and other estimators publish `fit.wald` after `wald_test()`.

    ```{python}
    import numpy as np

    fit.wald_test(R=np.array([[1.0, -1.0]]), q=np.array([0.0]), distribution="chi2")
    ```

    See Also
    --------
    [wald_test()](/reference/estimation.models.feols_.Feols.wald_test.qmd),
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    stat: float
    pvalue: float
    df1: int
    df2: int | float
    distribution: WaldDistributionOptions
    vcov_type: str
    wald_statistic: float
    f_statistic: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Capabilities:
    """Inference and post-estimation features a fitted model supports.

    Access as ``fit.capabilities``. Describes estimator support, separately from retained-state availability.

    Each model class declares one value, so a method can reject an
    unsupported estimator before it reads any estimation state rather than
    reinterpreting another estimator's arrays.

    Parameters
    ----------
    covariance_update : bool
        Whether post-estimation ``vcov()`` updates are available. ``did2s()``
        fits require refitting with the desired cluster variable instead.
    crv3_inference : bool
        Whether ``vcov()`` accepts ``"CRV3"``. The jackknife refits the model
        on leave-one-cluster-out samples, so it is restricted to estimators
        whose refit replays the original estimation contract.
    hac_inference : bool
        Whether ``vcov()`` accepts the Newey-West and Driscoll-Kraay
        estimators.
    multiway_clustering : bool
        Whether ``vcov()`` accepts more than one cluster variable.
    wildboottest : bool
        Whether ``wildboottest()`` can resample the fit. Unweighted OLS only.
    cluster_causal_variance : bool
        Whether ``ccv()``, the causal cluster variance estimator, is available.
    decomposition : bool
        Whether ``decompose()``, the Gelbach decomposition, is available.
    prediction : bool
        Whether ``predict()`` is available. IV and ``did2s()`` fits do not
        support it.
    prediction_inference : bool
        Whether ``predict(se_fit=True)`` and ``predict(interval="prediction")``
        are available. Only OLS fits support them, additionally requiring no
        weights or fixed effects.
    fixed_effect_recovery : bool
        Whether the model class can recover fixed-effect estimates through
        ``fixef()``. IV, ``quantreg()``, and ``did2s()`` fits do not support
        it. ``fixef()`` additionally requires the fit to have fixed effects.
    randomization_inference : bool
        Whether ``ritest()``, randomization inference, is available. Only
        ``feols()`` fits without instruments and ``fepois()`` fits support
        it; ``did2s()`` and ``event_study()`` fits do not.
    sherman_morrison_update : bool
        Whether ``update()`` can append observations to the fit through a
        Sherman-Morrison update of the OLS coefficients. Only ``feols()``
        fits without instruments support it; ``did2s()`` and
        ``event_study()`` fits do not.
    anytime_valid_inference : bool
        Whether ``evalue()``, ``pvalue_savi()``, and
        ``confint(inference_type="savi")``, safe anytime-valid inference, are
        available. Only ``feols()`` fits without instruments support it;
        ``did2s()`` and ``event_study()`` fits do not. SAVI additionally
        requires unweighted estimation, a model without fixed effects, and an
        iid or heteroskedasticity-robust variance estimator.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    pf.feols("Y ~ X1 | f1", pf.get_data()).capabilities
    ```

    ```{python}
    pf.fepois("Y ~ X1 | f1", pf.get_data(model="Fepois")).capabilities
    ```

    See Also
    --------
    [model support](/reference-guide/model-support.qmd),
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    covariance_update: bool
    crv3_inference: bool
    hac_inference: bool
    multiway_clustering: bool
    wildboottest: bool
    cluster_causal_variance: bool
    decomposition: bool
    prediction: bool
    prediction_inference: bool
    fixed_effect_recovery: bool
    randomization_inference: bool
    sherman_morrison_update: bool
    anytime_valid_inference: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class RitestStatistics:
    """Randomization-inference draws, the sample statistic, and the p-value.

    Access as ``fit.ritest_statistics``. Created by ``ritest(store_ritest_statistics=True)`` for later plotting.

    ``ritest(store_ritest_statistics=True)`` publishes one value as
    ``fit.ritest_statistics``.

    Parameters
    ----------
    statistics : NDArray[np.float64]
        Resampled test statistics, shape `(reps + 1,)`. The first entry is the
        observed statistic under the original assignment; the remaining
        ``reps`` entries are the randomization draws.
    sample_stat : float
        The observed statistic, centered at the null hypothesis value.
    pvalue : float
        Randomization-inference p-value of the test.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 + X2", pf.get_data())
    fit.ritest("X1", reps=100, store_ritest_statistics=True)
    fit.ritest_statistics.pvalue
    ```

    See Also
    --------
    [ritest()](/reference/estimation.models.feols_.Feols.ritest.qmd),
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    statistics: NDArray[np.float64]
    sample_stat: float
    pvalue: float


@dataclass(frozen=True, slots=True, kw_only=True)
class CoefficientTable:
    """Coefficient estimates with their standard errors, statistics, and bounds.

    Access as ``fit.coeftable``. Refreshed during estimation, by ``vcov()``, and by ``tidy()``.

    Fitting, ``vcov()`` and ``tidy()`` refresh ``fit.coeftable`` from the
    current ``fit.variance_covariance``; it is the table that fixest's
    ``coeftable()`` prints, plus the confidence bounds of ``confint()``.

    Parameters
    ----------
    estimate : NDArray[np.float64]
        Coefficient estimates, shape `(n_coefficients,)`.
    se : NDArray[np.float64]
        Square roots of the diagonal entries in the variance-covariance matrix.
    tstat : NDArray[np.float64]
        ``estimate / se``.
    pvalue : NDArray[np.float64]
        Two-sided p-values from the model's reference distribution with
        ``variance_covariance.df_t`` degrees of freedom.
    conf_int : NDArray[np.float64]
        Lower and upper confidence bounds, shape `(2, n_coefficients)`, at
        level ``1 - alpha``.
    alpha : float
        Significance level of the bounds.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.feols("Y ~ X1 | f1", pf.get_data(), vcov="HC1")
    table = fit.coeftable
    table.estimate, table.se, table.conf_int
    ```

    See Also
    --------
    [fitted-result overview](/reference-guide/fitted-results.qmd).
    """

    estimate: NDArray[np.float64]
    se: NDArray[np.float64]
    tstat: NDArray[np.float64]
    pvalue: NDArray[np.float64]
    conf_int: NDArray[np.float64]
    alpha: float
