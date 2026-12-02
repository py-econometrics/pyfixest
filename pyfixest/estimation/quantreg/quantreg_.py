import warnings
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import Any, ClassVar, cast

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, solve_triangular

from pyfixest.estimation.formula.parse import Formula as FixestFormula
from pyfixest.estimation.internals.demean_ import DemeanedData
from pyfixest.estimation.internals.fit_statistics import FitStatistics
from pyfixest.estimation.internals.inference import (
    small_sample_correction,
    vcov_columns,
)
from pyfixest.estimation.internals.literals import QuantregMethodOptions
from pyfixest.estimation.internals.model_state import (
    Capabilities,
    FittedValues,
    ModelDescription,
    QuantregEstimationOptions,
    SampleSplit,
    VarianceCovariance,
    VcovSpec,
    WithinLinearData,
)
from pyfixest.estimation.internals.retention import require_retained
from pyfixest.estimation.internals.vcov_utils import (
    VcovTerm,
    combine_terms,
    prepare_cluster_state,
)
from pyfixest.estimation.models.feols_ import Feols
from pyfixest.estimation.quantreg.frisch_newton_ip import (
    QuantregSolution,
    frisch_newton_solver,
)
from pyfixest.estimation.quantreg.vcov_ import (
    vcov_crv1_qreg,
    vcov_hetero_qreg,
    vcov_iid_qreg,
    vcov_nid_qreg,
)
from pyfixest.utils.dev_utils import _find_stack_level


class Quantreg(Feols):
    """Fitted quantile regression model returned by `pf.quantreg()`.

    Passing multiple quantiles returns a `FixestMulti` container instead.

    Attributes
    ----------
    options : QuantregEstimationOptions
        Fitted quantile, solver variant, tolerance, iteration limit, seed, and
        shared estimation options.
    solution : QuantregSolution
        Solver coefficients, convergence flag, iteration index, and primal/dual
        iterates. With `multi_method="cfm2"`, only the central quantile retains
        a solver solution. Removed by `lean=True`.
    fitted_values : FittedValues
        Fitted conditional quantiles in estimation-sample order (`link` and
        `response` are identical). Removed by `lean=True`.

    Examples
    --------
    ```{python}
    import pyfixest as pf

    fit = pf.quantreg("Y ~ X1 + X2", pf.get_data(), quantile=0.5)
    fit.tidy()
    ```

    ```{python}
    fits = pf.quantreg("Y ~ X1 + X2", pf.get_data(), quantile=[0.25, 0.5, 0.75])
    pf.etable(fits)
    ```

    Notes
    -----
    Fixed effects and observation weights are unsupported. Supported variance
    estimators are `"nid"`, `"iid"`, `"hetero"` (and its HC aliases), and
    one-way `"CRV1"`. See [model support](/reference-guide/model-support.qmd)
    for other operations.

    The interior-point solver follows Portnoy and Koenker (1997),
    [Statistical Science](https://doi.org/10.1214/ss/1030037960).

    See Also
    --------
    [pf.quantreg()](/reference/estimation.api.quantreg.quantreg.qmd),
    [pf.qplot()](/reference/report.qplot.qmd),
    [quantile regression tutorial](/tutorials/quantile-regression.qmd).
    """

    options: QuantregEstimationOptions
    # Quantile loss fit: no single least-squares solve to shortcut.
    _closed_form_ols = False

    _declared_capabilities: ClassVar[Capabilities] = Capabilities(
        covariance_update=True,
        crv3_inference=False,
        hac_inference=False,
        multiway_clustering=False,
        wildboottest=False,
        cluster_causal_variance=False,
        decomposition=False,
        prediction=True,
        prediction_inference=False,
        fixed_effect_recovery=False,
        randomization_inference=False,
        sherman_morrison_update=False,
        anytime_valid_inference=False,
    )

    solution: QuantregSolution

    def __init__(
        self,
        FixestFormula: FixestFormula,
        data: pd.DataFrame,
        *,
        options: QuantregEstimationOptions,
        lookup_demeaned_data: dict[frozenset[int], DemeanedData],
        sample_split: SampleSplit | None = None,
    ) -> None:
        super().__init__(
            FixestFormula=FixestFormula,
            data=data,
            options=options,
            lookup_demeaned_data=lookup_demeaned_data,
            sample_split=sample_split,
        )

        warnings.warn(
            """
           The Quantile Regression implementation is experimental and may change in future releases.
           But mostly, we expect the API to remain unchanged.
           """,
            FutureWarning,
            stacklevel=_find_stack_level(),
        )

        quantile = options.quantile
        method = options.method

        self._method_map: dict[str, Callable[..., QuantregSolution]] = {
            "fn": partial(
                self.fit_qreg_fn,
                q=quantile,
                tol=options.quantile_tol,
                maxiter=options.quantile_maxiter,
                beta_init=None,
            ),
            "pfn": partial(
                self.fit_qreg_pfn,
                q=quantile,
                rng=np.random.default_rng(options.seed),
                tol=options.quantile_tol,
                maxiter=options.quantile_maxiter,
                beta_init=None,
            ),
        }

        try:
            self._fit = self._method_map[method]
        except KeyError as exc:
            valid = ", ".join(self._method_map)
            raise ValueError(
                f"`method` must be one of {{{valid}}}; got {method!r}."
            ) from exc

    def _describe_model(self, **kwargs: Any) -> ModelDescription:
        """Name the quantile solver and append the quantile to the model name."""
        description = super()._describe_model(**kwargs)
        return replace(
            description,
            method=f"quantreg_{self.options.method}",
            model_name=f"{description.model_name} (q = {self.options.quantile})",
        )

    def to_array(self):
        "Publish quantile-regression arrays from the formula state."
        response = self.model_matrix.dependent.to_numpy(dtype=np.float64)
        design = self.model_matrix.independent.to_numpy(dtype=np.float64)
        self.within_data = WithinLinearData(response=response, design=design)

    def drop_multicol_vars(self):
        """Remove collinear regressors using the same rank check as OLS.

        Quantile models do not support fixed effects, so `within_data` holds
        the original response and regressor arrays without demeaning.
        """
        self._set_within_data(self._drop_multicollinear_within_data(self.within_data))

    def _check_varying_slopes_support(self) -> None:
        """Defer to the rejection of every fixed effect in `prepare_model_matrix`."""

    def prepare_model_matrix(self):
        "Prepare model inputs for estimation."
        super().prepare_model_matrix()

        if self.model_matrix.fixed_effects is not None:
            raise NotImplementedError(
                "Fixed effects are not yet supported for Quantile Regression. "
                "Remove the fixed-effects part after '|' from the quantreg() "
                "formula. See https://pyfixest.org/tutorials/quantile-regression.html"
            )

    def get_fit(self) -> None:
        """Fit a quantile regression model using the interior point method."""
        self.to_array()
        self.drop_multicol_vars()

        self.solution = self._fit(
            X=self.within_data.design, Y=self.within_data.response
        )
        self._beta_hat = self.solution.beta

        fitted = self.within_data.design @ self._beta_hat
        self.fitted_values = FittedValues(link=fitted, response=fitted)

        self._u_hat = (
            self.within_data.response.flatten()
            - self.within_data.design @ self._beta_hat
        )

    def _fit_statistics(self) -> FitStatistics:
        """Leave the goodness-of-fit measures of a quantile fit undefined."""
        return FitStatistics()

    def fit_qreg_fn(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        q: float,
        tol: float | None = None,
        maxiter: int | None = None,
        beta_init: np.ndarray | None = None,
    ) -> QuantregSolution:
        """Fit a quantile regression model using the Frisch-Newton Interior Point Solver."""
        N, _ = X.shape
        if tol is None:
            tol = 1e-06
        if maxiter is None:
            maxiter = N

        _chol, _ = cho_factor(X.T @ X, lower=True, check_finite=False)
        _chol = np.atleast_2d(_chol)
        _P = solve_triangular(_chol, X.T, lower=True, check_finite=False)

        solution = frisch_newton_solver(
            A=X.T,
            b=(1 - q) * X.T @ np.ones(N),
            c=-Y,
            u=np.ones(N),
            q=q,
            tol=tol,
            max_iter=maxiter,
            backoff=0.9995,
            beta_init=beta_init,
            chol=cast(np.ndarray, _chol),
            P=cast(np.ndarray, _P),
        )

        if not solution.has_converged:
            warnings.warn(
                f"The Frisch-Newton solver for quantile={self.options.quantile:g} "
                "has not converged "
                f"after {solution.iterations} iterations (tol={tol:g}, maxiter={maxiter}). "
                "Check regressor scales. With method='fn', increase maxiter if the "
                "solver needs more iterations. "
                "See https://pyfixest.org/tutorials/quantile-regression.html#solvers",
                RuntimeWarning,
                stacklevel=_find_stack_level(),
            )

        return solution

    def fit_qreg_pfn(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        q: float,
        m: float | None = None,
        tol: float | None = None,
        maxiter: int | None = None,
        beta_init: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        eta: float | None = None,
    ) -> QuantregSolution:
        """Fit a quantile regression model using the Frisch-Newton Interior Point Solver with pre-processing."""
        N, k = X.shape
        if tol is None:
            tol = 1e-06
        if maxiter is None:
            maxiter = N
        if rng is None:
            rng = np.random.default_rng()
        if beta_init is None:
            beta_init = np.zeros(k)
        if m is None:
            m = 0.8
        if eta is None:
            eta = 2 / 3

        max_bad_fixups = 3
        n_bad_fixups = 0

        has_converged = False
        compute_beta_init = beta_init is None

        m = 0.8
        n_init = int(np.ceil((k * N) ** (eta)))
        M = int(np.maximum(N, np.ceil(m * n_init)))

        while not has_converged:
            if compute_beta_init:
                idx_init = rng.choice(N, size=n_init, replace=False)
                beta_hat_init = self.fit_qreg_fn(
                    X[idx_init, :], Y[idx_init], q=q, tol=tol, maxiter=maxiter
                ).beta

            else:
                beta_hat_init = beta_init

            r_init = Y.flatten() - X @ beta_hat_init
            # conservative estimate of sigma^2
            z = np.sqrt(np.dot(r_init, r_init) / (N - k))
            rz = r_init / z

            ql = max(0, q - M / (2 * N))
            qu = min(1, q + M / (2 * N))

            JL = rz < np.quantile(rz, ql)
            JH = rz > np.quantile(rz, qu)

            while not has_converged and n_bad_fixups < max_bad_fixups:
                keep = ~(JL | JH)
                X_sub = X[keep, :]
                Y_sub = Y[keep, :]

                if np.any(JL):
                    X_neg = np.sum(X[JL, :], axis=0)
                    Y_neg = np.sum(Y[JL])
                    X_sub = np.concatenate([X_sub, X_neg.reshape((1, self._k))], axis=0)
                    Y_sub = np.concatenate([Y_sub, Y_neg.reshape((1, 1))], axis=0)
                if np.any(JH):
                    X_pos = np.sum(X[JH, :], axis=0)
                    Y_pos = np.sum(Y[JH])
                    X_sub = np.concatenate([X_sub, X_pos.reshape(1, self._k)], axis=0)
                    Y_sub = np.concatenate([Y_sub, Y_pos.reshape((1, 1))], axis=0)

                solution = self.fit_qreg_fn(X=X_sub, Y=Y_sub, q=q)
                beta_hat = solution.beta

                r = Y.flatten() - X @ beta_hat

                mis_L = JL & (r > 0)
                mis_H = JH & (r < 0)
                n_bad = np.sum(mis_L) + np.sum(mis_H)

                if n_bad == 0:
                    has_converged = True
                    break
                elif n_bad > 0.1 * M:
                    warnings.warn(
                        f"Quantile {self.options.quantile:g} preprocessing "
                        f"misclassified {n_bad} observations. "
                        "Retrying with a larger initialization sample.",
                        RuntimeWarning,
                        stacklevel=_find_stack_level(),
                    )
                    n_init = min(N, 2 * n_init)
                    M = int(np.ceil(m * n_init))
                    n_bad_fixups += 1
                    compute_beta_init = True
                    break

                else:
                    JL = JL & ~mis_L
                    JH = JH & ~mis_H

        if not has_converged:
            warnings.warn(
                f"Quantile {self.options.quantile:g} preprocessing failed after "
                f"{n_bad_fixups} retries. "
                "The returned coefficients did not pass the preprocessing checks. "
                "Check regressor scales or use method='fn' to fit without preprocessing. "
                "See https://pyfixest.org/tutorials/quantile-regression.html#solvers",
                RuntimeWarning,
                stacklevel=_find_stack_level(),
            )

        return solution

    def _vcov_from_spec(self, spec: VcovSpec) -> "Quantreg":
        "Compute and publish the variance-covariance matrix for `spec`."
        require_retained(self, "vcov", "_data")

        counts, ssc_options = self._dof_counts(), self.options.ssc
        if spec.vcov_type == "CRV":
            clusters = vcov_columns(spec=spec, data=self._data).clusters
            assert clusters is not None
            cluster = prepare_cluster_state(
                cluster_df=clusters,
                ssc=ssc_options,
                fixef=(),
                fe=None,
                n_levels_by_fe=(),
            )
            correction = small_sample_correction(
                spec=spec, counts=counts, ssc_options=ssc_options, cluster=cluster
            )
            terms = [
                self._vcov_crv1(clustid=clustid, cluster_col=cluster_col)
                for clustid, cluster_col in cluster.dimensions()
            ]
        else:
            if spec.vcov_type == "iid":
                term = self._vcov_iid()
            elif spec.vcov_type == "hetero":
                term = self._vcov_hetero(vcov_type_detail=spec.vcov_type_detail)
            elif spec.vcov_type == "nid":
                term = self._vcov_nid()
            else:
                raise ValueError(f"Unknown vcov type {spec.vcov_type!r}.")
            correction = small_sample_correction(
                spec=spec, counts=counts, ssc_options=ssc_options
            )
            terms = [term]
        term = combine_terms(terms, correction.adj)

        self.variance_covariance = VarianceCovariance(
            vcov=term.vcov,
            meat=term.meat,
            ssc=correction.adj,
            df_k=correction.df_k,
            df_t=correction.df_t,
            spec=spec,
            G=correction.G,
        )
        self.get_inference()

        return self

    def _vcov_iid(self) -> VcovTerm:
        vcov = vcov_iid_qreg(
            X=self.within_data.design,
            Y=self.within_data.response,
            u_hat=self._u_hat,
            q=self.options.quantile,
            N=self.sample_info.n_rows,
        )
        return VcovTerm(vcov=vcov, meat=None)

    def _vcov_hetero(self, *, vcov_type_detail: str) -> VcovTerm:
        vcov = vcov_hetero_qreg(
            X=self.within_data.design,
            Y=self.within_data.response,
            u_hat=self._u_hat,
            q=self.options.quantile,
            N=self.sample_info.n_rows,
        )
        return VcovTerm(vcov=vcov, meat=None)

    def _check_vcov_support(self, spec: VcovSpec) -> None:
        """Accept ``"nid"``, which only quantile regression supports."""
        if spec.vcov_type != "nid":
            super()._check_vcov_support(spec)

    def _vcov_nid(self) -> VcovTerm:
        """
        Compute nonparametric IID (NID) vcov matrix using the Hall-Sheather bandwidth
        as developed in Hendricks and Koenker (1991).
        Note: the estimator is actually heteroskedasticity robust, despite its name.
        'nid' stands for 'non-iid'.
        For details, see page 80 in Koenker's "Quantile Regression" (2005) book.
        """
        vcov = vcov_nid_qreg(
            X=self.within_data.design,
            Y=self.within_data.response,
            beta_hat=self._beta_hat,
            q=self.options.quantile,
            N=self.sample_info.n_rows,
            method=cast(QuantregMethodOptions, self.model.method),
            fit=self._fit,
        )
        return VcovTerm(vcov=vcov, meat=None)

    def _vcov_crv1(self, clustid: np.ndarray, cluster_col: np.ndarray) -> VcovTerm:
        """
        Implement cluster robust variance estimator for quantile regression following
        Parente and Santos Silva, 2016. Multiway clustering is rejected by
        ``vcov()`` through ``capabilities.multiway_clustering``.
        """
        vcov = vcov_crv1_qreg(
            X=self.within_data.design,
            u_hat=self._u_hat,
            q=self.options.quantile,
            clustid=clustid,
            cluster_col=cluster_col,
        )
        return VcovTerm(vcov=vcov, meat=None)

    def _finalize_fit(self) -> None:
        """Skip the OLS Wald test; quantile regression runs none at fit time."""

    @property
    def objective_value(self):
        """Return the current objective value of the quantile regression model.

        Currently evaluates `sum(|u| * (tau - I(u < 0)))` rather than the
        standard quantile check loss `sum(u * (tau - I(u < 0)))`, so negative
        residuals subtract from the total and the value can be negative.
        Unavailable after `lean=True`.
        """
        require_retained(self, "objective_value", "_u_hat")
        return np.sum(np.abs(self._u_hat) * (self.options.quantile - (self._u_hat < 0)))
