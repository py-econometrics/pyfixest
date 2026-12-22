from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import norm

from pyfixest.estimation.estimators.quantile import (
    quantile_solvers,
    warn_experimental,
)
from pyfixest.estimation.formula.parse import Formula as FixestFormula
from pyfixest.estimation.internals.demean_ import DemeanCache
from pyfixest.estimation.internals.literals import QuantregMultiOptions
from pyfixest.estimation.internals.model_state import (
    FittedValues,
    QuantregEstimationOptions,
    SampleSplit,
    VcovSpec,
)
from pyfixest.estimation.internals.vcov_quantile_ import get_hall_sheather_bandwidth
from pyfixest.estimation.quantreg.quantreg_ import Quantreg


def _quantreg_in_steps(
    FixestFormula: FixestFormula,
    data: pd.DataFrame,
    *,
    options: QuantregEstimationOptions,
    demean_cache: DemeanCache,
    sample_split: SampleSplit | None,
) -> Quantreg:
    """Start the fit of one quantile, which `QuantregMulti` completes step by step."""
    quantreg = Quantreg.__new__(Quantreg)
    quantreg._init_in_steps(
        FixestFormula=FixestFormula,
        data=data,
        options=options,
        demean_cache=demean_cache,
        sample_split=sample_split,
    )
    warn_experimental()
    quantreg._method_map = quantile_solvers(options)
    quantreg._fit = quantreg._method_map[options.method]
    return quantreg


class QuantregMulti:
    "Run the quantile regression process efficiently. Wrapper around Quantreg calls."

    def __init__(
        self,
        FixestFormula: FixestFormula,
        data: pd.DataFrame,
        *,
        options: QuantregEstimationOptions,
        quantile: list[float],
        multi_method: QuantregMultiOptions,
        demean_cache: DemeanCache,
        sample_split: SampleSplit | None = None,
    ):
        # `options.quantile` is the first requested quantile; each child fit
        # carries its own quantile and shares every other option.
        self.options = options
        self.quantiles = quantile
        self.all_quantregs = {
            q: _quantreg_in_steps(
                FixestFormula=FixestFormula,
                data=data,
                options=replace(options, quantile=q),
                demean_cache=demean_cache,
                sample_split=sample_split,
            )
            for q in self.quantiles
        }
        self.multi_method = multi_method
        self._X_is_empty = False

    def get_fit(self) -> dict[float, Quantreg]:
        "Fit multiple quantile regressions via either algo 2 or 3 of CFM."
        for quantreg in self.all_quantregs.values():
            quantreg.to_array()
            quantreg.drop_multicol_vars()

        q = np.sort(self.quantiles)
        n_quantiles = len(q)

        if n_quantiles % 2 == 1:
            q_median_idx = n_quantiles // 2
        else:
            q_median_idx = (n_quantiles // 2) - 1

        q_median = q[q_median_idx]

        X = self.all_quantregs[q[q_median_idx]].within_data.design
        Y = self.all_quantregs[q[q_median_idx]].within_data.response
        N = self.all_quantregs[q[q_median_idx]].sample_info.n_obs
        rng = np.random.default_rng(self.all_quantregs[q[q_median_idx]].options.seed)

        fit_kwargs = {
            "X": X,
            "Y": Y,
            "q": q_median,
        }

        if self.options.method == "pfn":
            fit_kwargs["rng"] = rng
        median_quantreg = self.all_quantregs[q[q_median_idx]]
        median_quantreg.solution = median_quantreg._fit(**fit_kwargs)
        beta_hat = median_quantreg.solution.beta

        median_quantreg._beta_hat = beta_hat
        median_quantreg._u_hat = Y.flatten() - (X @ beta_hat).flatten()

        def _direction_helper(i, direction):
            if direction == "left":
                i_prev = i + 1
            elif direction == "right":
                i_prev = i - 1
            else:
                raise ValueError(
                    f"Direction must be 'left' or 'right' but is {direction}."
                )

            return i_prev

        if self.multi_method == "cfm1":

            def _cfm1_fun(i, direction):
                i_prev = _direction_helper(i, direction)

                beta_hat_prev = self.all_quantregs[q[i_prev]]._beta_hat
                quantreg = self.all_quantregs[q[i]]
                quantreg.solution = quantreg.fit_qreg_pfn(
                    X=X, Y=Y, q=q[i], beta_init=beta_hat_prev, eta=0.5
                )
                beta_hat = quantreg.solution.beta
                quantreg._beta_hat = beta_hat
                quantreg._u_hat = Y.flatten() - (X @ beta_hat).flatten()

            for i in range(q_median_idx - 1, -1, -1):
                _cfm1_fun(i, "left")

            for i in range(q_median_idx + 1, n_quantiles, 1):
                _cfm1_fun(i, "right")

        elif self.multi_method == "cfm2":

            def _cfm2_fun(i, direction):
                i_prev = _direction_helper(i, direction)

                beta_hat_prev = self.all_quantregs[q[i_prev]]._beta_hat
                u_hat_prev = self.all_quantregs[q[i_prev]]._u_hat

                kappa = np.median(np.abs(u_hat_prev - np.median(u_hat_prev)))
                h_G = get_hall_sheather_bandwidth(q=q[i_prev], N=N)
                delta = kappa * (norm.ppf(q[i_prev] + h_G) - norm.ppf(q[i_prev] - h_G))
                near_zero = np.abs(u_hat_prev) < delta
                X_near_zero = X[near_zero]
                J = (X_near_zero.T @ X_near_zero) / (2 * N * delta)

                M = X.T @ (q[i] - (u_hat_prev <= 0))[:, None] / N
                beta_new = beta_hat_prev + np.linalg.solve(J, M).flatten()

                self.all_quantregs[q[i]]._beta_hat = beta_new
                self.all_quantregs[q[i]]._u_hat = (
                    self.all_quantregs[q[i]].within_data.response.flatten()
                    - self.all_quantregs[q[i]].within_data.design @ beta_new
                )

            for i in range(q_median_idx - 1, -1, -1):
                _cfm2_fun(i, "left")

            for i in range(q_median_idx + 1, n_quantiles, 1):
                _cfm2_fun(i, "right")

        else:
            raise ValueError(
                f"multi_method must be 'cfm1' or 'cfm2'; got {self.multi_method!r}."
            )

        for quantreg in self.all_quantregs.values():
            # The response minus the residual carries the fixed-effect
            # contribution, which `design @ beta_hat` alone would omit.
            fitted = (
                quantreg.model_matrix.dependent.to_numpy().flatten() - quantreg.resid()
            )
            quantreg.fitted_values = FittedValues(link=fitted, response=fitted)

        self.all_quantregs = dict(
            sorted(self.all_quantregs.items(), key=lambda item: item[0])
        )
        return self.all_quantregs

    def _publish_fit_statistics(self) -> None:
        "Publish the goodness-of-fit measures of every quantile."
        for quantreg in self.all_quantregs.values():
            quantreg._publish_fit_statistics()

    def _check_vcov_support(self, spec: VcovSpec) -> None:
        "Reject a variance estimator the quantile regressions cannot compute."
        for quantreg in self.all_quantregs.values():
            quantreg._check_vcov_support(spec)

    def _vcov_from_spec(self, spec: VcovSpec) -> dict[float, Quantreg]:
        "Compute and publish the inference for `spec` at every quantile."
        for quantreg in self.all_quantregs.values():
            quantreg._vcov_from_spec(spec)

        return self.all_quantregs

    def _validate_response(self) -> None:
        """Quantile regression has no additional response constraint."""

    def _finalize_fit(self) -> None:
        """Quantile models require no additional post-fit orchestration."""

    def _iter_models(self) -> tuple[Quantreg, ...]:
        """Yield the model of each quantile."""
        return tuple(self.all_quantregs.values())
