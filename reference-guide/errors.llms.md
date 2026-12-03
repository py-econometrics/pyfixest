# Errors and remedies

Diagnose common formula, inference, convergence, and retention errors.

Invalid options raise `ValueError`; formula and estimation failures raise custom exceptions importable from `pyfixest.errors`. Most messages name the invalid value, unsupported combination, or missing state and point toward a fix.

| Error | What to check | Next step |
|----|----|----|
| `FormulaSyntaxError` | Formula parts, stepwise operators, fixed-effect syntax, and instrument-block placement | [Formula syntax](../tutorials/formula-syntax.llms.md) |
| `UnderDeterminedIVError`, `IVIdentificationError` | Endogenous regressors, instruments, and identification | [Instrumental variables](../tutorials/instrumental-variables.llms.md) |
| `FixedEffectEvaluationError` | Fixed-effect column names, dtypes (avoid `object`), and dtype consistency in `predict()` | [Formula syntax](../tutorials/formula-syntax.llms.md) |
| `EmptyEstimationSampleError` | Missing values, zero weights, singletons, separation, or sample filters leaving zero rows | Inspect input columns and filter conditions |
| `VcovTypeNotSupportedError`, `EmptyVcovError` | Variance estimator support for this model, or all regressors absorbed/collinear | [Model support](../reference-guide/model-support.llms.md); [`fit.vcov()`](../reference/estimation.models.feols_.Feols.vcov.llms.md) |
| `NanInClusterVarError` | Missing values in a cluster variable inside the estimation sample | Drop or fill missing cluster values before fitting |
| `NonConvergenceError` | Separation, regressor scaling, or iteration/tolerance options (`iwls_maxiter`, `iwls_tol`, demeaner tolerances) | Estimator options and [demeaner backends](../how-to/demeaner-backends.llms.md) |
| `MissingModelDataError` | State dropped by `store_data=False` or `lean=True` | Refit with the retention options named in the error; see [data retention](../reference-guide/model-retention.llms.md) |
| `NotImplementedError` | Estimator, weight, fixed-effect, or varying-slope combination not supported by the method | [Model support](../reference-guide/model-support.llms.md) |
| `ValueError` | Allowed option values, spelling, type, and companion arguments | The function’s Parameters section |

Catch exceptions from `pyfixest.errors` when your code can act on them—for example, catching `MissingModelDataError` when an operation needs state that `lean=True` dropped:

``` python
import pyfixest as pf
from pyfixest.errors import MissingModelDataError

fit = pf.feols("Y ~ X1", pf.get_data(N=100, seed=1234), lean=True)
try:
    fit.resid()
except MissingModelDataError as error:
    print(error)
```

    `resid` needs the residuals, which this fitted model did not retain. Refit with lean=False.

## Legacy exception classes

PyFixest no longer raises the following exception classes, which remain importable from `pyfixest.errors` for backwards compatibility: `UnsupportedMultipleEstimationSyntax`, `EndogVarsAsCovarsError`, `InstrumentsAsCovarsError`, `FixedEffectInteractionError`, `CovariateInteractionError`, `DepvarIsNotNumericError`, `MatrixNotFullRankError`, `EmptyDesignMatrixError`, `FeatureDeprecationError`, and `DuplicateKeyError`.

See also [working with fitted models](../reference-guide/fitted-models.llms.md).
