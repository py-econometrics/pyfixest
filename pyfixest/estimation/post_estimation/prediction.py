import numpy as np
import pandas as pd
from scipy.stats import t


def _get_prediction_se(model, X: np.ndarray) -> np.ndarray:
    """
    Compute the standard error of the fitted mean for each row in X.

    Parameters
    ----------
    model : Feols
        The fitted Feols model.
    X : np.ndarray
        The design matrix for newdata.

    Returns
    -------
    se : np.ndarray
        Standard error of the fitted mean for each row.
    """
    return np.sqrt(np.einsum("ij,jk,ik->i", X, model.variance_covariance.vcov, X))


def _compute_prediction_error(
    model, nobs: int, yhat: np.ndarray, X: np.ndarray, alpha: float
) -> pd.DataFrame:
    """
    Fill a DataFrame with predictions, fitted-mean standard errors, and prediction intervals.

    X must have shape (nobs, k). Rows containing NaN in X produce NaN se_fit and
    prediction intervals via natural NaN propagation in the einsum.

    Parameters
    ----------
    model : Feols
        The fitted Feols model.
    nobs : int
        The number of rows in the prediction DataFrame.
    yhat : np.ndarray
        The predicted values.
    X : np.ndarray
        The design matrix, shape (nobs, k).
    alpha : float
        Significance level for the prediction intervals.

    Returns
    -------
    prediction_df : pd.DataFrame
        The DataFrame with predictions, fitted-mean standard errors, and prediction intervals.
    """
    columns = ["fit", "se_fit", "ci_low", "ci_high"]

    prediction_df = pd.DataFrame(np.nan, index=range(nobs), columns=columns)

    df_resid = model.sample_info.n_obs - model._k
    z_crit = t.ppf(1 - alpha / 2, df_resid)
    sigma2 = np.sum(model.resid() ** 2) / df_resid

    prediction_df["fit"] = yhat
    prediction_df["se_fit"] = _get_prediction_se(model=model, X=X)
    prediction_df["ci_low"] = prediction_df["fit"] - z_crit * np.sqrt(
        prediction_df["se_fit"] ** 2 + sigma2
    )
    prediction_df["ci_high"] = prediction_df["fit"] + z_crit * np.sqrt(
        prediction_df["se_fit"] ** 2 + sigma2
    )

    return prediction_df
