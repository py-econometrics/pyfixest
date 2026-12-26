"""Prove that a change moves no number.

Record what a base revision returns for a fixed set of estimation and
post-estimation calls, then compare the working tree against it bitwise:

    pixi run -e py312 proof-record origin/master
    pixi run -e py312 proof-compare

Both commands run this file's cases, so the two sides always describe the same
calls. The base revision's Python sources run against the working tree's
compiled extension, so the check covers Python changes only and refuses a
revision whose Rust sources differ. The reference is written to
`.proof/reference.pkl`, is valid only on the machine and environment that
recorded it, and is not committed. See `docs/developer/testing.md` for when to
run the check.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import math
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / ".proof" / "reference.pkl"
RUST_INPUTS = ("src", "Cargo.toml", "Cargo.lock")
MAX_LISTED = 50
# Threads reorder floating-point sums: the `did2s()` cases differ between a
# single-threaded and a multi-threaded run from the tenth digit on.
SINGLE_THREADED = dict.fromkeys(
    (
        "RAYON_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ),
    "1",
)

Record = dict[str, Any]

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def panel() -> pd.DataFrame:
    """Build a 40-unit, 10-period panel with every column the cases use."""
    rng = np.random.default_rng(8)
    unit = np.repeat(np.arange(40), 10)
    period = np.tile(np.arange(10), 40)
    group = unit // 4
    n = unit.size
    x1, x2, z, z2 = rng.normal(size=(4, n))
    group_effect = rng.normal(size=10)[group]
    endog = 0.8 * z + 0.4 * z2 + 0.3 * group_effect + rng.normal(size=n)
    y = 1 + x1 - 0.5 * x2 + 0.7 * endog + group_effect + rng.normal(size=n)
    latent = 0.5 * x1 - 0.3 * x2 + 0.5 * group_effect + rng.logistic(size=n)
    data = pd.DataFrame(
        {
            "unit": unit,
            "period": period,
            "group": group,
            "half": unit // 20,
            "x1": x1,
            "x2": x2,
            "z": z,
            "z2": z2,
            "endog": endog,
            "y": y,
            "y2": 0.5 * y + rng.normal(size=n),
            "count": rng.poisson(np.exp(0.2 + 0.3 * x1 + 0.2 * group_effect)),
            "binary": (latent > 0).astype(int),
            "w": rng.uniform(0.5, 2.0, size=n),
            "fw": rng.integers(1, 4, size=n),
            "exposure": rng.uniform(1.0, 3.0, size=n),
            "cat": np.array(["a", "b", "c"])[unit % 3],
            "assigned": rng.integers(0, 2, size=40)[unit],
        }
    )
    data["count_first_half"] = data["count"] * (data["half"] == 0)
    # missing values in one regressor give `csw(x1, x2_missing)` two samples
    data["x2_missing"] = data["x2"].where(rng.uniform(size=n) > 0.1)
    return data


def new_data(data: pd.DataFrame) -> pd.DataFrame:
    """Take a few rows and give them an unseen level and a missing value each."""
    new = data.iloc[::37].copy()
    rows = new.index
    new.loc[rows[0], "group"] = 99
    new.loc[rows[1], "cat"] = "unseen"
    new.loc[rows[2], "x1"] = np.nan
    return new


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def flatten(name: str, value: Any, out: Record) -> None:
    """Store `value` under `name` as arrays, scalars and strings only."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        out[name] = value
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            # a fitted model inside a result is recorded on its own
            if field.name != "model":
                flatten(f"{name}.{field.name}", getattr(value, field.name), out)
    elif isinstance(value, np.ndarray):
        # object arrays hold pointers, so their bytes are not comparable
        out[name] = repr(value.tolist()) if value.dtype == object else value.copy()
    elif isinstance(value, pd.Series):
        flatten(name, value.to_numpy(), out)
        out[f"{name}.index"] = repr(value.index.tolist())
    elif isinstance(value, pd.DataFrame):
        out[f"{name}.index"] = repr(value.index.tolist())
        for column in value.columns:
            flatten(f"{name}[{column!r}]", value[column].to_numpy(), out)
    elif isinstance(value, dict):
        out[f"{name}.keys"] = repr(list(value))
        for key, item in value.items():
            flatten(f"{name}[{key!r}]", item, out)
    elif isinstance(value, (list, tuple)) and not all(
        item is None or isinstance(item, (bool, int, float, str)) for item in value
    ):
        out[f"{name}.length"] = len(value)
        for position, item in enumerate(value):
            flatten(f"{name}[{position}]", item, out)
    else:
        out[name] = repr(value)


def record_fit(fit: Any, out: Record, prefix: str = "") -> None:
    """Record every inference value of one fitted model."""
    for name in ("variance_covariance", "coeftable", "wald"):
        flatten(prefix + name, getattr(fit, name, "<absent>"), out)
    flatten(prefix + "tidy", fit.tidy(), out)
    flatten(prefix + "confint(alpha=0.1)", fit.confint(alpha=0.1), out)
    out[prefix + "n_obs"] = fit.sample_info.n_obs
    first_stage = getattr(fit, "first_stage", None)
    if first_stage is not None:
        flatten(prefix + "first_stage", first_stage, out)
        record_fit(first_stage.model, out, prefix + "first_stage.model.")


def record_result(result: Any, out: Record) -> None:
    """Record a single fit, or every fit of a multiple estimation in order."""
    if hasattr(result, "all_fitted_models"):
        out["model names"] = repr(list(result.all_fitted_models))
        for position, fit in enumerate(result.to_list()):
            record_fit(fit, out, f"[{position}].")
    else:
        record_fit(result, out)


def run_case(cases: dict[str, Record], name: str, body: Callable[[Record], None]):
    """Run one case; a rejected call is recorded by exception class and message."""
    out: Record = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            body(out)
        except Exception as exc:
            out = {"error": f"{type(exc).__name__}: {exc}"}
    out["warnings"] = repr(
        sorted(
            {(warning.category.__name__, str(warning.message)) for warning in caught}
        )
    )
    if name in cases:
        raise RuntimeError(f"Two cases are named {name!r}.")
    cases[name] = out


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

HAC = {"time_id": "period", "panel_id": "unit", "lag": 2}
VCOVS: dict[str, tuple[Any, dict[str, Any] | None]] = {
    "iid": ("iid", None),
    "hetero": ("hetero", None),
    "HC1": ("HC1", None),
    "HC2": ("HC2", None),
    "HC3": ("HC3", None),
    "CRV1": ({"CRV1": "group"}, None),
    "CRV1 unit": ({"CRV1": "unit"}, None),
    "CRV1 two-way": ({"CRV1": "group + period"}, None),
    "CRV3": ({"CRV3": "group"}, None),
    "NW": ("NW", HAC),
    "NW time series": ("NW", {"time_id": "period", "lag": 2}),
    "DK": ("DK", HAC),
    "nid": ("nid", None),
}
# one unit of the panel is a single time series; only these models fit it
TIME_SERIES_MODELS = ("ols", "ols intercept only", "ols no intercept")


def models(pf: Any) -> dict[str, Callable[..., Any]]:
    """Return one estimation call per estimator and design the grid covers."""

    def feols(fml: str, **fixed: Any) -> Callable[..., Any]:
        return lambda data, **kwargs: pf.feols(fml, data, **fixed, **kwargs)

    def feglm(fml: str, family: str) -> Callable[..., Any]:
        return lambda data, **kwargs: pf.feglm(fml, data, family=family, **kwargs)

    def fepois(fml: str) -> Callable[..., Any]:
        return lambda data, **kwargs: pf.fepois(fml, data, **kwargs)

    def quantreg(quantile: float | list[float]) -> Callable[..., Any]:
        def fit(data: pd.DataFrame, **kwargs: Any) -> Any:
            # quantreg() has no vcov_kwargs argument
            kwargs.pop("vcov_kwargs", None)
            return pf.quantreg("y ~ x1 + x2", data, quantile=quantile, **kwargs)

        return fit

    return {
        "ols": feols("y ~ x1 + x2"),
        "ols intercept only": feols("y ~ 1"),
        "ols no intercept": feols("y ~ x1 + x2 - 1"),
        "ols fe": feols("y ~ x1 + x2 | group"),
        "ols two fe": feols("y ~ x1 + x2 | group + period"),
        "ols unit fe": feols("y ~ x1 + x2 | unit"),
        "ols slopes": feols("y ~ x1 | group[x2]"),
        "ols aweights": feols("y ~ x1 + x2 | group", weights="w"),
        "ols fweights": feols("y ~ x1 + x2", weights="fw", weights_type="fweights"),
        "iv": feols("y ~ x1 + [endog ~ z]"),
        "iv fe": feols("y ~ x1 + [endog ~ z] | group"),
        "iv overidentified": feols("y ~ x1 + [endog ~ z + z2] | group"),
        "iv weights": feols("y ~ x1 + [endog ~ z] | group", weights="w"),
        "poisson": fepois("count ~ x1 + x2"),
        "poisson fe": fepois("count ~ x1 + x2 | group"),
        "poisson separation": fepois("count_first_half ~ x1 + x2 | group + half"),
        "logit": feglm("binary ~ x1 + x2 | group", "logit"),
        "probit": feglm("binary ~ x1 + x2", "probit"),
        "gaussian glm": feglm("y ~ x1 + x2 | group", "gaussian"),
        "quantreg": quantreg(0.5),
        "quantile process": quantreg([0.25, 0.75]),
        "multi csw": feols("y ~ csw(x1, x2) | group"),
        "multi split": feols("y ~ x1 + x2", split="half"),
    }


def inference_cases(pf: Any, data: pd.DataFrame, cases: dict[str, Record]) -> None:
    """Every model under every variance estimator and small-sample correction."""
    sscs = {
        "default": pf.ssc(),
        "no k_adj": pf.ssc(k_adj=False),
        "k_fixef none": pf.ssc(k_fixef="none"),
        "k_fixef full": pf.ssc(k_fixef="full"),
        "no G_adj": pf.ssc(G_adj=False),
        "G_df min": pf.ssc(G_df="min"),
    }
    series = data.iloc[:10]
    for model, estimate in models(pf).items():
        for vcov_name, (vcov, vcov_kwargs) in VCOVS.items():
            if vcov_name == "NW time series" and model not in TIME_SERIES_MODELS:
                continue
            sample = series if vcov_name == "NW time series" else data
            for ssc_name, ssc in sscs.items():
                kwargs = {"vcov": vcov, "ssc": ssc, "vcov_kwargs": vcov_kwargs}
                run_case(
                    cases,
                    f"inference | {model} | {vcov_name} | {ssc_name}",
                    lambda out, estimate=estimate, sample=sample, kwargs=kwargs: (
                        record_result(estimate(sample, **kwargs), out)
                    ),
                )


def predict_cases(pf: Any, data: pd.DataFrame, cases: dict[str, Record]) -> None:
    """`predict()` in the sample and on new data with unseen levels."""
    new = new_data(data)
    fits: dict[str, tuple[Callable[[], Any], list[dict[str, Any]]]] = {
        "ols": (
            lambda: pf.feols("y ~ x1 + x2", data),
            [{}, {"interval": "prediction"}],
        ),
        "ols fe": (lambda: pf.feols("y ~ x1 + x2 | group + period", data), [{}]),
        "ols factor": (lambda: pf.feols("y ~ x1 + C(cat) | group", data), [{}]),
        "ols i()": (lambda: pf.feols("y ~ i(cat, x1) | group", data), [{}]),
        "ols slopes": (lambda: pf.feols("y ~ x1 | group[x2]", data), [{}]),
        "ols aweights": (
            lambda: pf.feols("y ~ x1 + x2 | group", data, weights="w"),
            [{}],
        ),
        "iv fe": (lambda: pf.feols("y ~ x1 + [endog ~ z] | group", data), [{}]),
        "poisson fe offset": (
            lambda: pf.fepois("count ~ x1 | group", data, offset="log(exposure)"),
            [{"type": "link"}, {"type": "response"}],
        ),
        "logit fe": (
            lambda: pf.feglm("binary ~ x1 + x2 | group", data, family="logit"),
            [{"type": "link"}, {"type": "response"}],
        ),
    }
    for model, (estimate, variants) in fits.items():
        for kwargs in variants:
            for where, newdata in (("sample", None), ("new data", new)):
                run_case(
                    cases,
                    f"predict | {model} | {kwargs} | {where}",
                    lambda out, estimate=estimate, kwargs=kwargs, newdata=newdata: (
                        flatten(
                            "predict",
                            estimate().predict(newdata=newdata, **kwargs),
                            out,
                        )
                    ),
                )


def fixef_cases(pf: Any, data: pd.DataFrame, cases: dict[str, Record]) -> None:
    """`fixef()` and the estimates it stores on the fit."""
    fits = {
        "ols fe": lambda: pf.feols("y ~ x1 + x2 | group", data),
        "ols two fe": lambda: pf.feols("y ~ x1 + x2 | group + period", data),
        "ols slopes": lambda: pf.feols("y ~ x1 | group[x2]", data),
        "ols aweights": lambda: pf.feols("y ~ x1 + x2 | group", data, weights="w"),
        "iv fe": lambda: pf.feols("y ~ x1 + [endog ~ z] | group", data),
        "poisson fe": lambda: pf.fepois("count ~ x1 + x2 | group + period", data),
        "logit fe": lambda: pf.feglm("binary ~ x1 | group", data, family="logit"),
    }

    def body(out: Record, estimate: Callable[[], Any]) -> None:
        fit = estimate()
        flatten("fixef()", fit.fixef(), out)
        flatten("fixef_estimates", fit.fixef_estimates, out)

    for model, estimate in fits.items():
        run_case(
            cases,
            f"fixef | {model}",
            lambda out, estimate=estimate: body(out, estimate),
        )


def did2s_cases(pf: Any, cases: dict[str, Record]) -> None:
    """`did2s()` on the staggered panel that ships with pyfixest."""
    data = pd.read_csv(Path(pf.__file__).parent / "did" / "data" / "df_het.csv")
    second_stages = {
        "static": "~ treat",
        "event study": "~ i(rel_year_binned, ref=-1.0)",
    }
    for name, second_stage in second_stages.items():
        run_case(
            cases,
            f"did2s | {name}",
            lambda out, second_stage=second_stage: record_result(
                pf.did2s(
                    data,
                    yname="dep_var",
                    first_stage="~ 0 | state + year",
                    second_stage=second_stage,
                    treatment="treat",
                    cluster="state",
                ),
                out,
            ),
        )


def multiple_estimation_cases(
    pf: Any, data: pd.DataFrame, cases: dict[str, Record]
) -> None:
    """Multiple estimations: their models, the order and the names."""
    # Row 0 leaves both models of `sw(y_infinite, y_missing)` and is the only
    # row of its level. pyfixest today drops rows with missing values before it
    # encodes categoricals but drops infinite rows afterwards, so only the
    # model of `y_missing` encodes the contrast without that level. The case
    # pins today's numbers, not a decided behavior.
    data_with_lone_level = data.assign(
        cat=data["cat"].where(data.index != 0, "lone"),
        y_infinite=data["y"].where(data.index != 0, np.inf),
        y_missing=data["y"].where(data.index != 0),
    )

    def scale_by_call_count() -> Callable[[pd.Series], pd.Series]:
        """Return a function that scales by 1, 2, 3, ... on successive calls."""
        factors = itertools.count(1)
        return lambda column: next(factors) * column

    calls = {
        "csw regressors": lambda: pf.feols("y ~ csw(x1, x2) | group", data),
        "sw0 fixed effects": lambda: pf.feols("y ~ x1 | sw0(group, period)", data),
        "two dependent variables, csw0 fixed effects": lambda: pf.feols(
            "y + y2 ~ x1 | csw0(group, period)", data
        ),
        "sw dependent variables": lambda: pf.feols("sw(y, y2) ~ x1 + x2", data),
        "missing values, two samples": lambda: pf.feols(
            "y ~ csw(x1, x2_missing) | group", data
        ),
        "split": lambda: pf.feols("y ~ x1 + x2 | group", data, split="half"),
        "fsplit, csw regressors": lambda: pf.feols(
            "y ~ csw(x1, x2_missing) | group", data, fsplit="half"
        ),
        "iv, two dependent variables": lambda: pf.feols(
            "sw(y, y2) ~ x1 + [endog ~ z] | sw0(group)", data
        ),
        "weights, csw regressors": lambda: pf.feols(
            "y ~ csw(x1, x2) | group", data, weights="w"
        ),
        # the second model adds a float, an integer and a float column
        "sw regressors of mixed dtypes": lambda: pf.feols(
            "y ~ sw(x1, x2 + assigned + z) | group", data
        ),
        # both models store a column `C(cat, contr.sum)[S.a]`, with other values
        "sw dependent variables, contrast on other levels": lambda: pf.feols(
            "sw(y_infinite, y_missing) ~ x1 + C(cat, contr.sum)", data_with_lone_level
        ),
        # four models, each with other values of `scaled(x1)`
        "quantile process, a function that changes per call": lambda: pf.quantreg(
            "sw(y, y2) ~ scaled(x1)",
            data,
            quantile=[0.25, 0.75],
            context={"scaled": scale_by_call_count()},
        ),
        "poisson, csw regressors": lambda: pf.fepois(
            "count ~ csw(x1, x2_missing) | group", data
        ),
        "logit, sw0 fixed effects": lambda: pf.feglm(
            "binary ~ x1 | sw0(group)", data, family="logit"
        ),
    }
    for name, call in calls.items():
        run_case(
            cases,
            f"multiple estimation | {name}",
            lambda out, call=call: record_result(call(), out),
        )


def resampling_cases(pf: Any, data: pd.DataFrame, cases: dict[str, Record]) -> None:
    """Seeded `wildboottest()`, `rwolf()`, `wyoung()`, `ritest()`, `decompose()`."""

    def clustered() -> Any:
        return pf.feols("y ~ x1 + x2 | group", data, vcov={"CRV1": "group"})

    def randomized(estimate: Callable[..., Any], fml: str) -> Callable[[], Any]:
        return lambda: estimate(fml, data).ritest(
            "assigned", cluster="unit", reps=50, rng=np.random.default_rng(1)
        )

    def two_outcomes(vcov: Any) -> Any:
        return pf.feols("sw(y, y2) ~ x1 + x2 | group", data, vcov=vcov)

    calls = {
        "wildboottest | fixed effects": lambda: clustered().wildboottest(
            reps=99, param="x1", seed=1
        ),
        "wildboottest | no fixed effects": lambda: pf.feols(
            "y ~ x1 + x2", data, vcov={"CRV1": "group"}
        ).wildboottest(reps=99, param="x1", seed=1),
        "rwolf | clustered": lambda: pf.rwolf(
            two_outcomes({"CRV1": "group"}), "x1", reps=99, seed=1
        ),
        "rwolf | heteroskedastic": lambda: pf.rwolf(
            two_outcomes("hetero"), "x1", reps=99, seed=1
        ),
        "wyoung | clustered": lambda: pf.wyoung(
            two_outcomes({"CRV1": "group"}), "x1", reps=99, seed=1
        ),
        "ritest | ols": randomized(pf.feols, "y ~ assigned + x1 | period"),
        "ritest | poisson": randomized(pf.fepois, "count ~ assigned + x1 | period"),
        "decompose | gelbach": lambda: (
            pf.feols("y ~ x1 + x2 + z | group", data)
            .decompose(param="x1", reps=20, seed=1)
            .tidy()
        ),
    }
    for name, call in calls.items():
        run_case(
            cases,
            f"resampling | {name}",
            lambda out, call=call: flatten("result", call(), out),
        )


def run_cases(package_root: Path) -> dict[str, Record]:
    """Run every case against the pyfixest found under `package_root`."""
    import pyfixest as pf

    imported = Path(pf.__file__).resolve()
    if not imported.is_relative_to(package_root.resolve()):
        raise RuntimeError(
            f"Imported pyfixest from {imported}, not from {package_root}. "
            "The record would describe the wrong code."
        )
    data = panel()
    cases: dict[str, Record] = {}
    inference_cases(pf, data, cases)
    predict_cases(pf, data, cases)
    fixef_cases(pf, data, cases)
    did2s_cases(pf, cases)
    multiple_estimation_cases(pf, data, cases)
    resampling_cases(pf, data, cases)
    return cases


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------


def difference(a: Any, b: Any, rtol: float) -> str | None:
    """Describe how two recorded values differ, or return `None` if they agree."""
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            return f"{a.dtype}{a.shape} became {b.dtype}{b.shape}"
        if a.tobytes() == b.tobytes():
            return None
        if a.dtype.kind != "f":
            return "values differ"
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            return "missing values moved"
        with np.errstate(divide="ignore", invalid="ignore"):
            relative = np.where(a == b, 0.0, np.abs(a - b) / np.abs(a))
        largest = np.nanmax(relative, initial=0.0)
        if rtol > 0 and largest <= rtol:
            return None
        return f"largest relative difference {largest:.3g}"
    if isinstance(a, float) and isinstance(b, float):
        if a == b or (math.isnan(a) and math.isnan(b)):
            return None
        if rtol > 0 and math.isclose(a, b, rel_tol=rtol, abs_tol=0.0):
            return None
        return f"{a!r} became {b!r}"
    if type(a) is type(b) and a == b:
        return None
    return f"{a!r} became {b!r}"


def compare_cases(
    reference: dict[str, Record], current: dict[str, Record], rtol: float
) -> list[str]:
    """List every value that differs between two records, by case and name."""
    differences = []
    for case in sorted(reference.keys() | current.keys()):
        if case not in reference or case not in current:
            side = "the reference" if case in reference else "the working tree"
            differences.append(f"{case}: only in {side}")
            continue
        before, after = reference[case], current[case]
        for name in sorted(before.keys() | after.keys()):
            if name not in before or name not in after:
                side = "the reference" if name in before else "the working tree"
                differences.append(f"{case} :: {name}: only in {side}")
            elif (change := difference(before[name], after[name], rtol)) is not None:
                differences.append(f"{case} :: {name}: {change}")
    return differences


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def cases_of(package_root: Path) -> dict[str, Record]:
    """Run the cases in a fresh interpreter that imports from `package_root`."""
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "cases.pkl"
        environment = os.environ | SINGLE_THREADED | {"PYTHONPATH": str(package_root)}
        if package_root != ROOT:
            # an exported revision has no Rust project to rebuild
            environment["MATURIN_IMPORT_HOOK_ENABLED"] = "0"
        subprocess.run(
            [sys.executable, "-P", __file__, "_cases", str(package_root), str(path)],
            env=environment,
            check=True,
        )
        return pickle.loads(path.read_bytes())


def record(revision: str) -> None:
    """Record the reference from the package as it is at `revision`."""
    commit = git("rev-parse", "--verify", f"{revision}^{{commit}}")
    changed = subprocess.run(
        ["git", "diff", "--quiet", commit, "--", *RUST_INPUTS], cwd=ROOT, check=False
    ).returncode
    if changed:
        raise SystemExit(
            f"The Rust sources differ between {revision} and the working tree, so "
            "the working tree's compiled extension cannot stand in for that "
            "revision's. This check compares Python changes only."
        )
    import pyfixest.core._core_impl as extension

    if not Path(extension.__file__).resolve().is_relative_to(ROOT):
        raise SystemExit(
            f"Imported the compiled extension from {extension.__file__}, not from "
            f"{ROOT}. Run the check through pixi from the checkout it compares."
        )

    with tempfile.TemporaryDirectory() as export:
        archive = subprocess.run(
            ["git", "archive", commit, "pyfixest"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        ).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(export, filter="data")
        shutil.copy(extension.__file__, Path(export) / "pyfixest" / "core")
        cases = cases_of(Path(export))
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    REFERENCE.write_bytes(
        pickle.dumps({"commit": commit, "harness": harness_digest(), "cases": cases})
    )
    print(f"Recorded {summary(cases)} from {revision} ({commit[:9]}) in {REFERENCE}.")


def compare(rtol: float, show_all: bool) -> int:
    """Compare the working tree with the reference; return the exit code."""
    if not REFERENCE.exists():
        raise SystemExit(
            f"No reference at {REFERENCE}. Record one first, for example with "
            "pixi run -e py312 proof-record origin/master."
        )
    recorded = pickle.loads(REFERENCE.read_bytes())
    if recorded.get("harness") != harness_digest():
        raise SystemExit(
            f"{Path(__file__).name} changed since the reference was recorded, so "
            "the two sides would run different cases. Record the reference again."
        )
    cases = cases_of(ROOT)
    differences = compare_cases(recorded["cases"], cases, rtol)
    how = "bitwise" if rtol == 0 else f"within a relative tolerance of {rtol:g}"
    print(
        f"Compared {summary(cases)} of the working tree with "
        f"{recorded['commit'][:9]}, {how}: {len(differences)} differences."
    )
    shown = differences if show_all else differences[:MAX_LISTED]
    for line in shown:
        print(f"  {line}")
    if len(shown) < len(differences):
        print(
            f"  ... and {len(differences) - len(shown)} more; pass --all to list them."
        )
    return 1 if differences else 0


def harness_digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def summary(cases: dict[str, Record]) -> str:
    rejected = sum("error" in case for case in cases.values())
    values = sum(len(case) for case in cases.values())
    return f"{len(cases)} cases ({rejected} rejected, {values} values)"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    record_command = commands.add_parser(
        "record", help="record the reference from a revision"
    )
    record_command.add_argument("revision", help="a commit, branch or tag")
    compare_command = commands.add_parser(
        "compare", help="compare the working tree with the reference"
    )
    compare_command.add_argument(
        "--rtol",
        type=float,
        default=0.0,
        help="relative tolerance for floating-point values; 0 compares bitwise",
    )
    compare_command.add_argument(
        "--all", action="store_true", help="list every difference, not the first 50"
    )
    cases_command = commands.add_parser("_cases")
    cases_command.add_argument("package_root", type=Path)
    cases_command.add_argument("output", type=Path)
    arguments = parser.parse_args()

    if arguments.command == "record":
        record(arguments.revision)
    elif arguments.command == "compare":
        return compare(arguments.rtol, arguments.all)
    else:
        cases = run_cases(arguments.package_root)
        arguments.output.write_bytes(pickle.dumps(cases))
    return 0


if __name__ == "__main__":
    sys.exit(main())
