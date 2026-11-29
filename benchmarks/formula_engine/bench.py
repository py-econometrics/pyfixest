"""Time model-matrix construction and full fits for one formula engine.

Run the same file from a checkout of each engine and compare the CSVs:

    python benchmarks/formula_engine/bench.py --label master  --out master.csv
    python benchmarks/formula_engine/bench.py --label formula --out formula.csv
    python benchmarks/formula_engine/compare.py master.csv formula.csv

Every case is a formula that the formulaic-based and the formula-based
pyfixest both accept and that fits the same model. Each case runs in its own
process, so its peak memory is its own.
"""

from __future__ import annotations

import argparse
import csv
import json
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]

_X = [f"x{j}" for j in range(1, 17)]
_FE3 = "indiv_id + firm_id + year"

# name -> (formula, number of models)
CASES: dict[str, tuple[str, int]] = {
    # single estimation
    "single: 16 regressors, no FE": (f"y ~ {' + '.join(_X)}", 1),
    "single: 16 regressors, 3 FE": (f"y ~ {' + '.join(_X)} | {_FE3}", 1),
    "single: C(year) + C(industry), no FE": ("y ~ x1 + x2 + C(year) + C(industry)", 1),
    "single: string column + C(year), 1 FE": (
        "y ~ x1 + x2 + industry + C(year) | firm_id",
        1,
    ),
    "single: x1 by C(industry) slopes, 2 FE": (
        "y ~ x1 + x2 + C(industry):x1 | indiv_id + firm_id",
        1,
    ),
    "single: log + poly, 1 FE": ("y ~ log(exp_y) + poly(x1, 3) + x2 | firm_id", 1),
    "single: IV, 2 FE": ("y ~ x2 + x3 + [x1 ~ x4 + x5] | indiv_id + firm_id", 1),
    "single: varying slopes": ("y ~ x1 + x2 | firm_id[x3] + year", 1),
    # multiple estimation
    "multi: csw over 16 regressors, no FE": (f"y ~ csw({', '.join(_X)})", 16),
    "multi: csw over 16 regressors, 3 FE": (f"y ~ csw({', '.join(_X)}) | {_FE3}", 16),
    "multi: 2 outcomes x csw over 8, 2 FE": (
        f"sw(y, exp_y) ~ csw({', '.join(_X[:8])}) | firm_id + year",
        16,
    ),
    "multi: sw over categorical terms, no FE": (
        "y ~ x1 + sw(x2, C(year), C(industry), C(industry):x2)",
        4,
    ),
}


def make_data(n: int, seed: int = 929) -> pd.DataFrame:
    """Return the modular benchmark panel plus a 50-level string column."""
    sys.path.insert(0, str(REPO))
    from benchmarks.modular.dgp_functions import base_dgp

    data = base_dgp(n=n, type_="simple", k=16, max_k=16, seed=seed)
    rng = np.random.default_rng(seed)
    levels = np.array([f"industry_{j:02d}" for j in range(50)])
    data["industry"] = levels[rng.integers(0, 50, size=len(data))]
    return data


def _build_model_matrices(fml: str, data: pd.DataFrame) -> None:
    """Parse the formula and materialize every expanded model's matrices."""
    from pyfixest.estimation.formula.parse import Formula

    formulas = Formula.parse(fml)
    try:  # formula engine: one pass materializes every model
        from pyfixest.estimation.formula.model_matrix import ModelMatrix, fit_formulas
    except ImportError:  # formulaic engine: one pass per model
        from pyfixest.estimation.formula.model_matrix import create_model_matrix

        for formula in formulas:
            create_model_matrix(formula=formula, data=data, drop_singletons=True)
        return
    fitted = fit_formulas(formulas, data)
    for formula in formulas:
        ModelMatrix(
            formula=formula, data=data, fitted=fitted[formula], drop_singletons=True
        )


def _time(function, repeats: int) -> list[float]:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return times


def run_case(name: str, n: int, repeats: int) -> dict:
    """Time one case in this process and report its peak resident memory."""
    import warnings

    import pyfixest as pf

    warnings.simplefilter("ignore")
    fml, n_models = CASES[name]
    # Compile and import on a small sample so neither is timed.
    small = make_data(20_000)
    pf.feols(fml, small)
    data = make_data(n)

    matrix = _time(lambda: _build_model_matrices(fml, data.copy(deep=False)), repeats)
    fit = _time(lambda: pf.feols(fml, data, lean=True), repeats)
    # ru_maxrss is bytes on macOS and kilobytes on Linux.
    scale = 1 if sys.platform == "darwin" else 1024
    return {
        "case": name,
        "n": len(data),
        "models": n_models,
        "matrix_min_s": min(matrix),
        "matrix_median_s": statistics.median(matrix),
        "fit_min_s": min(fit),
        "fit_median_s": statistics.median(fit),
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 1e9,
    }


def main() -> None:
    """Run every case in its own process and write the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="engine")
    parser.add_argument("--n", type=int, nargs="+", default=[10_000_000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--case", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.case is not None:
        print(json.dumps(run_case(args.case, args.n[0], args.repeats)))
        return

    rows = []
    for n in args.n:
        for name in CASES:
            result = subprocess.run(
                [
                    *(sys.executable, __file__, "--case", name),
                    *("--n", str(n), "--repeats", str(args.repeats)),
                ],
                capture_output=True,
                text=True,
            )
            if result.returncode:
                sys.exit(f"{name} failed:\n{result.stderr[-2000:]}")
            row = {"label": args.label, **json.loads(result.stdout.splitlines()[-1])}
            rows.append(row)
            print(
                f"{args.label:8} n={row['n']:>9,} {name:42} "
                f"matrix {row['matrix_min_s']:7.2f}s  fit {row['fit_min_s']:7.2f}s  "
                f"rss {row['peak_rss_gb']:5.2f}GB",
                flush=True,
            )
    if args.out is not None:
        with args.out.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
