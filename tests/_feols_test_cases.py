from __future__ import annotations

import re

import numpy as np
import pandas as pd


def same(fml: str) -> tuple[str, str]:
    """Pair a formula that pyfixest and R fixest spell the same way."""
    return fml, fml


def _pyfixest_fmls(fml_pairs: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    return tuple(fml for fml, _ in fml_pairs)


# Each `*_fml_pairs` entry holds the pyfixest formula and the R fixest formula that
# has to fit the same model.
ols_fml_pairs = (
    same("Y~X1"),
    same("Y~X1+X2"),
    same("Y~X1|f2"),
    same("Y~X1|f2+f3"),
    same("Y ~ X1 + exp(X2)"),
    ("Y ~ X1 + C(f1)", "Y ~ X1 + factor(f1, exclude = NA)"),
    same("Y ~ X1 + i(f1, ref = 1)"),
    same("Y ~ X1 + i(f2, ref = 2.0)"),
    (
        "Y ~ X1 + C(f1) + C(f2)",
        "Y ~ X1 + factor(f1, exclude = NA) + factor(f2, exclude = NA)",
    ),
    ("Y ~ X1 + C(f1) | f2", "Y ~ X1 + factor(f1, exclude = NA) | f2"),
    same("Y ~ X1 + i(f1, ref = 3.0) | f2"),
    ("Y ~ X1 + C(f1) | f2 + f3", "Y ~ X1 + factor(f1, exclude = NA) | f2 + f3"),
    same("Y ~ X1 + i(f1, ref = 1) | f2 + f3"),
    same("Y ~ X1 + i(f1) + i(f2)"),
    same("Y ~ X1 + i(f1, ref = 1) + i(f2, ref = 2)"),
    # C():C() is not compared with R yet.
    # "Y ~ X1 + C(f1):C(fe2)",
    # "Y ~ X1 + C(f1):C(fe2) | f3",
    same("Y ~ X1 + X2:f1"),
    same("Y ~ X1 + X2:f1 | f3"),
    same("Y ~ X1 + X2:f1 | f3 + f1"),
    # These currently make fepois prohibitively slow.
    # "log(Y) ~ X1:X2 | f3 + f1",
    # "log(Y) ~ log(X1):X2 | f3 + f1",
    # "Y ~  X2 + exp(X1) | f3 + f1",
    same("Y ~ X1 + i(f1,X2)"),
    same("Y ~ X1 + i(f1,X2) + i(f2, X2)"),
    same("Y ~ X1 + i(f1,X2, ref =1) + i(f2)"),
    same("Y ~ X1 + i(f1,X2, ref =1) + i(f2, X1, ref =2)"),
    same("Y ~ X1 + i(f2,X2)"),
    same("Y ~ X1 + i(f1,X2) | f2"),
    same("Y ~ X1 + i(f1,X2) | f2 + f3"),
    same("Y ~ X1 + i(f1,X2, ref=1.0)"),
    same("Y ~ X1 + i(f2,X2, ref=2.0)"),
    same("Y ~ X1 + i(f1,X2, ref=3.0) | f2"),
    same("Y ~ X1 + i(f1,X2, ref=4.0) | f2 + f3"),
    # C():X and C():C() are not compared with R yet.
    # "Y ~ C(f1):X2",
    # "Y ~ C(f1):C(f2)",
    same("Y ~ X1 + I(X2 ** 2)"),
    same("Y ~ X1 + I(X1 ** 2) + I(X2**4)"),
    same("Y ~ X1*X2"),
    same("Y ~ X1*X2 | f1+f2"),
    # Formulaic does not implement the former X1/X2 translation yet.
    # "Y ~ X1/X2",
    # "Y ~ X1/X2 | f1+f2",
    same("Y ~ X1 + poly(X2, 2) | f1"),
)
ols_fmls = _pyfixest_fmls(ols_fml_pairs)


ols_but_not_poisson_fml_pairs = (
    same("log(Y) ~ X1"),
    ("Y~X1|f2:f3", "Y~X1|f2^f3"),
    ("Y~X1|f1 + f2:f3", "Y~X1|f1 + f2^f3"),
    ("Y~X1|f2:f3:f1", "Y~X1|f2^f3^f1"),
)


iv_fml_pairs = (
    ("Y ~ 1 + [X1 ~ Z1]", "Y ~ 1 | X1 ~ Z1"),
    ("Y ~  X2 + [X1 ~ Z1]", "Y ~  X2 | X1 ~ Z1"),
    ("Y ~ X2 + C(f1) + [X1 ~ Z1]", "Y ~ X2 + factor(f1, exclude = NA) | X1 ~ Z1"),
    ("Y2 ~ 1 + [X1 ~ Z1]", "Y2 ~ 1 | X1 ~ Z1"),
    ("Y2 ~ X2 + [X1 ~ Z1]", "Y2 ~ X2 | X1 ~ Z1"),
    ("Y2 ~ X2 + C(f1) + [X1 ~ Z1]", "Y2 ~ X2 + factor(f1, exclude = NA) | X1 ~ Z1"),
    ("Y ~ 1 + [X1 ~ Z1] | f1", "Y ~ 1 | f1 | X1 ~ Z1"),
    ("Y ~ 1 + [X1 ~ Z1] | f1 + f3", "Y ~ 1 | f1 + f3 | X1 ~ Z1"),
    ("Y ~ 1 + [X1 ~ Z1] | f1:f2", "Y ~ 1 | f1^f2 | X1 ~ Z1"),
    ("Y ~  X2 + [X1 ~ Z1] | f3", "Y ~  X2| f3 | X1 ~ Z1"),
    ("Y ~ 1 + [X1 ~ Z1 + Z2]", "Y ~ 1 | X1 ~ Z1 + Z2"),
    ("Y ~ X2 + [X1 ~ Z1 + Z2]", "Y ~ X2 | X1 ~ Z1 + Z2"),
    (
        "Y ~ X2 + C(f3) + [X1 ~ Z1 + Z2]",
        "Y ~ X2 + factor(f3, exclude = NA) | X1 ~ Z1 + Z2",
    ),
    ("Y ~ 1 + [X1 ~ Z1 + Z2] | f1", "Y ~ 1 | f1 | X1 ~ Z1 + Z2"),
    ("Y2 ~ 1 + [X1 ~ Z1 + Z2] | f1 + f3", "Y2 ~ 1 | f1 + f3 | X1 ~ Z1 + Z2"),
    ("Y2 ~  X2 + [X1 ~ Z1 + Z2] | f2", "Y2 ~  X2| f2 | X1 ~ Z1 + Z2"),
)
iv_fmls = _pyfixest_fmls(iv_fml_pairs)


glm_fml_pairs = (
    same("Y ~ X1"),
    same("Y ~ X1 + X2"),
    same("Y ~ X1*X2"),
    same("Y ~ X1 + f1:X2"),
    same("Y ~ X1 | f1"),
    same("Y ~ X1 + X2 | f1"),
    same("Y ~ X1 | f1 + f2"),
    same("Y ~ X1 + X2 | f1 + f2"),
    same("Y ~ X1*X2 | f1"),
)
glm_fmls = _pyfixest_fmls(glm_fml_pairs)


ssc_fml_pairs = (
    same("Y ~ X1 + X2 + f1"),
    same("Y ~ X1 + X2 | f1"),
    same("Y ~ X1 + X2 | f2"),
    same("Y ~ X1 + X2 | f1 + f2"),
    same("Y ~ X1 + X2 | f1 + f2 + f3"),
    ("Y ~ X1 + X2 | f1:f2", "Y ~ X1 + X2 | f1^f2"),
    # Representative slope structures for the SSC grid; the dedicated slope
    # suite covers the wider range of formulas and estimation behavior.
    same("Y ~ X1 + X2 | f1[Z1]"),
    same("Y ~ X1 + X2 | f1[[Z1]]"),
    same("Y ~ X1 + X2 | f1[[Z1]] + f2"),
)


ssc_fml_pair_vcov_dropna_cases = tuple(
    (fml, r_fml, dropna, vcov)
    for fml, r_fml in ssc_fml_pairs
    for dropna in (True, False)
    for vcov in ("iid", "hetero", "f1", "f2", "f1+f2")
    if dropna or vcov in ("iid", "hetero") or vcov in fml
)
ssc_fml_pair_vcov_dropna_case_ids = tuple(
    f"fml={ssc_fml_pairs.index((fml, r_fml))}-vcov={vcov}-dropna={dropna}"
    for fml, r_fml, dropna, vcov in ssc_fml_pair_vcov_dropna_cases
)


ALL_F3_TYPES = ("str", "object", "int", "categorical", "float")


def fixed_effect_interactions_to_legacy(fml: str) -> str:
    """Translate ``:`` fixed-effect interactions to the legacy ``^`` spelling."""
    parts = fml.split("|")
    for index, part in enumerate(parts[1:], start=1):
        if "~" not in part:
            parts[index] = part.replace(":", "^")
            break
    return "|".join(parts)


def instrument_block_to_fixest(fml: str) -> str:
    """Move an instrument block ``+ [X1 ~ Z1]`` behind the fixed effects."""
    block = re.search(r"\s*\+\s*\[([^\[\]]*~[^\[\]]*)\]", fml)
    if block is None:
        return fml
    return f"{fml[: block.start()]}{fml[block.end() :]} | {block[1]}"


FEOLS_FML_PAIRS = tuple(dict.fromkeys(ols_fml_pairs + ols_but_not_poisson_fml_pairs))
FEOLS_FORMULAS = _pyfixest_fmls(FEOLS_FML_PAIRS)

# Every formula uses the historical string representation. Formulas involving f3
# additionally exercise every supported pandas representation without collecting
# irrelevant combinations that would immediately skip.
FEOLS_FML_PAIR_F3_CASES = (
    *((fml, r_fml, "str") for fml, r_fml in FEOLS_FML_PAIRS),
    *(
        (fml, r_fml, f3_type)
        for fml, r_fml in FEOLS_FML_PAIRS
        if "f3" in fml
        for f3_type in ALL_F3_TYPES[1:]
        # Object fixed effects are intentionally rejected; covariates still allow them.
        if f3_type != "object" or "f3" not in fml.partition("|")[2]
    ),
)
FEOLS_FORMULA_F3_CASES = tuple(
    (fml, f3_type) for fml, _, f3_type in FEOLS_FML_PAIR_F3_CASES
)


def convert_f3(data: pd.DataFrame, f3_type: str) -> pd.DataFrame:
    """Convert f3 to the requested representation."""
    if f3_type == "categorical":
        data["f3"] = pd.Categorical(data["f3"])
    elif f3_type == "int":
        data["f3"] = data["f3"].astype(float).astype(np.int32)
    elif f3_type == "str":
        data["f3"] = data["f3"].astype("string")
    elif f3_type == "object":
        data["f3"] = data["f3"].astype(object)
    elif f3_type == "float":
        data["f3"] = data["f3"].astype(float)
    else:  # pragma: no cover - the case matrix is closed above
        raise ValueError(f"Unsupported f3_type: {f3_type}")
    return data


def build_feols_data_variants(
    base: pd.DataFrame,
) -> dict[tuple[bool, str], pd.DataFrame]:
    """Build the missing-data and factor-type inputs shared by parity suites."""
    variants = {}
    for dropna in (False, True):
        for f3_type in ALL_F3_TYPES:
            data = base.dropna() if dropna else base.copy()
            data.where(data != "nan", np.nan, inplace=True)
            variants[(dropna, f3_type)] = convert_f3(data, f3_type)
    return variants
