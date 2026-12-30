"""
Comprehensive tests for pyfixest i() syntax.

Tests cover:
- Simple i(var) with different factor types
- Factor x Continuous: i(var, continuous)
- Factor x Factor: i(var1, var2)
- Binning: bin and bin2 parameters
- Intercept control: 0+, -1, 1+ syntax
- Fixed effects combinations
- Multiple i() terms
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest
import rpy2.robjects as ro
from rpy2.rinterface_lib.embedded import RRuntimeError
from rpy2.robjects.packages import importr

from pyfixest.errors import FormulaSyntaxError
from pyfixest.estimation import feols

fixest = importr("fixest")
stats = importr("stats")

# Tolerances for coefficient comparison
RTOL = 1e-5
ATOL = 1e-8


# =============================================================================
# Helper Functions
# =============================================================================


def normalize_coef_name(name: str) -> str:
    """Normalize coefficient name for comparison between R and Python."""
    name = str(name)
    # R uses (Intercept), Python uses Intercept
    if name == "(Intercept)":
        return "Intercept"

    # Normalize float formatting in factor levels (1.0 vs 1)
    def normalize_float_level(match):
        prefix = match.group(1)
        num = float(match.group(2))
        suffix = match.group(3) or ""
        if num == int(num):
            return f"{prefix}{int(num)}{suffix}"
        return match.group(0)

    name = re.sub(r"(::)(-?\d+\.0)(\b|:)", normalize_float_level, name)
    return name.replace("::-Inf", "::-inf")


def get_r_coef_names(fit_r) -> list[str]:
    """Extract coefficient names from R fixest fit."""
    ro.globalenv["fit_tmp"] = fit_r
    names = ro.r("names(coef(fit_tmp))")
    ro.r("rm(fit_tmp)")
    if names is ro.NULL or names is None:
        return []
    return [normalize_coef_name(n) for n in names]


def get_r_coef_values(fit_r) -> np.ndarray:
    """Extract coefficient values from R fixest fit."""
    ro.globalenv["fit_tmp"] = fit_r
    coefs = ro.r("as.numeric(coef(fit_tmp))")
    ro.r("rm(fit_tmp)")
    return np.array(coefs)


def assert_models_match(
    py_names: list[str],
    py_values: np.ndarray,
    r_names: list[str],
    r_values: np.ndarray,
    check_names: bool = True,
) -> None:
    """Assert pyfixest and R fixest models match."""
    assert len(py_names) == len(r_names), (
        f"Coefficient count mismatch: py={len(py_names)}, r={len(r_names)}"
    )
    if check_names:
        assert py_names == r_names, f"Name mismatch:\n  py={py_names}\n  r={r_names}"
    np.testing.assert_allclose(py_values, r_values, rtol=RTOL, atol=ATOL)


def compare_with_r(
    r_fml: str, df: pd.DataFrame, py_fml: str | None = None
) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    """
    Compare pyfixest and R fixest models.

    Returns (py_names, py_values, r_names, r_values).
    """
    py_formula = py_fml if py_fml is not None else r_fml
    fit_py = feols(py_formula, df)
    py_names = [normalize_coef_name(str(n)) for n in fit_py._coefnames]
    py_values = fit_py.coef().values

    fit_r = fixest.feols(ro.Formula(r_fml), df)
    r_names = get_r_coef_names(fit_r)
    r_values = get_r_coef_values(fit_r)

    return py_names, py_values, r_names, r_values


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture(scope="module")
def df_het() -> pd.DataFrame:
    """Load heterogeneous treatment effects data."""
    np.random.seed(123)
    df = pd.read_csv("pyfixest/did/data/df_het.csv")
    df["X"] = np.random.normal(size=len(df))
    return df


@pytest.fixture(scope="module")
def df_test() -> pd.DataFrame:
    """Create test data with various factor types."""
    np.random.seed(42)
    n = 200

    return pd.DataFrame(
        {
            "Y": np.random.randn(n),
            "X1": np.random.randn(n),
            "X2": np.random.randn(n),
            # String factor
            "f_str": np.random.choice(["apple", "banana", "cherry"], n),
            # Integer factor
            "f_int": np.random.choice([1, 2, 3, 10, 20], n),
            # Float factor
            "f_float": np.random.choice([1.0, 2.0, 3.0], n),
            # Second string factor for interactions
            "g": np.random.choice(["X", "Y", "Z"], n),
            # Fixed effects
            "fe1": np.random.choice(range(10), n),
            "fe2": np.random.choice(range(5), n),
        }
    )


# =============================================================================
# Coefficient Names
# =============================================================================


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "r_fml,py_fml,names",
    [
        (
            "Y ~ i(f_str)",
            "Y ~ i(f_str)",
            {
                "Intercept": "(Intercept)",
                "f_str::banana": "f_str::banana",
                "f_str::cherry": "f_str::cherry",
            },
        ),
        (
            "Y ~ i(f_float)",
            "Y ~ i(f_float)",
            {
                "Intercept": "(Intercept)",
                "f_float::2.0": "f_float::2",
                "f_float::3.0": "f_float::3",
            },
        ),
        (
            "Y ~ i(f_inf, ref=3)",
            "Y ~ i(f_inf, ref=3)",
            {
                "Intercept": "(Intercept)",
                "f_inf::-inf": "f_inf::-Inf",
                "f_inf::-1.0": "f_inf::-1",
            },
        ),
        (
            "Y ~ i(f_int, X1, ref=1)",
            "Y ~ i(f_int, X1, ref=1)",
            {
                "Intercept": "(Intercept)",
                "f_int::2:X1": "f_int::2:X1",
                "f_int::3:X1": "f_int::3:X1",
                "f_int::10:X1": "f_int::10:X1",
                "f_int::20:X1": "f_int::20:X1",
            },
        ),
        (
            "Y ~ i(f_str, i.g, ref='apple', ref2='X')",
            "Y ~ i(f_str, g, ref='apple', ref2='X')",
            {
                "Intercept": "(Intercept)",
                "f_str::banana:g::Y": "f_str::banana:g::Y",
                "f_str::banana:g::Z": "f_str::banana:g::Z",
                "f_str::cherry:g::Y": "f_str::cherry:g::Y",
                "f_str::cherry:g::Z": "f_str::cherry:g::Z",
            },
        ),
        (
            "Y ~ i(f_str, bin=list(apples=c('apple','banana')), ref='cherry')",
            "Y ~ i(f_str, bin={'apples': ['apple','banana']}, ref='cherry')",
            {"Intercept": "(Intercept)", "f_str::apples": "f_str::apples"},
        ),
    ],
    ids=["string", "float", "infinite", "continuous", "two-factors", "bin"],
)
def test_coefficient_names_vs_fixest(df_test, r_fml, py_fml, names):
    """Each pyfixest name has the value of the `fixest` name written next to it."""
    data = df_test.assign(f_inf=df_test["f_float"].replace({1.0: -np.inf, 2.0: -1.0}))
    coef = feols(py_fml, data).coef()
    fit_r = fixest.feols(ro.Formula(r_fml), data)
    names_r = list(ro.r("function(fit) names(coef(fit))")(fit_r))
    coef_r = pd.Series(np.asarray(stats.coef(fit_r)), index=names_r)

    assert list(coef.index) == list(names)
    assert sorted(names_r) == sorted(names.values())
    np.testing.assert_allclose(coef, coef_r[list(names.values())], rtol=RTOL, atol=ATOL)


# =============================================================================
# Basic i() Tests (existing)
# =============================================================================


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "formula",
    [
        "dep_var ~ i(rel_year, ref=1.0)",
        "dep_var ~ i(rel_year, ref=-2.0)",
        "dep_var ~ i(rel_year, treat, ref=1.0)",
        "dep_var ~ i(rel_year, treat, ref=-2.0)",
    ],
)
def test_i_reference_exclusion(df_het, formula):
    """Test that reference levels are properly excluded."""
    py_names, py_values, r_names, r_values = compare_with_r(formula, df_het)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml",
    [
        "dep_var ~ i(state)",
        "dep_var ~ i(state, ref = 1)",
        "dep_var ~ i(state, year)",
        "dep_var ~ i(state, year, ref = 1)",
        "dep_var ~ i(state, year) | state",
        "dep_var ~ i(state, year, ref = 1) | state",
    ],
)
def test_i_vs_fixest(fml):
    """Test i() against R fixest."""
    df = pd.read_csv("pyfixest/did/data/df_het.csv")
    df["X"] = np.random.normal(df.shape[0])

    fit_py = feols(fml, df)
    fit_r = fixest.feols(ro.Formula(fml), df)
    np.testing.assert_allclose(
        fit_py.coef().values, np.array(fit_r.rx2("coefficients"))
    )


# =============================================================================
# Intercept Control Tests (0+, -1, 1+)
# =============================================================================


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ 0 + i(f_str)",  # No intercept, keep all levels
        "Y ~ -1 + i(f_str)",  # Same as 0 +
        "Y ~ i(f_str) - 1",  # Alternative syntax
    ],
)
def test_no_intercept_all_levels(df_test, fml):
    """Test that without intercept, all levels are kept."""
    py_names, py_values, r_names, r_values = compare_with_r(fml, df_test)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ 0 + i(f_str, ref='apple')",  # No intercept + explicit ref
        "Y ~ -1 + i(f_str, ref='banana')",  # Same with different ref
    ],
)
def test_no_intercept_with_ref(df_test, fml):
    """Test no intercept with explicit reference level."""
    py_names, py_values, r_names, r_values = compare_with_r(fml, df_test)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ 1 + i(f_str)",  # With intercept, drop first level
        "Y ~ i(f_str)",  # Same (intercept implicit)
    ],
)
def test_with_intercept_drop_level(df_test, fml):
    """Test that with intercept, first level is dropped."""
    py_names, py_values, r_names, r_values = compare_with_r(fml, df_test)
    assert_models_match(py_names, py_values, r_names, r_values)


# =============================================================================
# Binning Tests
# =============================================================================


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "r_fml,py_fml",
    [
        (
            "Y ~ i(f_str, bin=list(apples=c('apple','banana')))",
            "Y ~ i(f_str, bin={'apples': ['apple','banana']})",
        ),
        # A scalar old level bins that level instead of its characters.
        (
            "Y ~ i(f_str, bin=list(apples='apple'))",
            "Y ~ i(f_str, bin={'apples': 'apple'})",
        ),
    ],
)
def test_binning_simple(df_test, r_fml, py_fml):
    """Test i() with bin parameter.

    The label `apples` sorts before `cherry`, as `apple` does, so R and every
    engine pick the same reference level. With `fruit` they would not.
    """
    py_names, py_values, r_names, r_values = compare_with_r(r_fml, df_test, py_fml)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
def test_binning_with_ref(df_test):
    """Test i() with bin and ref parameters."""
    r_fml = "Y ~ i(f_str, bin=list(apples=c('apple','banana')), ref='apples')"
    py_fml = "Y ~ i(f_str, bin={'apples': ['apple','banana']}, ref='apples')"
    py_names, py_values, r_names, r_values = compare_with_r(r_fml, df_test, py_fml)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
def test_binning_with_continuous(df_test):
    """Test i() with bin parameter and continuous interaction."""
    r_fml = "Y ~ i(f_str, X1, bin=list(apples=c('apple','banana')))"
    py_fml = "Y ~ i(f_str, X1, bin={'apples': ['apple','banana']})"
    py_names, py_values, r_names, r_values = compare_with_r(r_fml, df_test, py_fml)
    assert_models_match(py_names, py_values, r_names, r_values)


# =============================================================================
# Factor x Factor Tests
# =============================================================================


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "r_fml,py_fml",
    [
        ("Y ~ i(f_str, i.g)", "Y ~ i(f_str, g)"),
        ("Y ~ i(f_str, i.g, ref='apple')", "Y ~ i(f_str, g, ref='apple')"),
        (
            "Y ~ i(f_str, i.g, ref='apple', ref2='X')",
            "Y ~ i(f_str, g, ref='apple', ref2='X')",
        ),
        # C() marks a numeric second variable as a factor (#1770)
        ("Y ~ i(f_str, i.f_int)", "Y ~ i(f_str, C(f_int))"),
        ("Y ~ i(f_str, i.f_int, ref2=10)", "Y ~ i(f_str, C(f_int), ref2=10)"),
        ("Y ~ i(f_str, i.f_float)", "Y ~ i(f_str, C(f_float))"),
        (
            "Y ~ i(f_str, i.f_int, bin2=list(low=c(1, 2)), ref2='low')",
            "Y ~ i(f_str, C(f_int), bin2={'low': [1, 2]}, ref2='low')",
        ),
    ],
)
def test_factor_x_factor(df_test, r_fml, py_fml):
    """Test i(factor1, factor2) interactions."""
    py_names, py_values, r_names, r_values = compare_with_r(r_fml, df_test, py_fml)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "r_fml,py_fml",
    [
        ("Y ~ i(f_str, i.g) | fe1", "Y ~ i(f_str, g) | fe1"),
        ("Y ~ i(f_str, i.f_int) | fe1", "Y ~ i(f_str, C(f_int)) | fe1"),
        (
            "Y ~ i(f_str, i.g, ref='apple', ref2='X') | fe1",
            "Y ~ i(f_str, g, ref='apple', ref2='X') | fe1",
        ),
    ],
)
def test_factor_x_factor_with_fe(df_test, r_fml, py_fml):
    """Test i(factor1, factor2) with fixed effects."""
    py_names, py_values, r_names, r_values = compare_with_r(r_fml, df_test, py_fml)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
def test_numeric_second_variable_ref2_differs_from_fixest(df_test):
    """`ref2` on a numeric second variable raises; fixest ignores it."""
    with pytest.raises(ValueError, match=r"`f_int` is numeric.*C\(f_int\)"):
        feols("Y ~ i(f_str, f_int, ref2=10)", df_test)

    fit_r = fixest.feols(ro.Formula("Y ~ i(f_str, f_int, ref2 = 10)"), df_test)
    fit_r_slopes = fixest.feols(ro.Formula("Y ~ i(f_str, f_int)"), df_test)
    np.testing.assert_allclose(
        get_r_coef_values(fit_r),
        get_r_coef_values(fit_r_slopes),
        rtol=0,
        atol=1e-10,
        err_msg="fixest no longer ignores ref2 on a numeric second variable",
    )


# =============================================================================
# Multiple i() Terms
# =============================================================================


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ i(f_str) + i(g)",
        "Y ~ i(f_str, ref='apple') + i(g, ref='X')",
        "Y ~ X1 + i(f_str) + i(g)",
    ],
)
def test_multiple_i_terms(df_test, fml):
    """Test multiple i() terms in one formula."""
    py_names, py_values, r_names, r_values = compare_with_r(fml, df_test)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ i(f_str) + i(g) | fe1",
        "Y ~ i(f_str, ref='apple') + i(g, ref='X') | fe1",
    ],
)
def test_multiple_i_terms_with_fe(df_test, fml):
    """Test multiple i() terms with fixed effects."""
    py_names, py_values, r_names, r_values = compare_with_r(fml, df_test)
    assert_models_match(py_names, py_values, r_names, r_values)


# =============================================================================
# Different Factor Types
# =============================================================================


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ i(f_str)",
        "Y ~ i(f_str, ref='apple')",
        "Y ~ i(f_int)",
        "Y ~ i(f_int, ref=1)",
        "Y ~ i(f_float)",
        "Y ~ i(f_float, ref=1)",
    ],
)
def test_factor_types(df_test, fml):
    """Test i() with string, integer, and float factors."""
    py_names, py_values, r_names, r_values = compare_with_r(fml, df_test)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ i(f_str, X1)",
        "Y ~ i(f_str, X1, ref='apple')",
        "Y ~ i(f_int, X1)",
        "Y ~ i(f_int, X1, ref=1)",
    ],
)
def test_factor_x_continuous(df_test, fml):
    """Test i(factor, continuous) with different factor types."""
    py_names, py_values, r_names, r_values = compare_with_r(fml, df_test)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
@pytest.mark.parametrize("dtype", ["bool", "boolean", "object"])
@pytest.mark.parametrize("fml", ["Y ~ i(f_str, flag)", "Y ~ i(f_str, flag) | fe1"])
def test_factor_x_boolean(df_test, fml, dtype):
    """Test that a boolean second variable is a 0/1 slope, as in fixest."""
    rng = np.random.default_rng(1756)
    flag = pd.Series(rng.choice([True, False], len(df_test)), dtype=dtype)
    if dtype != "bool":
        flag.iloc[[3, 30]] = np.nan
    fit_py = feols(fml, df_test.assign(flag=flag))
    # rpy2 converts object NaNs to TRUE; nullable booleans preserve R logical NAs.
    fit_r = fixest.feols(ro.Formula(fml), df_test.assign(flag=flag.astype("boolean")))
    assert_models_match(
        [normalize_coef_name(str(n)) for n in fit_py.coef().index],
        fit_py.coef().values,
        get_r_coef_names(fit_r),
        get_r_coef_values(fit_r),
    )


@pytest.mark.against_r_core
def test_event_study_boolean_treatment(df_het):
    """Test the event study with the boolean `treat` column of df_het."""
    fml = "dep_var ~ i(rel_year, treat, ref=-1.0) | unit + year"
    py_names, py_values, r_names, r_values = compare_with_r(fml, df_het)
    assert_models_match(py_names, py_values, r_names, r_values)


# =============================================================================
# Edge Cases
# =============================================================================


@pytest.mark.against_r_core
def test_interacted_fixed_effects(df_test):
    """Test i() with interacted fixed effects."""
    r_fml = "Y ~ i(f_str) | fe1^fe2"
    py_fml = "Y ~ i(f_str) | fe1:fe2"
    py_names, py_values, r_names, r_values = compare_with_r(r_fml, df_test, py_fml)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
def test_i_with_same_var_standalone(df_test):
    """Test i(f, X) when X is also used standalone."""
    fml = "Y ~ X1 + i(f_str, X1)"
    py_names, py_values, r_names, r_values = compare_with_r(fml, df_test)
    assert_models_match(py_names, py_values, r_names, r_values, check_names=False)


@pytest.fixture(scope="module")
def df_unused_categories(df_test) -> pd.DataFrame:
    """Categorical columns with categories absent from the data."""
    df = df_test.copy()
    # Unused first category must not become the reference level; unused last
    # category must not produce an all-zero column.
    df["f_cat"] = pd.Categorical(
        df["f_str"], categories=["avocado", "apple", "banana", "cherry", "zucchini"]
    )
    # The first observed category, not the alphabetically first, is the reference.
    df["f_cat_reordered"] = df["f_cat"].cat.reorder_categories(
        ["avocado", "cherry", "apple", "banana", "zucchini"]
    )
    df["g_cat"] = pd.Categorical(df["g"], categories=["W", "X", "Y", "Z"])
    return df


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "r_fml,py_fml",
    [
        ("Y ~ X1 + i(f_cat)", None),
        ("Y ~ X1 + i(f_cat_reordered) | fe1", None),
        ("Y ~ X1 + i(f_cat, X2)", None),
        ("Y ~ X1 + i(f_cat, i.g_cat)", "Y ~ X1 + i(f_cat, g_cat)"),
    ],
)
def test_unused_categories(df_unused_categories, r_fml, py_fml):
    """Unused categories of a categorical produce no columns, as in fixest."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message=r"\d+ collinear regressors? (was|were) dropped"
        )
        py_names, py_values, r_names, r_values = compare_with_r(
            r_fml, df_unused_categories, py_fml
        )
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
def test_unused_category_reference(df_unused_categories):
    """An unused category cannot be the reference, matching fixest."""
    fml = "Y ~ i(f_cat, ref='avocado')"
    with pytest.raises(ValueError, match=r"avocado.*not among the provided levels"):
        feols(fml, data=df_unused_categories)
    with pytest.raises(RRuntimeError, match="no match was found for 'avocado'"):
        fixest.feols(ro.Formula(fml), df_unused_categories)


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "r_fml,py_fml",
    [
        ("Y ~ X1 + i(f_str)", None),
        ("Y ~ X1 + i(f_cat)", None),
        (
            "Y ~ X1 + i(f_cat, i.g_cat, ref2='X')",
            "Y ~ X1 + i(f_cat, g_cat, ref2='X')",
        ),
    ],
)
def test_levels_fixed_before_missing_row_filter(df_unused_categories, r_fml, py_fml):
    """Levels observed only on excluded rows still affect reference selection."""
    df = df_unused_categories.copy()
    df.loc[(df["f_str"] == "apple") | (df["g"] == "X"), "Y"] = np.nan
    with pytest.warns(UserWarning, match="collinear regressors? (was|were) dropped"):
        py_names, py_values, r_names, r_values = compare_with_r(r_fml, df, py_fml)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.fixture(scope="module", params=["string", "category"])
def df_split_levels(request) -> pd.DataFrame:
    """Apple occurs only in g1; banana and cherry occur in both samples."""
    cells = [
        ("g1", "apple", 10.0),
        ("g1", "banana", 20.0),
        ("g1", "cherry", 30.0),
        ("g2", "banana", 20.0),
        ("g2", "cherry", 30.0),
    ]
    df = pd.DataFrame(
        [
            (group, level, mean + error)
            for group, level, mean in cells
            for error in [-1.5, -0.5, 0.5, 1.5]
        ],
        columns=["grp", "fc", "Y"],
    )
    df["fc"] = df["fc"].astype(request.param)
    return df


@pytest.mark.against_r_core
@pytest.mark.parametrize("split_arg", ["split", "fsplit"])
def test_split_levels_choose_sample_reference(df_split_levels, split_arg):
    """Split-local references intentionally differ from fixest 0.14.0."""
    data = df_split_levels
    fml = "Y ~ i(fc)"
    py_models = feols(fml, data=data, **{split_arg: "grp"}).to_list()
    r_models = fixest.feols(ro.Formula(fml), data, **{split_arg: ro.Formula("~grp")})
    samples = [None, "g1", "g2"] if split_arg == "fsplit" else ["g1", "g2"]
    assert [model.model.sample_split.value for model in py_models] == samples
    assert len(r_models) == len(samples)

    for i, (sample, fit_py) in enumerate(zip(samples, py_models, strict=True)):
        fit_r = r_models.rx2(i + 1)
        if sample == "g2":
            # Pyfixest uses banana; fixest keeps full-data levels and drops
            # cherry as collinear, giving an equivalent parameterization.
            py_names = ["Intercept", "fc::cherry"]
            py_values = [20.0, 10.0]
            r_names = ["Intercept", "fc::banana"]
            r_values = [30.0, -10.0]
        else:
            py_names = r_names = ["Intercept", "fc::banana", "fc::cherry"]
            py_values = r_values = [10.0, 10.0, 20.0]
        assert fit_py.coef().index.tolist() == py_names
        assert get_r_coef_names(fit_r) == r_names
        np.testing.assert_allclose(
            fit_py.coef().values,
            py_values,
            rtol=1e-10,
            atol=1e-10,
            err_msg=f"Pyfixest coefficients for sample {sample}",
        )
        np.testing.assert_allclose(
            get_r_coef_values(fit_r),
            r_values,
            rtol=1e-10,
            atol=1e-10,
            err_msg=f"R fixest coefficients for sample {sample}",
        )
        sample_data = data if sample is None else data.loc[data["grp"] == sample]
        newdata = sample_data.drop_duplicates(subset="fc")
        np.testing.assert_allclose(
            fit_py.predict(newdata=newdata),
            np.asarray(stats.predict(fit_r, newdata=newdata)),
            rtol=1e-10,
            atol=1e-10,
            err_msg=f"Split predictions must match R fixest for sample {sample}",
        )


@pytest.mark.against_r_core
@pytest.mark.parametrize("split_arg", ["split", "fsplit"])
def test_split_reference_validity(df_split_levels, split_arg):
    """Unlike fixest 0.14.0, references must exist in every split sample."""
    data = df_split_levels
    fml = "Y ~ i(fc, ref='apple')"
    r_models = fixest.feols(ro.Formula(fml), data, **{split_arg: ro.Formula("~grp")})
    # R accepts apple despite its absence from g2, for both split options.
    assert len(r_models) == (3 if split_arg == "fsplit" else 2)
    with pytest.raises(ValueError, match=r"apple.*not among the provided levels"):
        feols(fml, data=data, **{split_arg: "grp"})


@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ i(f_str, X1) + i(f_str, var2=X1)",
        "Y ~ i(f_str, X1) + i(f_str, I(X1 ** 2))",
    ],
)
def test_duplicate_column_names_raise(df_test, fml):
    """Equally named columns would overwrite each other in the model matrix."""
    with pytest.raises(FormulaSyntaxError, match="duplicate column names"):
        feols(fml, df_test)


# =============================================================================
# Null Value Handling Tests
# =============================================================================


@pytest.fixture(scope="module")
def df_with_nulls() -> pd.DataFrame:
    """Create test data with null values in various positions."""
    np.random.seed(42)
    n = 100

    df = pd.DataFrame(
        {
            "Y": np.random.randn(n),
            "X1": np.random.randn(n),
            "X2": np.random.randn(n),
            "f_str": np.random.choice(["A", "B", "C"], n),
            "f_int": np.random.choice([1, 2, 3], n),
            "fe": np.random.choice(range(5), n),
        }
    )

    # Introduce nulls in different variables at different positions
    df.loc[[5, 15, 25, 35, 45], "Y"] = np.nan  # Nulls in dependent variable
    df.loc[[10, 20, 30], "X1"] = np.nan  # Nulls in continuous variable
    df.loc[[12, 22, 32], "f_str"] = np.nan  # Nulls in factor variable
    df.loc[[14, 24], "X2"] = np.nan  # Nulls in another continuous variable

    return df


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ i(f_str)",  # Simple i() with nulls in Y and f_str
        "Y ~ i(f_str, X1)",  # i() with continuous, nulls in Y, f_str, X1
        "Y ~ i(f_str) + X2",  # i() with covariate, nulls in multiple vars
        "Y ~ i(f_int)",  # i() with integer factor
        "Y ~ i(f_int, X1)",  # i() with integer factor and continuous
    ],
)
def test_null_handling(df_with_nulls, fml):
    """Test that null values are handled consistently between pyfixest and fixest."""
    py_names, py_values, r_names, r_values = compare_with_r(fml, df_with_nulls)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
@pytest.mark.parametrize(
    "fml",
    [
        "Y ~ i(f_str) | fe",  # With fixed effects
        "Y ~ i(f_str, X1) | fe",  # i() with continuous and FE
        "Y ~ i(f_str) + X2 | fe",  # i() with covariate and FE
    ],
)
def test_null_handling_with_fe(df_with_nulls, fml):
    """Test null handling with fixed effects."""
    py_names, py_values, r_names, r_values = compare_with_r(fml, df_with_nulls)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
def test_null_handling_with_ref(df_with_nulls):
    """Test null handling with explicit reference level."""
    fml = "Y ~ i(f_str, ref='A')"
    py_names, py_values, r_names, r_values = compare_with_r(fml, df_with_nulls)
    assert_models_match(py_names, py_values, r_names, r_values)


@pytest.mark.against_r_core
def test_null_handling_nobs(df_with_nulls):
    """Test that number of observations matches after null removal."""
    fml = "Y ~ i(f_str, X1) + X2"

    fit_py = feols(fml, df_with_nulls)
    fit_r = fixest.feols(ro.Formula(fml), df_with_nulls)

    # Extract number of observations from R
    ro.globalenv["fit_tmp"] = fit_r
    r_nobs = int(ro.r("fit_tmp$nobs")[0])
    ro.r("rm(fit_tmp)")

    # Compare number of observations
    assert r_nobs == fit_py.sample_info.n_obs, (
        f"Number of observations mismatch: py={fit_py.sample_info.n_obs}, r={r_nobs}"
    )
