"""
Tests for `pyfixest.estimation.formula.parse`.

The `formula` engine owns the grammar. These tests pin the contract of the
thin `Formula` wrapper: stepwise expansion into canonical model text, the
fixed-effect key, and the IV / varying-slope flags, plus a few end-to-end
checks through `feols()`.
"""

import warnings

import numpy as np
import pytest

import pyfixest as pf
from pyfixest.errors import FormulaSyntaxError
from pyfixest.estimation.formula.parse import Formula, split_top_level


@pytest.fixture(scope="module")
def test_data():
    return pf.get_data(N=500, seed=12345)


def _sources(formula: str) -> list[str]:
    return [str(step) for step in Formula.parse(formula)]


class TestStepwiseExpansion:
    @pytest.mark.parametrize(
        "formula,expected",
        [
            ("Y ~ X1", ["Y ~ 1 + X1"]),
            ("Y ~ X1 - 1", ["Y ~ X1 - 1"]),
            ("Y ~ 0", ["Y ~ -1"]),
            ("Y ~ 1", ["Y ~ 1"]),
            ("Y ~ sw(X1)", ["Y ~ 1 + X1"]),
            ("Y ~ sw(X1, X2)", ["Y ~ 1 + X1", "Y ~ 1 + X2"]),
            ("Y ~ csw(X1, X2)", ["Y ~ 1 + X1", "Y ~ 1 + X1 + X2"]),
            ("Y ~ sw0(X1, X2)", ["Y ~ 1", "Y ~ 1 + X1", "Y ~ 1 + X2"]),
            ("Y ~ csw0(X1, X2)", ["Y ~ 1", "Y ~ 1 + X1", "Y ~ 1 + X1 + X2"]),
            (
                "Y ~ mvsw(X1, X2)",
                ["Y ~ 1", "Y ~ 1 + X1", "Y ~ 1 + X2", "Y ~ 1 + X1 + X2"],
            ),
            ("Y ~ csw(X1, X2):Z1", ["Y ~ 1 + X1:Z1", "Y ~ 1 + X1:Z1 + X2:Z1"]),
            (
                "Y ~ X1 + X2 + Z1 - csw(X1, X2)",
                ["Y ~ 1 + X2 + Z1", "Y ~ 1 + Z1"],
            ),
            ("Y ~ X1 | f1", ["Y ~ X1 - 1 | f1"]),
            ("Y ~ X1 | sw0(f1)", ["Y ~ 1 + X1", "Y ~ X1 - 1 | f1"]),
            (
                "Y ~ X1 | csw(f1, f2):f3",
                ["Y ~ X1 - 1 | f1:f3", "Y ~ X1 - 1 | f1:f3 + f2:f3"],
            ),
            (
                "Y ~ csw0(X1, X2) | f1",
                ["Y ~ -1 | f1", "Y ~ X1 - 1 | f1", "Y ~ X1 + X2 - 1 | f1"],
            ),
            ("sw(Y, Y2) ~ X1", ["Y ~ 1 + X1", "Y2 ~ 1 + X1"]),
            (
                "Y ~ X1 | sw(f1[z], f2[[z]])",
                ["Y ~ X1 - 1 | f1[z]", "Y ~ 1 + X1 | f2[[z]]"],
            ),
            # Steps that expand to the same model are deduplicated.
            ("Y ~ csw(X1, X1)", ["Y ~ 1 + X1"]),
            ("Y ~ X1 + sw0(X1, X2)", ["Y ~ 1 + X1", "Y ~ 1 + X1 + X2"]),
        ],
    )
    def test_expansion(self, formula, expected):
        assert _sources(formula) == expected

    @pytest.mark.parametrize(
        "formula,expected_count",
        [
            ("Y ~ mvsw(X1, X2, X3)", 8),
            ("Y ~ X1 | mvsw(f1, f2)", 4),
            ("Y ~ sw(X1, X2) | sw(f1, f2)", 4),
            ("Y ~ sw0(X1, X2) | sw0(f1, f2)", 9),
            ("Y ~ mvsw(X1, X2) | sw(f1, f2)", 8),
            ("sw(Y, Y2) ~ sw(X1, X2) | sw(f1, f2)", 8),
            ("sw(Y, Y2, Y3) ~ sw(X1, X2) | sw(f1, f2)", 12),
        ],
    )
    def test_parse_count(self, formula, expected_count):
        assert len(Formula.parse(formula)) == expected_count

    def test_multiline_stepwise(self):
        multiline = """
        Y ~ csw(
            X1,
            X2,
            f2
        )
        | f1
        """
        assert _sources(multiline) == [
            "Y ~ X1 - 1 | f1",
            "Y ~ X1 + X2 - 1 | f1",
            "Y ~ X1 + X2 + f2 - 1 | f1",
        ]

    def test_render_is_canonical_source(self):
        (parsed,) = Formula.parse("Y ~ X1 + [X2 ~ Z1] | f1")
        assert parsed.render() == str(parsed) == "Y ~ X1 + [X2 ~ 1 + Z1] - 1 | f1"
        assert _sources(parsed.render()) == [parsed.render()]


class TestFormulaProperties:
    @pytest.mark.parametrize(
        "formula,key,slopes,iv",
        [
            ("Y ~ X1", None, False, False),
            ("Y ~ X1 | f1", "f1", False, False),
            ("Y ~ X1 | f1 + f2", "f1 + f2", False, False),
            ("Y ~ X1 | f1:f2", "f1:f2", False, False),
            ("Y ~ X1 | f1[X2]", "f1[X2]", True, False),
            ("Y ~ X1 | f1[[X2, Z1]]", "f1[[X2, Z1]]", True, False),
            ("Y ~ X1 + [X2 ~ Z1]", None, False, True),
            ("Y ~ X1 + [X2 ~ Z1] | f1", "f1", False, True),
            # Quoted names may contain separators and brackets.
            ("Y ~ `a | b` + X1 | f1", "f1", False, False),
            ("Y ~ `a[b]` | f1", "f1", False, False),
            ("Y ~ X1 | `f[1]`", "`f[1]`", False, False),
            # List arguments are neither IV blocks nor varying slopes.
            ("Y ~ C(f1, keep=[1.0, 2.0]) | f2", "f2", False, False),
            ("Y ~ i(f1, bin={'low': [1.0, 2.0]})", None, False, False),
            (
                "Y ~ C(f1, keep=[1.0]) + [X2 ~ Z1] | f2[X1]",
                "f2[X1]",
                True,
                True,
            ),
        ],
    )
    def test_properties(self, formula, key, slopes, iv):
        (parsed,) = Formula.parse(formula)
        assert parsed.fixed_effects_key == key
        assert parsed.is_fixed_effects == (key is not None)
        assert parsed.has_varying_slopes is slopes
        assert parsed.is_instrumental_variable is iv

    def test_slope_only_fixed_effect_keeps_intercept(self):
        """`f[[z]]` has no group intercepts, so the model keeps its intercept."""
        assert _sources("Y ~ X1 | f1[[z]]") == ["Y ~ 1 + X1 | f1[[z]]"]
        assert _sources("Y ~ X1 | f1[z]") == ["Y ~ X1 - 1 | f1[z]"]


class TestSplitTopLevel:
    @pytest.mark.parametrize(
        "source,separator,expected",
        [
            ("Y ~ X1 | f1", "|", ["Y ~ X1", "f1"]),
            ("Y ~ `a | b` + X1 | f1", "|", ["Y ~ `a | b` + X1", "f1"]),
            (
                "a + C(b, keep=['x+y']) + `c+d`",
                "+",
                ["a", "C(b, keep=['x+y'])", "`c+d`"],
            ),
            ('a + C(b, omit="u+v")', "+", ["a", 'C(b, omit="u+v")']),
            ("f1 + f2[[x, z]]", "+", ["f1", "f2[[x, z]]"]),
            ("`tick``+name` + f1", "+", ["`tick``+name`", "f1"]),
            ("Y ~ X1 + [X2 ~ 1 + Z1]", "~", ["Y", "X1 + [X2 ~ 1 + Z1]"]),
        ],
    )
    def test_split(self, source, separator, expected):
        assert split_top_level(source, separator) == expected


class TestSyntaxErrors:
    @pytest.mark.parametrize(
        "formula",
        [
            "Y X1",
            "Y ~ X1 ~ X2",
            "Y ~ X1 | f1 | f2",
            # fixest-style three-part IV is not part of the grammar.
            "Y ~ X1 | f1 | X2 ~ Z1",
            # `^` fixed-effect interactions, `| 0` and `| 1` are not supported.
            "Y ~ X1 | f1^f2",
            "Y ~ X1 | 0",
            "Y ~ X1 | 1",
            # Python power operator.
            "Y ~ (X1 + X2)**2",
            "Y ~ sw((X1, X2))",
            # No space between a stepwise keyword and its parenthesis.
            "Y ~ sw (X1, X2)",
        ],
    )
    def test_invalid_formula_raises(self, formula):
        with pytest.raises(FormulaSyntaxError) as exc_info:
            Formula.parse(formula)
        assert isinstance(exc_info.value.__cause__, SyntaxError)


# =============================================================================
# End-to-end via feols()
# =============================================================================


@pytest.mark.parametrize(
    "formula,expected_n_models",
    [
        ("Y ~ X1", 1),
        ("Y ~ sw0(X1)", 2),
        ("Y ~ X1 | sw0(f1)", 2),
        ("Y ~ csw0(X1, X2):Z1", 3),
        ("Y ~ csw0(1 + X1, X2):Z1", 3),
        ("Y ~ csw(X1, X2)*Z1", 2),
        ("Y ~ f3*sw(X1, X2)", 2),
        ("Y ~ X1 | csw(f1, f2):f3", 2),
        ("sw(Y, Y2) ~ X1", 2),
        ("Y ~ X1 | sw(f1, f2)", 2),
        ("Y ~ mvsw(X1, X2, Z1)", 8),
        ("Y ~ mvsw(X1, X2) | f1", 4),
        ("Y ~ sw(X1, X2) | csw(f1, f2)", 4),
        ("Y ~ csw(X1, Z2) + [X2 ~ Z1]", 2),
    ],
)
def test_correct_number_of_models(test_data, formula: str, expected_n_models: int):
    fit = pf.feols(formula, data=test_data)
    n_models = len(fit.to_list()) if hasattr(fit, "to_list") else 1
    assert n_models == expected_n_models


@pytest.mark.parametrize(
    "formula,expected_n_models",
    [("Y ~ csw(X1, X1)", 1), ("Y ~ X1 + sw0(X1, X2)", 2)],
)
def test_duplicate_stepwise_models_are_deduplicated(
    test_data, formula: str, expected_n_models: int
):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fit = pf.feols(formula, data=test_data)
    n_models = len(fit.to_list()) if hasattr(fit, "to_list") else 1
    assert n_models == expected_n_models


def test_stepwise_call_over_several_lines_matches_single_line(test_data):
    multiline = """
    Y ~ csw(
        X1,
        X2,
        f2
    )
    | f1
    """
    fit_multiline = pf.feols(multiline, data=test_data).to_list()
    fit_single_line = pf.feols("Y ~ csw(X1, X2, f2) | f1", data=test_data).to_list()
    for multiline_fit, single_line_fit in zip(
        fit_multiline, fit_single_line, strict=True
    ):
        np.testing.assert_allclose(multiline_fit.coef(), single_line_fit.coef())


def test_interacted_fixed_effect_matches_manual_interaction(test_data):
    data = test_data.dropna(subset=["Y", "X1", "f1", "f2"]).copy()
    data["f1_f2"] = data["f1"].astype(str) + "_" + data["f2"].astype(str)

    interacted = pf.feols("Y ~ X1 | f1:f2", data=data, fixef_rm="none")
    manual = pf.feols("Y ~ X1 | f1_f2", data=data, fixef_rm="none")

    np.testing.assert_allclose(interacted.coef(), manual.coef())
    np.testing.assert_allclose(interacted.se(), manual.se())


def test_transformed_dependent_matches_precomputed_column(test_data):
    """`add(Y, Y2)` estimates the summed outcome, not two separate models."""
    data = test_data.dropna().copy()
    data["Y_sum"] = data["Y"] + data["Y2"]

    transformed = pf.feols("add(Y, Y2) ~ X1", data)
    precomputed = pf.feols("Y_sum ~ X1", data)

    np.testing.assert_allclose(
        transformed.coef().to_numpy(), precomputed.coef().to_numpy()
    )
