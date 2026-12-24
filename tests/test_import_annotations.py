import ast
import subprocess
import sys
import textwrap
from pathlib import Path


def test_only_the_formula_module_imports_the_engine():
    """The formula engine can be replaced in `pyfixest/estimation/formula/` alone."""
    package = Path(__file__).resolve().parents[1] / "pyfixest"
    formula_module = package / "estimation" / "formula"

    offenders = []
    for path in sorted(package.rglob("*.py")):
        if path.is_relative_to(formula_module):
            continue
        # The syntax tree also holds imports inside functions and under
        # `TYPE_CHECKING`, which importing the package would not reveal.
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            if any(
                module.split(".")[0] in ("formulars", "formulaic") for module in modules
            ):
                offenders.append(f"{path.relative_to(package.parent)}:{node.lineno}")

    assert not offenders, (
        "Import the formula engine only in pyfixest/estimation/formula/ and call a function "
        f"of that module elsewhere. Found: {offenders}"
    )


def test_stringified_dataframe_type_does_not_break_model_import():
    repo_root = Path(__file__).resolve().parents[1]
    script = textwrap.dedent(
        f"""
        import importlib
        import sys

        sys.path.insert(0, {str(repo_root)!r})

        import pyfixest.utils.dev_utils as dev_utils

        # Reproduce the older narwhals behavior reported in issue #1263, where
        # the imported typing alias behaved like a string at runtime.
        dev_utils.DataFrameType = "IntoDataFrame"

        importlib.import_module("pyfixest.estimation.models.feglm_")
        """
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=repo_root,
        check=False,
    )

    assert result.returncode == 0, result.stderr or result.stdout
