# The `formulars` engine defines formula semantics

A pyfixest formula means what the
[`formulars`](https://github.com/py-econometrics/formulars) engine makes of it, also
where `fixest` or earlier pyfixest versions, which used Formulaic, read it
differently. This replaces
[ADR 0004](0004-wilkinson-formula-semantics.md), which took Formulaic as the
reference. We considered keeping Formulaic's reading through a translation layer
in pyfixest. That would be a second parser, to be checked against every release
of the engine.

## Consequences

- A difference from `fixest` that changes the fitted model or its
  parameterization is an entry in the
  [compatibility ledger](../developer/fixest-compatibility.md). A difference from
  earlier pyfixest versions goes into the
  [migration page](../how-to/migrate-formulas.qmd) and the changelog.
- Syntax that the engine does not read raises the engine's error. The migration
  page names a rewrite with the same fit. We ask for a change in the engine only
  if no rewrite exists or the break would hit many users.
- No difference changes estimates, standard errors or the rows used without an
  error, unless a maintainer accepted it and the changelog names it.
- `i()` is shorthand for `C()`, with one exception: `ref` in `i()` means `omit`,
  so the level is always left out, as in `fixest`. `ref` in `C()` only picks the
  level that goes if one has to.
- Coefficients and models have the engine's names. pyfixest only calls the
  constant `Intercept`.
