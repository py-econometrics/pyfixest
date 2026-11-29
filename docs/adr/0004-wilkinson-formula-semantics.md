# Wilkinson conventions win for formula semantics

Where the Wilkinson-formula conventions, as Formulaic defines them, differ
from `fixest`'s formula rules, pyfixest follows the Wilkinson conventions,
even though `fixest` is otherwise the behavioral reference. Matching `fixest`
would need custom scoping rules inside the formula engine, and pyfixest
formulas would then mean something different from the same formula in other
Formulaic-based Python packages. The decision holds whichever engine parses
the formula.

## Consequences

- To prevent an R habit from silently fitting a different model, `^` in
  Python expressions such as `I(x^2)` raises `FormulaSyntaxError` because
  Python reads it as bitwise XOR.
- Each such difference that changes the fitted model or its parameterization
  is still a ledger entry in
  [fixest-compatibility.md](../developer/fixest-compatibility.md) that cites this
  decision: covariate powers, `i(a)*X` slopes, implicit `i()` references
  without an intercept, and term deduplication of redundant endogenous
  variables. A difference only in labels, such as the variable order in
  interaction coefficient names, needs no entry.
- Where a difference changes the fitted model rather than its
  parameterization, the user guide explains it.
- Python expressions such as `I(...)`, `{...}`, and function calls keep
  Python's meaning. R spellings that already raise an error, such as
  `as.factor(x)`, keep their existing error.
