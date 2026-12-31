# Wilkinson conventions win for formula semantics

Where the Wilkinson-formula conventions differ from `fixest`'s formula rules,
pyfixest follows the Wilkinson conventions, even though `fixest` is otherwise the
behavioral reference. `formulars`, the formula engine, defines them. Matching
`fixest` would need custom scoping rules inside the engine, and pyfixest formulas
would then mean something different from the same formula in other Python
packages, such as Formulaic and patsy.

## Consequences

- Each such difference that changes the fitted model or its parameterization
  is still a ledger entry in
  [fixest-compatibility.md](../developer/fixest-compatibility.md) that cites this
  decision: covariate powers, slopes next to an interaction with a factor, and
  implicit `i()` references without an intercept. A difference only in labels, such as the variable order in
  interaction coefficient names, needs no entry.
- Where a difference changes the fitted model rather than its
  parameterization, the user guide explains it.
- pyfixest intervenes only where an R habit would silently fit a different
  model.
- Inside `I(...)` and `{...}`, operators are arithmetic, so `I(x**2)` is a square.
- pyfixest does not add functions or spellings to the engine. A formula that it
  rejects raises an error, and pyfixest adds what to write instead.
