# Multiple estimations share work per batch

The models of a batch have the same estimation sample, fixed effects and
weights. Work that depends only on those is done once per batch, as in `fixest`,
and each model takes the part it needs.

Each model agrees with an independent fit that learns its formula state from the
same rows and applies the same estimation rules: the same observations and
retained regressors, and coefficients and standard errors to a relative tolerance
of `1e-8`. We do not promise bitwise equality, because a column solved together
with others can differ in its last bits. A GLM solved with the preconditioner of
another model of its batch differs more: its standard errors were up to `7e-9`
from those of its independent fit in our checks.

The tolerance does not hold for a quantile process, which shares no work through
a batch. Its quantiles are solved from their neighbours: `"cfm1"` agrees with the
independent fits to the tolerance of its solver, and `"cfm2"` replaces the solve
by one Newton step, which only approximates them.

The independent fit starts from the rows that every formula of the call can use
within the model's sample split, not from the rows of its batch. All formulas are
fitted together on these rows, so a model also loses the rows that only another
model cannot use. `fixest` gives each model its own rows; the
[compatibility ledger](../developer/fixest-compatibility.md) records the
difference. A formula learns state, such as the mean and scale of `scale(x)`,
before singletons are dropped, so a fit on the batch's rows alone can give other
coefficients.

## Consequences

- The runner creates one `EstimationBatch` per batch and hands it to every model
  of that batch. No result is shared between batches or between calls. The
  separation check demeans with weights of its own and uses a private one.
- Models share a numerical result, such as a demeaned column, only for columns
  with the same engine name. The engine fits all formulas of a sample split
  together, so equal names mean equal values; `tests/test_formula_engine.py`
  checks this. pyfixest's own names do not identify a column, because they also
  depend on the other terms of the formula.
- A GLM shares only the preconditioner, because its working weights change in
  every iteration. If its separation check drops rows, it shares the
  preconditioner only with models of its batch that drop the same rows.
- OLS fits from batches of more than one model keep the runner's copy of the data
  instead of a copy each, unless rows are dropped. Under pandas 3 they share its
  memory. Copy-on-write keeps a write through pandas to one fit's stored data
  away from the others, but not a write in place through a raw array, such as
  `.array`. Such writes are not supported.
- A test that compares a multiple estimation with single fits uses the tolerance
  or a tighter one and states the rows it expects; taking them from the fit under
  test could hide a wrong sample. Refactors that should move no number are still
  compared bitwise with their base.
