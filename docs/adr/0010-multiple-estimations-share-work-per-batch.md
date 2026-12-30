# Multiple estimations share work per batch

The models of a batch have the same estimation sample, fixed effects and
weights. Work that depends only on those is done once per batch, and each model
takes the part it needs.

Each model agrees with an independent fit that learns its formula state from the
same rows and applies the same estimation rules: the same observations and
retained regressors, and coefficients and standard errors to a relative tolerance
of `1e-8`. We do not promise bitwise equality, because a column demeaned together
with others can differ in its last bits, and a GLM can start from the
preconditioner of another model of its batch.

The tolerance does not hold for a quantile process, which shares no work through
a batch. Its quantiles are solved from their neighbours: `"cfm1"` agrees with the
independent fits to the tolerance of its solver, and `"cfm2"` replaces the solve
by one Newton step, which only approximates them.

The independent fit starts from the rows of the model's sample split, not from
the rows of its batch. A formula learns state, such as the mean and scale of
`scale(x)`, from rows that are dropped later, so a fit on the batch's rows alone
can give other coefficients.

## Consequences

- The runner demeans the columns of all OLS or IV models of a batch in one call,
  before it fits the first one. Every model selects its columns from the result.
  A single fit is a batch of one model and takes the same path.
- A GLM demeans in every iteration, because its working weights change. The GLMs
  of a batch share only a `PreconditionerCache`. If the separation check drops
  rows from one of them, it shares the preconditioner only with models that drop
  the same rows.
- No demeaned column is shared between batches or between calls. A refit of a
  fitted model on the same rows starts from the preconditioner of its fit. The
  first stage of an IV fit does not: it demeans the instruments again and repeats
  their rank check, so it starts as the batch did, which keeps its columns closer
  to those of the second stage. The separation check demeans with weights of its
  own and uses a private `PreconditionerCache`.
- Models share a numerical result, such as a demeaned column, only for columns
  that have the same id in the batch. Equal terms and names do not imply
  equal values: a contrast can be encoded on other levels, and a function can
  return other values on each call.
- The data is copied once per call, not once per model. Fits that drop no rows
  share its memory, so writing into the data of a fit is not supported. From
  pandas 3 on, a change through pandas does not reach the other fits, because
  pandas then copies the column. Under pandas 2, an in-place change such as
  `.loc` does, as does a write into the raw array of a column under any version.
- A test that compares a multiple estimation with single fits uses the tolerance
  or a tighter one and states the rows it expects; taking them from the fit under
  test could hide a wrong sample. Refactors that should move no number are still
  compared bitwise with their base.
