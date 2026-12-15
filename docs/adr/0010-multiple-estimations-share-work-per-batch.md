# Multiple estimations share work per batch

The models of a batch have the same estimation sample, fixed effects and
weights. Work that depends only on those is done once per batch, as in `fixest`,
and each model takes the part it needs. A multiple estimation is still shorthand
for its single fits: each model agrees with the same model fitted alone on the
batch's rows to a relative tolerance of `1e-10` in coefficients and standard
errors. We do not promise bitwise equality, because a column solved or
multiplied together with others can differ in its last bits. Requiring it would
rule out shared cross products.

## Consequences

- The runner creates one `EstimationBatch` per batch and hands it to every model
  of that batch. Nothing is shared between batches or between calls. The
  separation check demeans with weights of its own and uses a private one.
- Models share a numerical result, such as a demeaned column, only for columns
  at the same position of the batch's union of columns. Equal terms and names do
  not imply equal values: a contrast can be encoded on other levels, and a
  function can return other values on each call.
- A GLM shares only the preconditioner, because its working weights change in
  every iteration. If its separation check drops rows, it shares the
  preconditioner only with models of its batch that drop the same rows.
- A test that compares a multiple estimation with single fits uses the
  tolerance. Refactors that should move no number are still compared bitwise
  with their base.
