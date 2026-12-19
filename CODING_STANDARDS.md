# pyfixest coding standards

The rules a reviewer checks on every diff. Decisions and their reasons are
ADRs in [`docs/adr/`](docs/adr/); differences from `fixest`
are in the [compatibility ledger](docs/developer/fixest-compatibility.md).
Rules that ruff or ty enforce are not repeated here.

## Design

- Follow the nearest implementation. Estimator-specific work lives in its own
  modules, model methods orchestrate, and numerical work lives in standalone
  functions. Put measured, non-vectorizable hot loops in Rust; use NumPy where
  it is clear and sufficient.
- Prefer code a maintainer can follow from inputs to results. An abstraction
  earns its place by clarifying an operation, owning an invariant, or serving
  real callers, not by adding a layer to pass through. Before removing a short
  method, check its callers and subclass overrides: it may be a dispatch
  boundary.
- Keep one authoritative representation of each value: no parallel access
  paths, and no copies without an ownership reason.
- When a function needs several values that one frozen state object owns,
  such as `ObservationWeights`, pass that object. Two parameters or fields
  that must agree are a finding.
- Declare a parameter or field optional when some callers have no value for
  it. A placeholder passed only to satisfy a signature, such as an empty
  array, is a finding.
- Model methods validate, unpack state, call numerical functions with keyword
  arguments, and store or return results. Numerical functions take arrays and
  return small typed results with documented shapes. Splitting a solver loop
  must not obscure the math or harm compilation.
- Constructors assemble configuration and child objects; they do not estimate.
  `FixestMulti` is a container and does no numerical work.

## Results and numerical boundaries

- Define and test a new estimator's or inference feature's behavior under
  `aweights`, `fweights`, fixed effects, IV, multiple estimation, retention,
  and the relevant backends. For an existing feature, revisit only the paths
  the change affects.
- Check capabilities before reading estimation state. An unsupported
  combination raises `NotImplementedError` naming it; a supported operation
  whose state was removed raises a retention error.
- Never reinterpret GLM working arrays or quantile output as linear-model
  state. Reject a refit path that cannot replay the original estimation.
- `vcov()` is the only operation that updates a fitted model in place. Any
  other operation that cannot rebuild a complete fitted model returns its value.
- Never apply a weight twice because its first application is hidden in
  another component.

## Names

- Public names, docstrings, errors, and docs use [glossary](GLOSSARY.md)
  terms. A term the glossary lists under _Avoid_ is a finding. So is a
  glossary term reused for a different concept, internal names included.
- Names expose mathematical meaning, numerical scale, and ordering. Code has
  two array scales the glossary does not cover: formula data (filtered,
  formula-materialized values) and solver data (local arrays transformed for
  a solve, such as `design_sqrt_weighted`).
- Use econometric names such as `scores`, `meat`, `bread`, `u_hat`, and
  `clustid` where they match the quantity; no aliases for the same quantity.
- A name, local variables included, says what it holds at the line that uses
  it, without its definition or a comment. Name a mapping `<value>_by_<key>`
  (`batch_by_model_position`), an integer locator after what it locates
  (`spec_index`), and a collection or count after its elements
  (`new_column_indices`, `n_stored_columns`). A bare `index`, `position`, or
  `key` is enough only when the function has one kind of it.
- When a comment explains what a variable holds, move that meaning into the
  name and delete the comment.

## Code

- PEP 604 unions, keyword arguments for internal calls, and
  `NDArray[np.float64]` in stubs. Shared typed option aliases live in
  `estimation/internals/literals.py`.
- Validate options at the API boundary with a `ValueError` naming the allowed
  values; raise the `pyfixest/errors/` classes for domain failures.
- Write actionable error messages. Name the failed operation or rejected
  input, explain the condition, and give a concrete check, correction, or
  supported alternative when one exists. Include relevant names, counts, or
  values where they help diagnose the failure. For internal failures, identify
  the violated invariant and preserve the underlying exception when wrapping
  it. Link directly to a maintained documentation section when it explains
  how to resolve the problem. If a public call can reach a check, write its
  message for the user: refer to the arguments they pass (`ssc(k_fixef=...)`,
  `lean`, `vcov`) rather than internal names (`fe`, "codes", "state"), and only
  blame an option or suggest a fix after reproducing it (`lean=True`, for
  instance, raises `MissingModelDataError` before most checks run). If no
  public call can reach a check, treat it as an invariant and either delete it
  or tell the user to report a pyfixest bug.
- Guard optional imports, and raise an error naming the pip extra when the
  path that needs one is used.
- Never mutate user input except through the documented `copy_data=False`
  path.
- One module per public estimation function; model module names end in `_`.

## Documentation

- Internal docstrings start with what the function does. Add shapes, units,
  ordering, ownership, or math only where the contract is not obvious. Cite
  the method's paper at its numerical implementation. No tutorials in helpers,
  no migration narration.
- Public functions, methods, and classes have NumPy docstrings with complete
  Parameters and Returns, executable `{python}` examples, root-relative `.qmd`
  links, and linked papers. New public entries need exports and quartodoc
  registration; explain how users obtain a result object.
- State a rule once, where the decision is made. Add one sentence to the
  nearest user guide only when it changes what users do.
- Describe behavior plainly. "As in fixest" belongs in tests and the ledger;
  explain a difference to users only where it affects their choices. Extend
  the nearest user guide rather than adding a vignette per change.
- Add a concise changelog entry for features, behavior or default changes, bug
  fixes, deprecations, performance changes, and new contributor tooling. Skip
  internal refactors, guidance edits, CI tweaks, and typo fixes. The changelog
  describes the difference from the last release: skip a fix to something
  that has not been released, and edit the existing entry only if the fix
  makes it wrong.
- Preserve stable public behavior or use an agreed deprecation path; a cleanup
  is not permission to break it.
