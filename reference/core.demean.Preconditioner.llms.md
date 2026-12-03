# Preconditioner

Access as `pf.Preconditioner` after `import pyfixest as pf`.

A pre-built preconditioner; pass it back to skip the factorisation.

## Attributes

| Name | Description |
|----|----|
| [instance.build_duration_seconds](#pyfixest.core.demean.Preconditioner.build_duration_seconds) | Time in seconds spent building this preconditioner. |
| [instance.config](#pyfixest.core.demean.Preconditioner.config) | Complete normalized configuration used to build this preconditioner. |
| [instance.ncols](#pyfixest.core.demean.Preconditioner.ncols) | Number of columns (DOFs). |
| [instance.nrows](#pyfixest.core.demean.Preconditioner.nrows) | Number of rows (DOFs). |

### instance.build_duration_seconds

Access as `instance.build_duration_seconds`.

`build_duration_seconds`

Time in seconds spent building this preconditioner.

### instance.config

Access as `instance.config`.

`config`

Complete normalized configuration used to build this preconditioner.

### instance.ncols

Access as `instance.ncols`.

`ncols`

Number of columns (DOFs).

### instance.nrows

Access as `instance.nrows`.

`nrows`

Number of rows (DOFs).

## Methods

| Method | Purpose |
|----|----|
| [Preconditioner.apply()](#pyfixest.core.demean.Preconditioner.apply) | Apply the preconditioner: `y = M⁻¹ x`. |

### Preconditioner.apply()

Access as `Preconditioner.apply(...)`.

``` python
Preconditioner.apply(x)
```

Apply the preconditioner: `y = M⁻¹ x`.
