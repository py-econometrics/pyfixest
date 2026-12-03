# fit.etable()

Access as `fit.etable(...)`.

``` python
fit.etable(**kwargs)
```

Create a regression table.

## Parameters

| Name | Type | Description | Default |
|----|----|----|----|
| \*\*kwargs |  | Keyword arguments forwarded to `pf.etable()` with this fit as `models`. | `{}` |

## Returns

| Name | Type | Description |
|----|----|----|
|  | pandas.DataFrame, GT, Document, str, or None | Output selected by `type`: Great Tables object, `DataFrame`, document, or text (Markdown prints and returns `None`). See [pf.etable()](../reference/report.etable.llms.md) for output formats and options. |

## See Also

[pf.etable()](../reference/report.etable.llms.md).
