# Replay fitted formula encodings on new data

`predict` and the DID2S covariance evaluate data through the formula that
`formulars` fitted on the estimation data. They never fit the formula again.
Fitting again learns the categorical levels, reference levels, and
transformations such as `scale(x)` from the new data, and forgets which rows the
fit dropped.

## Consequences

- A prediction row with an unseen level gets a missing prediction. It is never
  encoded as the reference level.
