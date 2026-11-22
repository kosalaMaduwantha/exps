# raw_labels code review

Source: notebooks/08_gold_lstm_21_day_feature_selection.ipynb

```python
def raw_labels(origins, cutoff):
    prices = panel.y.to_numpy(dtype=float)
    targets = origins[:, None] + LEADS[None, :]
    valid = (targets <= cutoff) & np.isfinite(prices[targets])
    labels = np.log(prices[targets] / prices[origins, None])
    return np.where(valid, labels, np.nan), valid
```

## Line-by-line explanation

### Function definition

`def raw_labels(origins, cutoff):` accepts a one-dimensional NumPy array of integer row positions where forecasts start, and an inclusive last permitted target row. The cutoff prevents future labels beyond the intended training or evaluation boundary from being used. The function also depends on the external variables `panel`, `LEADS`, and `np`.

### Extract prices

`prices = panel.y.to_numpy(dtype=float)` converts the gold-price column into a floating-point NumPy array. This enables positional indexing and vectorized arithmetic; missing prices can be represented by NaN.

### Find target rows

`targets = origins[:, None] + LEADS[None, :]` adds each lead to each origin. The added axes give shapes `(n_origins, 1)` and `(1, 21)`, allowing NumPy broadcasting to produce a matrix of shape `(n_origins, 21)`.

For example, origins `[10, 20]` and leads `[1, 2, 3]` give `[[11, 12, 13], [21, 22, 23]]`. The notebook uses leads 1 through 21.

### Identify usable targets

`valid = (targets <= cutoff) & np.isfinite(prices[targets])` produces a Boolean matrix. A target is valid if it is at or before the cutoff and its price is finite. `np.isfinite` excludes NaN and infinities. Downstream code can use the mask to exclude unavailable targets.

All target prices are indexed before the mask is applied. Every target index must therefore already be in bounds, even when it is beyond the cutoff.

### Calculate returns

`labels = np.log(prices[targets] / prices[origins, None])` calculates the natural log of the target price divided by the origin price. The origin prices broadcast across the 21 leads. Each return is cumulative from the origin, not from the previous target row.

For an origin price of 100 and target price of 110, the return is `log(110 / 100)`, approximately 0.0953. For a target price of 90, it is approximately -0.1054.

The calculation runs before masking. Missing, zero, or negative prices can produce invalid values or warnings. The mask tests target prices for finiteness but does not check origin prices or require either price to be positive.

### Return labels and mask

`return np.where(valid, labels, np.nan), valid` returns two aligned arrays of shape `(n_origins, 21)`. The first contains the returns, with NaN for invalid targets. The second contains the Boolean mask so callers can select usable labels.

## Worked example

Suppose row 10 has price 100, row 11 has price 110, row 12 has price 105, and row 13 has a missing price. With `origins = np.array([10])` and `cutoff = 12`:

| Lead | Target row | Label | Valid | Reason |
| --- | --- | --- | --- | --- |
| 1 | 11 | log(110 / 100), about 0.0953 | True | Observed and within cutoff |
| 2 | 12 | log(105 / 100), about 0.0488 | True | Observed and at cutoff |
| 3 | 13 | NaN | False | Beyond cutoff and missing |

The actual output has 21 columns. If the cutoff were 13, lead 3 would still be invalid because its target price is missing.

## Refactoring considerations

- Preserve positional row semantics, the inclusive cutoff, and the alignment between labels and mask.
- Targets are currently indexed and calculated before masking; masking earlier can avoid unnecessary invalid calculations but changes execution behavior.
- Decide how to handle out-of-range targets, missing or nonpositive origin prices, and nonpositive target prices. Additional checks may change the current contract or mask.
- Passing prices and leads as parameters would make hidden dependencies explicit and simplify independent testing.
