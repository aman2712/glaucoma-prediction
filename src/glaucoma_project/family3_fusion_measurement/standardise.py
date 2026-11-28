"""Rescale the cup-to-disc ratios within each dataset (ratio_rescaling).

Experts in different datasets draw cups of different sizes, so a ratio of 0.5 means something
different in each. Each group's ratios are rescaled with that group's own mean and spread. This
uses the photos' ratios but never their labels.
"""


def standardise_within(table, columns, group):
    """A copy where each column has mean 0 and spread 1 inside each group. Missing values stay
    missing and are left out of the mean and spread. A constant column becomes 0."""
    result = table.copy()
    for column in columns:
        within = result.groupby(group)[column]
        centred = result[column] - within.transform("mean")
        spread = within.transform(lambda values: values.std(ddof=0))
        result[column] = centred / spread.where(spread > 0, 1.0)  # a constant column is already 0 after centring
    return result
