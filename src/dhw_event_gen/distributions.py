"""Probability distribution samplers replicating the 2013 Excel/VBA DHW Event Generator."""

import math

import numpy as np
import numpy.typing as npt


def excel_lookup_values(
    u: npt.NDArray[np.float64],
    cum_probs: npt.NDArray[np.float64],
    result_values: npt.NDArray[np.float64] | npt.NDArray[np.int64],
) -> npt.NDArray[np.float64] | npt.NDArray[np.int64]:
    """Replicate Excel's LOOKUP(u, cum_probs, result_values) vector lookup.

    Finds the largest index `i` where `cum_probs[i] <= u` for each element in `u`.

    Args:
        u: Array of uniform random numbers in [0, 1).
        cum_probs: Non-decreasing lower-bound cumulative probability vector starting at 0.
        result_values: Corresponding vector of values to return.

    Returns:
        Array of looked-up values matching the shape of `u`.
    """
    indices = np.searchsorted(cum_probs, u, side="right") - 1
    indices = np.clip(indices, 0, len(result_values) - 1)
    return result_values[indices]


def sample_box_muller_normal(
    rng: np.random.Generator,
    size: int,
    mean: float,
    std: float,
    min_val: float | None = None,
    max_val: float | None = None,
) -> npt.NDArray[np.float64]:
    """Sample from a normal distribution using the spreadsheet's Box-Muller equation.

    Implements Equation (2): Y = mean + std * sin(2 * pi * X1) * sqrt(-2 * ln(X2)),
    followed by optional lower and upper clamping.

    Args:
        rng: NumPy random Generator instance.
        size: Number of samples to draw.
        mean: Mean of the normal distribution.
        std: Standard deviation of the normal distribution.
        min_val: Optional lower clamp bound.
        max_val: Optional upper clamp bound.

    Returns:
        1D float64 array of normal random variates.
    """
    u1 = rng.random(size)
    u2 = np.clip(rng.random(size), 1e-15, 1.0)
    z = np.sin(2.0 * math.pi * u1) * np.sqrt(-2.0 * np.log(u2))
    samples: npt.NDArray[np.float64] = mean + std * z
    if min_val is not None:
        samples = np.maximum(samples, min_val)
    if max_val is not None:
        samples = np.minimum(samples, max_val)
    return samples


def sample_box_muller_lognormal(
    rng: np.random.Generator,
    size: int,
    mean: float,
    std: float,
) -> npt.NDArray[np.float64]:
    """Sample from a log-normal distribution using the spreadsheet's Box-Muller equation.

    Implements Equation (1):
        mu_ln = ln(mean^2 / sqrt(std^2 + mean^2))
        sigma_ln = sqrt(ln((std / mean)^2 + 1))
        Y = exp(mu_ln + sigma_ln * sin(2 * pi * X1) * sqrt(-2 * ln(X2)))

    Args:
        rng: NumPy random Generator instance.
        size: Number of samples to draw.
        mean: Target arithmetic mean of the log-normal distribution.
        std: Target arithmetic standard deviation of the log-normal distribution.

    Returns:
        1D float64 array of log-normal random variates.
    """
    u1 = rng.random(size)
    u2 = np.clip(rng.random(size), 1e-15, 1.0)
    mu_ln = math.log((mean**2) / math.sqrt(std**2 + mean**2))
    sigma_ln = math.sqrt(math.log((std / mean) ** 2 + 1.0))
    z = np.sin(2.0 * math.pi * u1) * np.sqrt(-2.0 * np.log(u2))
    return np.exp(mu_ln + sigma_ln * z)


def sample_shifted_exponential(
    rng: np.random.Generator,
    size: int,
    mean: float,
    shift: float = 0.05,
) -> npt.NDArray[np.float64]:
    """Sample sink event durations using the 2013 spreadsheet's shifted exponential formula.

    Replicates `'Sink Event Characteristics'!H2`:
        ABS(-(mean + shift) * LN(RAND()) - shift)

    Args:
        rng: NumPy random Generator instance.
        size: Number of samples to draw.
        mean: Target mean duration (0.619 min).
        shift: Exponential shift parameter (0.05 min).

    Returns:
        1D float64 array of positive durations in minutes.
    """
    u = np.clip(rng.random(size), 1e-15, 1.0)
    return np.abs(-(mean + shift) * np.log(u) - shift)
