# Continuous OU generator (sample at any time t)
import numpy as np


def generate_ou_data(
    duration=100.0,
    base_dt=0.001,
    theta=0.5,
    sigma=1.0,
    initial_value=None,
    seed=None,
):

    if duration <= 0:
        raise ValueError("duration must be positive.")

    if base_dt <= 0:
        raise ValueError("base_dt must be positive.")

    if theta <= 0:
        raise ValueError("theta must be positive.")

    if sigma <= 0:
        raise ValueError("sigma must be positive.")

    n_steps_float = duration / base_dt
    n_steps = round(n_steps_float)

    if not np.isclose(n_steps_float, n_steps):
        raise ValueError(
            "duration must be an integer multiple of base_dt."
        )

    rng = np.random.default_rng(seed)

    # Exact OU transition parameters
    decay = np.exp(-theta * base_dt)

    transition_std = np.sqrt(
        (sigma**2 / (2 * theta))
        * (1 - np.exp(-2 * theta * base_dt))
    )

    # Initialize from the stationary distribution
    stationary_std = sigma / np.sqrt(2 * theta)

    data = np.empty(n_steps + 1, dtype=np.float64)

    if initial_value is None:
        data[0] = rng.normal(0.0, stationary_std)
    else:
        data[0] = float(initial_value)

    # Generate one shared realization
    innovations = rng.normal(
        loc=0.0,
        scale=transition_std,
        size=n_steps,
    )

    for i in range(n_steps):
        data[i + 1] = (
            decay * data[i] + innovations[i]
        )

    times = np.arange(n_steps + 1) * base_dt

    return times, data
