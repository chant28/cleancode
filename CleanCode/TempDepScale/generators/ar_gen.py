
import numpy as np


def create_windows(data, lookback=50):
    X, y = [], []

    for series in data:
        for i in range(len(series) - lookback):
            X.append(series[i:i + lookback])
            y.append(series[i + lookback])

    X = np.array(X, dtype=np.float32)[..., np.newaxis]
    y = np.array(y, dtype=np.float32).reshape(-1, 1)

    return X, y


def generate_ar_data(
    n_series=100,
    series_length=1000,
    coefficients=(0.8,),
    noise_std=1.0,
    burn_in=500,
    seed=None,
    stationary_variance=None,
):

    rng = np.random.default_rng(seed)

    phi = np.asarray(coefficients, dtype=float)
    p = len(phi)

    if p < 1:
        raise ValueError("At least one AR coefficient is required.")

    if n_series < 1 or series_length < 1:
        raise ValueError("n_series and series_length must be positive.")

    if burn_in < 0:
        raise ValueError("burn_in cannot be negative.")

    if noise_std <= 0:
        raise ValueError("noise_std must be positive.")

    # check stationarity using the AR characteristic polynomial
    roots = np.roots(np.r_[-phi[::-1], 1])

    if np.any(np.abs(roots) <= 1):
        raise ValueError("The AR process is not stationary.")

    if stationary_variance is not None:
        if p != 1:
            raise ValueError(
                "stationary_variance is currently supported only for AR(1)."
            )

        if stationary_variance <= 0:
            raise ValueError("stationary_variance must be positive.")

        innovation_std = np.sqrt(
            stationary_variance * (1 - phi[0] ** 2)
        )
    else:
        innovation_std = noise_std

    total_length = series_length + burn_in

    innovations = rng.normal(
        loc=0,
        scale=innovation_std,
        size=(n_series, total_length)
    )

    data = np.zeros((n_series, total_length))

    for t in range(p, total_length):
        for j in range(p):
            data[:, t] += phi[j] * data[:, t - j - 1]

        data[:, t] += innovations[:, t]

    data = data[:, burn_in:]

    return data


if __name__ == "__main__":

    data = generate_ar_data(
        n_series=100,
        series_length=1000,
        coefficients=(0.8,),
        noise_std=1.0,
        burn_in=500,
        seed=42
    )

    print("Dataset shape:", data.shape)
    print("Empirical mean:", data.mean())
    print("Empirical variance:", data.var())

    np.save("ar_dataset.npy", data)
