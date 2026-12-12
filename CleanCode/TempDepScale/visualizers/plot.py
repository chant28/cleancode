import matplotlib.pyplot as plt


def plot_series(data, indices=None):

    if indices is None:
        indices = range(min(3, len(data)))

    fig, axes = plt.subplots(
        len(indices), 1,
        figsize=(12, 3 * len(indices))
    )

    if len(indices) == 1:
        axes = [axes]

    for ax, idx in zip(axes, indices):
        ax.plot(data[idx])
        ax.set_title(f"Series {idx}")
        ax.set_xlabel("Time")
        ax.set_ylabel("Value")

    plt.tight_layout()
    plt.show()