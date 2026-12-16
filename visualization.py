import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta

PARAM_TITLES = {
    "q1": "q1: pierwszy serwis wpadł",
    "r1": "r1: punkt wygrany po 1. serwisie",
    "q2": "q2: drugi serwis wpadł",
    "r2": "r2: punkt wygrany po 2. serwisie",
}

def plot_prior_fit(ax, k, n, prior, title, min_n=200):
    k, n = np.asarray(k, float), np.asarray(n, float)
    rates = (k / n)[n >= min_n]
    x = np.linspace(max(rates.min() - 0.05, 0), min(rates.max() + 0.05, 1), 300)
    ax.hist(rates, bins=20, density=True, alpha=0.5, label=f"zawodnicy (n ≥ {min_n}, N={len(rates)})")
    ax.plot(x, beta.pdf(x, *prior), color="tab:red", label=f"prior Beta({prior[0]:.1f}; {prior[1]:.1f})")
    ax.set_title(title)
    ax.set_xlabel("odsetek")
    ax.set_ylabel("gęstość")
    ax.legend(fontsize=8)

def plot_priors(counts, priors, min_n=200, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, par in zip(axes.flat, ["q1", "r1", "q2", "r2"]):
        plot_prior_fit(ax, counts[par + "_k"], counts[par + "_n"], priors[par],
                       PARAM_TITLES[par], min_n)
    fig.suptitle("Rozkład parametrów serwisu a prior populacyjny")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()
