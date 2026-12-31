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


def plot_prior_posterior(counts, priors, posteriors, player, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, par in zip(axes.flat, ["q1", "r1", "q2", "r2"]):
        k = counts.loc[player, par + "_k"]
        n = counts.loc[player, par + "_n"]
        prior, post = priors[par], posteriors[par]

        # zakres osi x obejmujący oba rozkłady
        lo = min(beta.ppf(0.001, *prior), beta.ppf(0.001, *post))
        hi = max(beta.ppf(0.999, *prior), beta.ppf(0.999, *post))
        x = np.linspace(lo, hi, 500)

        ax.plot(x, beta.pdf(x, *prior), color="tab:red", label=f"prior Beta({prior[0]:.1f}; {prior[1]:.1f})")
        ax.plot(x, beta.pdf(x, *post), color="tab:blue", label=f"posterior Beta({post[0]:.1f}; {post[1]:.1f})")
        if n > 0:
            ax.axvline(k / n, color="gray", linestyle="--", label=f"dane: {k}/{n} = {k / n:.3f}")
        ax.set_title(PARAM_TITLES[par])
        ax.set_xlabel("wartość parametru")
        ax.set_ylabel("gęstość")
        ax.legend(fontsize=8)
    fig.suptitle(f"Prior i posterior parametrów serwisu: {player}")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()

def plot_game_prob(results, player, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (state, samples) in zip(axes.flat, results.items()):
        mean = samples.mean()
        low, high = np.percentile(samples, [2.5, 97.5])
        ax.hist(samples, bins=50, density=True, alpha=0.5)
        ax.axvline(mean, color="tab:red", label=f"średnia = {mean:.3f}")
        ax.axvline(low, color="gray", linestyle="--", label=f"przedział 95%: [{low:.3f}; {high:.3f}]")
        ax.axvline(high, color="gray", linestyle="--")
        ax.set_title(f"stan {state}")
        ax.set_xlabel("szansa wygrania gema")
        ax.set_ylabel("gęstość")
        ax.legend(fontsize=8)
    fig.suptitle(f"Szansa wygrania gema przy własnym serwisie: {player}")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()

def plot_match(history, player, save_path=None):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for _, game in history.groupby("game"):
        won = game["after"].iloc[-1] == 1
        ax1.axvspan(game.index[0] - 0.5, game.index[-1] + 0.5, alpha=0.12,
                    color="tab:green" if won else "tab:red")
        ax1.plot(game.index, game["before"], marker="o", markersize=3, color="tab:blue")
        ax1.vlines(game.index, game["low"], game["high"], color="tab:blue", alpha=0.4)
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("szansa wygrania gema")
    ax1.set_title("Szansa przed każdym punktem (tło: zielone - gem wygrany, czerwone - przegrany)")

    ax2.plot(history.index, history["p"], color="tab:blue", label="średnia")
    ax2.fill_between(history.index, history["p_low"], history["p_high"], alpha=0.2, label="przedział 95%")
    ax2.set_xlabel("kolejny punkt serwisowy w meczu")
    ax2.set_ylabel("p")
    ax2.set_title("Prawdopodobieństwo wygrania punktu przy serwisie po aktualizacji")
    ax2.legend(fontsize=8)

    fig.suptitle(f"Aktualizacja punkt po punkcie: {player}")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()

def plot_single_game(history, game_number, player, save_path=None):
    game = history[history["game"] == game_number]
    x = range(len(game) + 1)
    values = list(game["before"]) + [game["after"].iloc[-1]]
    labels = list(game["score"].str.replace("-", ":")) + ["koniec"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, values, marker="o", color="tab:blue")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("stan gema (serwująca : returnująca)")
    ax.set_ylabel("szansa wygrania gema")
    ax.set_title(f"Zmiana szansy wygrania gema: {player}, gem {game_number}")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()

def plot_interval(result, player, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = [("p", "szansa wygrania punktu przy serwisie"), ("g", "szansa wygrania gema od stanu 0:0")]
    for ax, (col, title) in zip(axes, panels):
        ax.plot(result["n"], result[col], marker="o", markersize=4, color="tab:blue", label="średnia")
        ax.fill_between(result["n"], result[col + "_low"], result[col + "_high"], alpha=0.2, label="przedział 95%")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xticks([0, 10, 100, 1000, 10000])
        ax.set_xticklabels(["0", "10", "100", "1000", "10000"])
        ax.set_xlabel("liczba punktów serwisowych (skala logarytmiczna)")
        ax.set_ylabel(title)
        ax.legend(fontsize=8)
    fig.suptitle(f"Zwężanie się przedziału wraz z liczbą obserwacji: {player}")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    plt.show()