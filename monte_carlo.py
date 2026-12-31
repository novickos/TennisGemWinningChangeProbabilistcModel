import numpy as np
from markov_chain import game_win_prob


def sample_point_prob(posteriors, n_samples=10000, seed=42):
    rng = np.random.default_rng(seed)
    q1 = rng.beta(*posteriors["q1"], size=n_samples)
    r1 = rng.beta(*posteriors["r1"], size=n_samples)
    q2 = rng.beta(*posteriors["q2"], size=n_samples)
    r2 = rng.beta(*posteriors["r2"], size=n_samples)
    return q1 * r1 + (1 - q1) * q2 * r2


def simulate_game_prob(posteriors, a=0, b=0, n_samples=10000, seed=42):
    p = sample_point_prob(posteriors, n_samples, seed)
    return game_win_prob(p, a, b)


def summarize(samples):
    low, high = np.percentile(samples, [2.5, 97.5])
    return samples.mean(), low, high