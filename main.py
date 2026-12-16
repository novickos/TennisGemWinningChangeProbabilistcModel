from markov_chain import game_win_prob
from data_processing import load_points, count_serves
from bayesian_model import fit_prior
from visualization import plot_priors

if __name__ == '__main__':
    print("Sprawdzam czy działa wczytywanie")
    df = load_points("data/charting-w-points-2020s.csv", "data/charting-w-matches.csv")
    print(df.head(10).to_string())


    print('Sprawdzam czy działa łańcuch')
    print(game_win_prob(0.5))
    print(game_win_prob(0.0))
    print(game_win_prob(1.0))
    print(game_win_prob(0.65))

    counts = count_serves(df)
    priors = {}
    for par in ["q1", "r1", "q2", "r2"]:
        priors[par] = fit_prior(counts[par + "_k"], counts[par + "_n"])
        print(par, priors[par])

    plot_priors(counts, priors)