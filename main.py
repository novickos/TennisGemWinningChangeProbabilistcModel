from markov_chain import game_win_prob
from data_processing import load_points, count_serves
from bayesian_model import fit_prior, update
from visualization import plot_priors, plot_prior_posterior, plot_game_prob, plot_match, plot_single_game, plot_interval
from monte_carlo import simulate_game_prob, summarize
from match_analysis import track_match, track_interval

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

    player = "Aliona Falei"
    posteriors = {}
    for par in ["q1", "r1", "q2", "r2"]:
        posteriors[par] = update(priors[par], counts.loc[player, par + "_k"], counts.loc[player, par + "_n"])
        print(par, posteriors[par])

    plot_prior_posterior(counts, priors, posteriors, player)


#wybrane stany do wykresu
    states = {"0:0": (0, 0), "40:15": (3, 1), "15:40": (1, 3), "40:40": (3, 3)}
    results = {}
    for state, (a, b) in states.items():
        results[state] = simulate_game_prob(posteriors, a, b)
        mean, low, high = summarize(results[state])
        print(f"{state}: {mean:.3f} [{low:.3f}; {high:.3f}]")

    plot_game_prob(results, player)

    match_id = "20261128-W-ITF_Trnava-SF-Aliona_Falei-Suzan_Lamens"

    # start: prior + tylko wcześniejsze mecze zawodniczki
    earlier = df[(df["server"] == player) & (df["match_id"].str[:8] < match_id[:8])]
    earlier_counts = count_serves(earlier)
    start = {}
    for par in ["q1", "r1", "q2", "r2"]:
        start[par] = update(priors[par], earlier_counts.loc[player, par + "_k"], earlier_counts.loc[player, par + "_n"])

    history, final = track_match(df, match_id, player, start)
    print(history[["game", "score", "server_won", "before", "after", "change", "p"]].round(3).to_string())
    plot_match(history, player)
    plot_single_game(history, 13, player)

    sizes = [0, 10, 30, 100, 300, 1000, 3000, 10000]
    result = track_interval(df, "Iga Swiatek", priors, sizes)
    print(result.round(3).to_string())
    plot_interval(result, "Iga Swiatek")
