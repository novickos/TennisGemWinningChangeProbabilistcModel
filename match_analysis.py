import numpy as np
import pandas as pd
from bayesian_model import update_point, update
from monte_carlo import sample_point_prob, simulate_game_prob, summarize
from data_processing import count_serves

POINTS = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4}


def track_match(df, match_id, player, params):
    match = df[(df["match_id"] == match_id) & (df["server"] == player)].sort_values("Pt")
    rows = []
    for point in match.itertuples():
        new_params = update_point(params, point.first_in, point.second_in, point.server_won)

        if not point.tiebreak:
            # szansa przed punktem
            a, b = [POINTS[s] for s in point.score.split("-")]
            before, low, high = summarize(simulate_game_prob(params, a, b))

            # szansa po punkcie: nowy stan i nowe parametry
            if point.server_won == 1:
                a += 1
            else:
                b += 1
            after = np.mean(simulate_game_prob(new_params, a, b))
            p, p_low, p_high = summarize(sample_point_prob(new_params))

            rows.append({"Pt": point.Pt, "game": point.game, "score": point.score,
                         "server_won": point.server_won,
                         "before": before, "low": low, "high": high,
                         "after": after, "change": after - before,
                         "p": p, "p_low": p_low, "p_high": p_high})
        params = new_params
    return pd.DataFrame(rows), params


def track_interval(df, player, prior, sizes):
    points = df[df["server"] == player].sort_values(["match_id", "Pt"])
    rows = []
    for n in sizes:
        if n > len(points):
            break
        params = dict(prior)
        if n > 0:
            # aktualizacja na pierwszych n punktach zawodniczki
            counts = count_serves(points.head(n)).loc[player]
            for par in ["q1", "r1", "q2", "r2"]:
                params[par] = update(prior[par], counts[par + "_k"], counts[par + "_n"])

        p, p_low, p_high = summarize(sample_point_prob(params))
        g, g_low, g_high = summarize(simulate_game_prob(params))
        rows.append({"n": n, "p": p, "p_low": p_low, "p_high": p_high, "p_width": p_high - p_low,
                     "g": g, "g_low": g_low, "g_high": g_high, "g_width": g_high - g_low})
    return pd.DataFrame(rows)