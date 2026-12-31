import pandas as pd
import numpy as np

FAULT_PATTERN = r"c*\d?\+?[nwdxgeV!]"

def load_points(points_path, matches_path):
    points = pd.read_csv(points_path, low_memory=False)
    matches = pd.read_csv(matches_path, low_memory=False)
    points = points.drop_duplicates(["match_id", "Pt"])

    matches = matches[(matches["Player 1"].astype(str).str.len() > 1) &
             (matches["Player 2"].astype(str).str.len() > 1)]
    matches = matches.drop_duplicates("match_id")
    matches = matches[["match_id", "Player 1", "Player 2"]]

    df = points.merge(matches, on="match_id", how="inner")
    df = df[df["Svr"].isin([1,2])].copy()

    df["server"] = np.where(df["Svr"] == 1, df["Player 1"], df["Player 2"])
    df["server_won"] = (df["PtWinner"] == df["Svr"]).astype(int)

    has_second = df["2nd"].notna()
    df["first_in"] = (~has_second).astype(int)

    second_fault = df["2nd"].astype("string").str.match(FAULT_PATTERN, na=False)
    df["is_double"] = second_fault
    df["second_in"] = np.where(has_second,(~second_fault).astype(float), np.nan)

    df = df.rename(columns={"Gm#": "game", "Pts": "score"})
    df["tiebreak"] = (df["Gm1"] == 6) & (df["Gm2"] == 6)

    return df[["match_id", "Pt", "game", "score", "tiebreak", "server",
               "first_in", "second_in", "is_double", "server_won"]]

def count_serves(df):
    f = pd.DataFrame({
        "server": df["server"],
        "q1_n": 1,
        "q1_k": (df["first_in"] == 1).astype(int),
        "r1_n": (df["first_in"] == 1).astype(int),
        "r1_k": ((df["first_in"] == 1) & (df["server_won"] == 1)).astype(int),
        "q2_n": df["second_in"].notna().astype(int),
        "q2_k": (df["second_in"] == 1).astype(int),
        "r2_n": (df["second_in"] == 1).astype(int),
        "r2_k": ((df["second_in"] == 1) & (df["server_won"] == 1)).astype(int),})

    return f.groupby("server").sum()
