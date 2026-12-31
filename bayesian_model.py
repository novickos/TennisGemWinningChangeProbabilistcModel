import numpy as np
from scipy.stats import beta

PARAMS = ["q1","r1","q2","r2"]

def fit_prior(k,n,min_n=200):
    k,n = np.asarray(k, float), np.asarray(n,float)
    mask = (n >= min_n) & (n > 0)
    k,n = k[mask], n[mask]

    rates = k/n
    m = rates.mean()

    # Beta-Binomial: Var(k/n) = v + (m(1-m) - v)/n  ->  rozwiązanie względem v
    v_obs = rates.var(ddof=1)
    h = np.mean(1/n)
    v = max((v_obs - m*(1-m)*h) / (1 - h), 1e-6)
    s = m * (1 - m) / v - 1
    return m * s, (1 - m) * s



def update(prior,k,n):
    a0,b0=prior
    return a0 + k, b0 + n - k

def update_point(params, first_in, second_in, server_won):
    new = dict(params)
    new["q1"] = update(params["q1"], first_in, 1)
    if first_in == 1:
        new["r1"] = update(params["r1"], server_won, 1)
    else:
        new["q2"] = update(params["q2"], second_in, 1)
        if second_in == 1:
            new["r2"] = update(params["r2"], server_won, 1)
    return new