import numpy as np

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
    return

def update_point(params, first_in, second_in, server_won):
    return