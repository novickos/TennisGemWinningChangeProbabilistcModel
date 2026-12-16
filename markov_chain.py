from functools import lru_cache
# twoja stara

def game_win_prob(p, a=0, b=0):
    result = 0
    q = 1- p            #probability of losing a point
    deuce = p * p / (p * p + q * q)         #prob of winning with deuce

    @lru_cache(None)
    def f(a, b):
        if a>=4 and a-b>=2:
            return 1.0              #game won
        if b>=4 and b-a>=2:
            return 0.0              #game lost, bc returner won
        if a>=3 and b>=3:           #deuce handling
            d=a-b
            if d==0: return deuce
            if d==1:
                return p+q*deuce
            return p*deuce
        return p*f(a+1,b) + q*f(a,b+1)
    return f(a,b)

