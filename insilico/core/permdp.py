import numpy as np
from scipy.stats import rankdata

def exact_perm_dp(big, small):
    """EXACT permutation test on the Wilcoxon rank-sum statistic (midranks for ties).
    Enumerated by dynamic programming over subset sums -- mathematically identical to
    full enumeration of all C(N, n2) group assignments, but O(N * n2 * maxsum)."""
    a = np.asarray(big, float); b = np.asarray(small, float)
    pool = np.concatenate([a, b]); N = len(pool); n2 = len(b)
    r = rankdata(pool)
    r2 = np.rint(r * 2).astype(int)            # midranks are multiples of 0.5
    obs = int(r2[len(a):].sum())
    mu2 = n2 * (N + 1)                         # 2 * mean rank-sum
    maxs = int(r2.sum())
    dp = np.zeros((n2 + 1, maxs + 1), dtype=object)
    dp[0, 0] = 1
    for v in r2:
        for k in range(n2, 0, -1):
            dp[k, v:] += dp[k - 1, :maxs + 1 - v]
    counts = dp[n2]
    tot = int(counts.sum())
    sums = np.arange(maxs + 1)
    le = int(counts[sums <= obs].sum())
    ge = int(counts[sums >= obs].sum())
    ex = int(counts[np.abs(sums - mu2) >= abs(obs - mu2)].sum())
    return dict(n_permutations=tot, p_one_sided_lower=le / tot, p_one_sided_upper=ge / tot,
                p_two_sided=ex / tot, p_floor_two_sided=2 / tot, obs_ranksum=obs / 2)
