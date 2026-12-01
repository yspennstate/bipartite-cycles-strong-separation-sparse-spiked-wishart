#!/usr/bin/env python3
"""Independent hostile audit of this paper. Standard library only; no this paper imports.

The primary moment engine integrates conditional Gaussian columns by Isserlis
pairings of delta_uv + beta*x_u*x_v. Integer symbolic coefficients are collected
BEFORE parameter substitution. A separately implemented latent-edge expansion
is compared for every overlap pattern through --max-ell (default 4).
All reported finite moments use Fraction, including enormous matrix dimensions.
The log-log input is explicitly a rational approximation, not an exact logarithm.
Run: python3 independent_audit.py > independent_audit.txt
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

SLUG = 'independent_audit_bipartite_cycles'


def ff(n, s):
    return 0 if s > n else math.prod(n-j for j in range(s))


def overlap_words(L):
    # An unmatched second-cycle position receives its own fresh label.
    for word in product(range(-1, L), repeat=L):
        old = [v for v in word if v >= 0]
        if len(old) == len(set(old)):
            yield tuple(L+j if v < 0 else v for j, v in enumerate(word)), len(old)


def cycle(rows, cols):
    return tuple(e for j in range(len(rows))
                 for e in ((rows[j], cols[j]), (rows[(j+1) % len(rows)], cols[j])))


@lru_cache(None)
def matchings(v):
    if not v:
        return ((),)
    ans = []
    for j in range(1, len(v)):
        for rest in matchings(v[1:j] + v[j+1:]):
            ans.append(((v[0], v[j]),) + rest)
    return tuple(ans)


def wick_symbolic(edge_multiset):
    """Return coefficients keyed by (beta power, positive rows, fourth rows)."""
    bycol = defaultdict(list)
    rowlabels = sorted({i for i, _ in edge_multiset})
    index = {i: j for j, i in enumerate(rowlabels)}
    for i, j in edge_multiset:
        bycol[j].append(index[i])
    z = (0,) * len(rowlabels)
    terms = Counter({(0, z): 1})
    for col in sorted(bycol):
        local = Counter()
        for pairing in matchings(tuple(bycol[col])):
            # Every covariance has a rank-one summand; the identity summand
            # is available exactly when its two row labels agree.
            choices = [((0, 1) if a == b else (1,)) for a, b in pairing]
            for flags in product(*choices):
                powers = [0] * len(rowlabels)
                for flag, (a, b) in zip(flags, pairing):
                    if flag:
                        powers[a] += 1
                        powers[b] += 1
                local[(sum(flags), tuple(powers))] += 1
        new = Counter()
        for (t, p), v in terms.items():
            for (s, q), w in local.items():
                new[(t+s, tuple(a+b for a, b in zip(p, q)))] += v*w
        terms = new
    ans = Counter()
    for (t, powers), mult in terms.items():
        if any(v % 2 for v in powers):
            continue
        assert all(v in (0, 2, 4) for v in powers)
        ans[(t, sum(v > 0 for v in powers), powers.count(4))] += mult
    return ans


def latent_symbolic(E, G, L):
    """Secondary engine: use raw remaining row/column degrees, no paper formula."""
    common = sorted(set(E) & set(G))
    result = Counter()
    structural = Counter()
    shared_rows = {i for i, _ in E} & {i for i, _ in G}
    shared_cols = {j for _, j in E} & {j for _, j in G}
    for mask in range(1 << len(common)):
        selected = {edge for h, edge in enumerate(common) if mask & (1 << h)}
        remaining = [edge for edge in E+G if edge not in selected]
        rd = Counter(i for i, _ in remaining)
        cd = Counter(j for _, j in remaining)
        assert all(v in (2, 4) for v in rd.values())
        assert all(v in (2, 4) for v in cd.values())
        t = len(remaining)//2
        u, v = len(rd), sum(x == 4 for x in rd.values())
        coeff = 3 ** sum(x == 4 for x in cd.values())
        result[(t, u, v)] += coeff
        deg = Counter(i for i, _ in selected)
        a = sum(deg[i] == 2 for i in shared_rows)
        e = len(selected)
        if 0 < e < 2*L:
            assert len(shared_cols) >= a+1, (E, G, selected)
        if e == 2*L:
            assert set(E) == set(G)
        structural[(len(shared_rows), len(shared_cols), e, a,
                    sum(deg[i] == 0 for i in shared_rows),
                    sum(j not in {b for _, b in selected} for j in shared_cols))] += 1
    return result, structural


def build_exact_table(L):
    E = cycle(tuple(range(L)), tuple(range(L)))
    words = list(overlap_words(L))
    expected = sum(math.comb(L, r)**2 * math.factorial(r) for r in range(L+1))
    assert len(words) == expected
    aggregate = Counter()
    descriptors = Counter()
    full = 0
    pairs = 0
    for (rows, r), (cols, c) in product(words, repeat=2):
        G = cycle(rows, cols)
        w = wick_symbolic(E+G)
        latent, desc = latent_symbolic(E, G, L)
        assert w == latent, (L, rows, cols, w, latent)
        for (t, u, v), mult in w.items():
            aggregate[(r, c, t, u, v)] += mult
        descriptors.update(desc)
        full += int(set(E) == set(G))
        pairs += 1
    assert full == 2*L
    return aggregate, descriptors, dict(ell=L, patterns=len(words), pairs=pairs,
        contractions=sum(descriptors.values()), descriptor_types=len(descriptors),
        identical_edge_patterns=full, wick_symbolic_comparisons=pairs)


def support_relative(n, k, L):
    # Orthogonal expansion in centered Bernoulli indicators gives a positive
    # sum, independent of both the edge expansion and factorial-overlap formula.
    term = F(1)
    variance_ratio = F(0)
    for r in range(L):
        term *= F((L-r)**2, (r+1)*(n-r))*(n-k)/k
        variance_ratio += term
    return variance_ratio


def evaluate(table, n, N, k, beta, L):
    count = ff(n,L)*ff(N,L)
    norm2 = (n*N)**L
    mu2 = beta**(2*L)*F(count**2, n**(2*L)*norm2)
    buckets = defaultdict(F)
    total_pairs = 0
    for r in range(L+1):
        for c in range(L+1):
            total_pairs += (math.comb(L,r)**2 * math.factorial(r)
                * math.comb(L,c)**2 * math.factorial(c)
                * ff(n,2*L-r)*ff(N,2*L-c))
    assert total_pairs == count**2
    for (r,c,t,u,v), mult in table.items():
        buckets[(r,c)] += F(mult*ff(n,2*L-r)*ff(N,2*L-c), norm2*n**u)*beta**t/k**v
    # Subtract the product of single-cycle means within each overlap bucket.
    for r,c in list(buckets):
        pairs = (math.comb(L,r)**2*math.factorial(r)
                 * math.comb(L,c)**2*math.factorial(c)
                 * ff(n,2*L-r)*ff(N,2*L-c))
        buckets[(r,c)] -= F(pairs, norm2*n**(2*L))*beta**(2*L)
        assert buckets[(r,c)] >= 0
    vp = sum(buckets.values())
    A = F(count,norm2)
    vq = 2*L*A
    supp = support_relative(n,k,L)
    cond = vp/mu2-supp
    H = ((L+1)**2 * L**(4*L)
         * (12*max(F(1),F(n,N))*max(F(1),beta**(-2)))**L)
    upper = vq + beta**(2*L)*F(N,n)**L*H*(1/k+F(1,N))
    assert vp >= vq
    assert vp <= upper
    assert supp >= L*L*(1-k/n)/k
    assert cond >= 0
    assert buckets[(0,0)] == 0
    assert sum(buckets.values()) == vp
    return dict(var_P=vp, var_Q=vq, mu2=mu2, support=supp, conditional=cond,
                bound=upper, buckets=buckets)


def actual_matrix_test(tables):
    ans = []
    for n,N,L,k,b in [(2,2,2,F(1),F(2)),(3,3,2,F(3,2),F(1,3)),
                        (3,3,3,F(1),F(3)),(4,3,3,F(2),F(3,2)),
                        (4,4,4,F(4),F(3))]:
        if L not in tables:
            continue
        polys = Counter(tuple(sorted(cycle(r,c))) for r in permutations(range(n),L)
                        for c in permutations(range(N),L))
        assert set(polys.values()) == {2*L}
        def val(poly, beta):
            return sum(F(mult,n**u)*beta**t/k**v
                       for (t,u,v),mult in poly.items())
        mean = sum(mult*val(wick_symbolic(E),b) for E,mult in polys.items())
        sec = sum(m*v*val(wick_symbolic(E+G),b)
                  for E,m in polys.items() for G,v in polys.items())
        null = sum(m*v*val(wick_symbolic(E+G),F(0))
                   for E,m in polys.items() for G,v in polys.items())
        st = evaluate(tables[L],n,N,k,b,L)
        assert st['mu2'] == mean**2/(n*N)**L
        assert st['var_P'] == (sec-mean**2)/(n*N)**L
        assert st['var_Q'] == null/(n*N)**L
        ans.append(dict(n=n,N=N,k=str(k),beta=str(b),ell=L,
                        mean_squared=str(st['mu2']),var_P=str(st['var_P']),var_Q=str(st['var_Q'])))
    return ans


def direct_binomial_checks():
    checks = 0
    for n in range(2,12):
        for k in [F(1), F(3,2), F(n)]:
            p = k/n
            weights = [math.comb(n,m)*p**m*(1-p)**(n-m) for m in range(n+1)]
            for L in range(2,min(n,5)+1):
                mean = sum(w*ff(m,L) for m,w in enumerate(weights))
                sec = sum(w*ff(m,L)**2 for m,w in enumerate(weights))
                assert mean == ff(n,L)*p**L
                assert (sec-mean**2)/mean**2 == support_relative(n,k,L)
                overlap = sum(F(math.comb(L,r)**2 * math.factorial(r) * ff(n,2*L-r),ff(n,L)**2)
                              *(F(n)/k)**r for r in range(L+1))-1
                assert overlap == support_relative(n,k,L)
                checks += 1
    return checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-ell',type=int,default=4)
    ap.add_argument('--json',default='independent_audit.json')
    args = ap.parse_args()
    assert 3 <= args.max_ell <= 5
    start = time.monotonic()
    result = dict(slug=SLUG, method='exact conditional-Wick symbolic overlap sums',
                  simulation=False, graph=[], direct_matrix=[], finite_grid=[])
    tables = {}
    for L in range(2,args.max_ell+1):
        tab, desc, meta = build_exact_table(L)
        tables[L] = tab
        result['graph'].append(meta)
        print('EXHAUSTIVE',json.dumps(meta),flush=True)
    result['direct_matrix'] = actual_matrix_test(tables)
    print('DIRECT_MATRIX',json.dumps(result['direct_matrix']),flush=True)
    result['direct_binomial_cases'] = direct_binomial_checks()
    print('DIRECT_BINOMIAL',result['direct_binomial_cases'],flush=True)
    # Independently classify all leading powers for n=N: support-only terms
    # and the full null contraction are the only terms that can survive.
    for L,tab in tables.items():
        for (r,c,t,u,v),mult in tab.items():
            exponent = 2*L-r-c-u
            assert exponent <= 0
            if exponent == 0:
                assert (c == 0 and t == 2*L and v == r) or (r == c == L and t == u == v == 0)
    print('LEADING_POWER_CLASSIFICATION PASS',flush=True)
    # Large-n stress, including gamma<1 with beta<1 above BBP.
    trials = 0
    for L, power, aspect in product(tables,[6,12,30], [F(1,4),F(1),F(4)]):
        n = 10**power
        N = int(F(n)/aspect)
        loglog = F(str(round(math.log(math.log(n)),12)))
        for k in [F(3),F(5),F(10),loglog]:
            for b in [F(1,10),F(3,5),F(11,10),F(3,2),F(3)]:
                st = evaluate(tables[L],n,N,k,b,L)
                trials += 1
                if aspect == 1 and b == F(3,2):
                    row = dict(ell=L,n=str(n),N=str(N),k=str(k),beta=str(b),
                        relative_P=float(st['var_P']/st['mu2']),
                        relative_Q=float(st['var_Q']/st['mu2']),
                        relative_support=float(st['support']),
                        relative_conditional=float(st['conditional']),
                        SNR=float(math.sqrt(st['mu2']/max(st['var_P'],st['var_Q']))))
                    result['finite_grid'].append(row)
                    print('STRESS',json.dumps(row),flush=True)
    result['finite_grid_cases_checked'] = trials
    # Display every row/column overlap contribution for an especially sparse case.
    st = evaluate(tables[args.max_ell],10**12,10**12,F(3),F(3,2),args.max_ell)
    result['overlap_buckets'] = {f'r={r},c={c}':float(v/st['mu2'])
        for (r,c),v in sorted(st['buckets'].items())}
    print('OVERLAP_BUCKETS',json.dumps(result['overlap_buckets'],sort_keys=True),flush=True)
    # Exact support moments at much longer lengths do not require graph enumeration.
    support = []
    for n,k,L in [(2**s,F(s),s) for s in [10,30,100,300]]:
        v = support_relative(n,k,L)
        assert v >= L*L*(1-k/n)/k
        support.append(dict(n=str(n),k=str(k),ell=L,relative_support=float(v),
                            projection_lower=float(L*L*(1-k/n)/k)))
    for power in [6,30,60]:
        n = 10**power
        k = F(str(round(math.log(math.log(n)),12)))
        L = max(2,int(math.log(n)))
        v = support_relative(n,k,L)
        support.append(dict(n='10^'+str(power),k=str(k),ell=L,
                            log10_relative_support=math.log10(v.numerator)-math.log10(v.denominator),
                            projection_lower=float(L*L*(1-k/n)/k)))
    result['bad_lengths'] = support
    print('BAD_LENGTHS',json.dumps(support),flush=True)
    # Audit the actual chosen asymptotic degree without constructing impossible n.
    result['asymptotic_bound_checks'] = []
    for logm in [100,1000,10000,10**6,10**8]:
        L = math.isqrt(logm)
        logH = 2*math.log(L+1)+4*L*math.log(L)+L*math.log(12)
        row = dict(log_m=logm,ell=L,log_2H_over_m=math.log(2)+logH-logm,
                   log_null_relative=math.log(2*L)-2*L*math.log(1.1))
        result['asymptotic_bound_checks'].append(row)
    assert result['asymptotic_bound_checks'][-1]['log_2H_over_m'] < -9e7
    assert result['asymptotic_bound_checks'][-1]['log_null_relative'] < -1000
    print('ASYMPTOTIC_BOUNDS',json.dumps(result['asymptotic_bound_checks']),flush=True)
    result['status'] = 'PASS'
    result['elapsed_seconds'] = round(time.monotonic()-start,3)
    Path(args.json).write_text(json.dumps(result,indent=2)+'\n')
    print('PASS',trials,'finite parameter sets;',sum(g['wick_symbolic_comparisons'] for g in result['graph']),
          'independent exact symbolic comparisons; seconds',result['elapsed_seconds'],flush=True)


if __name__ == '__main__':
    main()
