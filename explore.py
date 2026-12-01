#!/usr/bin/env python3
"""Reproducible exact checks for PAPER.tex; no simulated data are used.
Run: python3 explore.py --output checks.json
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
import json
import math
import random
from pathlib import Path


def falling(n, r):
    if r > n:
        return 0
    return math.prod(range(n-r+1, n+1))


def mappings(l):
    """All possible cross-cycle identification patterns, second -> first."""
    for r in range(l+1):
        for positions in combinations(range(l), r):
            for images in permutations(range(l), r):
                a = [l+j for j in range(l)]
                for j, i in zip(positions, images):
                    a[j] = i
                yield tuple(a), r


def edges(rows, cols):
    l = len(rows)
    return frozenset((rows[j], cols[j]) for j in range(l)) | frozenset(
        (rows[(j+1) % l], cols[j]) for j in range(l))


def subset_descriptors(l, rows, cols):
    first = edges(tuple(range(l)), tuple(range(l)))
    second = edges(rows, cols)
    common = tuple(sorted(first & second))
    common_rows = set(range(l)) & set(rows)
    common_cols = set(range(l)) & set(cols)
    r, c = len(common_rows), len(common_cols)
    for mask in range(1 << len(common)):
        S = [edge for j, edge in enumerate(common) if mask >> j & 1]
        rd = Counter(i for i,j in S)
        cd = Counter(j for i,j in S)
        e = len(S)
        a = sum(rd[i] == 2 for i in common_rows)
        d = sum(rd[i] == 0 for i in common_rows)
        c0 = sum(cd[j] == 0 for j in common_cols)
        yield r,c,e,a,d,c0


def latent_moment(l, rows, cols, n, k, beta):
    return sum(beta**(2*l-e) * F(1,n)**(2*l-r-a) * F(1,k)**d * 3**c0
               for r,c,e,a,d,c0 in subset_descriptors(l,rows,cols))


@lru_cache(None)
def pairings(items):
    if not items:
        return ((),)
    a, rest = items[0], items[1:]
    result = []
    for pos, b in enumerate(rest):
        tail = rest[:pos]+rest[pos+1:]
        for pairing in pairings(tail):
            result.append(((a,b),)+pairing)
    return tuple(result)


def wick_moment(l, rows, cols, n, k, beta):
    """Independent computation: conditional Gaussian columns, then prior moments.
    Expand Wick covariance factors delta_ab + beta*x_a*x_b as polynomials.
    Does NOT use common-edge subsets or subset_descriptors.
    """
    E = list(edges(tuple(range(l)), tuple(range(l)))) + list(edges(rows,cols))
    return wick_edge_moment(E,n,k,beta)


def wick_edge_moment(E,n,k,beta):
    """Column Wick integration for any actual labeled edge multiset."""
    row_labels = sorted(set(i for i,j in E))
    row_index = {v:i for i,v in enumerate(row_labels)}
    by_col = defaultdict(list)
    for i,j in E:
        by_col[j].append(row_index[i])
    zero = (0,)*len(row_labels)
    polynomial = {zero:F(1)}
    for j in sorted(by_col):
        local = defaultdict(F)
        for pairing in pairings(tuple(sorted(by_col[j]))):
            terms = {zero:F(1)}
            for a,b in pairing:
                new = defaultdict(F)
                for powers, coef in terms.items():
                    if a == b:
                        new[powers] += coef
                    p = list(powers)
                    p[a] += 1
                    p[b] += 1
                    new[tuple(p)] += coef*beta
                terms = new
            for powers, coef in terms.items():
                local[powers] += coef
        new = defaultdict(F)
        for p,cp in polynomial.items():
            for q,cq in local.items():
                new[tuple(a+b for a,b in zip(p,q))] += cp*cq
        polynomial = new
    total = F(0)
    for powers, coefficient in polynomial.items():
        moment = F(1)
        for power in powers:
            if power % 2:
                moment = F(0)
                break
            if power:
                moment *= F(1,n*k**(power//2-1))
        total += coefficient*moment
    return total


def exact_statistics(l,n,N,k,beta, independent=False):
    norm2 = (n*N)**l
    count = falling(n,l)*falling(N,l)
    mean_un = beta**l * F(count,n**l)
    mu2 = mean_un**2 / norm2
    second = F(0)
    independent_second = F(0)
    counts = 0
    ms = list(mappings(l))
    for rows,r in ms:
        for cols,c in ms:
            multiplicity = falling(n,2*l-r)*falling(N,2*l-c)
            counts += multiplicity
            if multiplicity:
                second += multiplicity*latent_moment(l,rows,cols,n,k,beta)
                if independent:
                    independent_second += multiplicity*wick_moment(l,rows,cols,n,k,beta)
    assert counts == count**2
    if independent:
        assert second == independent_second
    vp = second / norm2 - mu2
    A = F(count,norm2)
    vq = 2*l*A
    lam2l = beta**(2*l) * F(N,n)**l
    H = (l+1)**2 * l**(4*l) * (12*max(F(1),F(n,N))*max(F(1),beta**(-2)))**l
    bound = vq + lam2l*H*(F(1,k)+F(1,N))
    assert vq <= vp <= bound
    assert mu2 == lam2l*A*A
    assert vp/mu2 >= F(l*l,n*k)*(n-k)
    return dict(l=l,n=n,N=N,k=str(k),beta=str(beta),
                mean_squared=str(mu2),var_Q=str(vq),var_P=str(vp),
                var_P_float=float(vp),bound_float=float(bound),
                support_lower_bound=float(F(l*l,n*k)*(n-k)),
                relative_var_P=float(vp/mu2),independent_wick=independent)


def exhaustive_graph_checks(max_l=4):
    rows = []
    for l in range(2,max_l+1):
        ms = list(mappings(l))
        exact_M = sum(math.comb(l,r)**2*math.factorial(r) for r in range(l+1))
        assert len(ms) == exact_M <= (l+1)*l**(2*l)
        checked = 0
        full = 0
        counter = Counter()
        for rm,r in ms:
            for cm,c in ms:
                for rr,cc,e,a,d,c0 in subset_descriptors(l,rm,cm):
                    assert (rr,cc) == (r,c)
                    assert 0<=a<=r and 0<=d<=r and 0<=c0<=c
                    if 0 < e < 2*l:
                        assert c >= a+1
                    if e == 2*l:
                        assert r==c==a==l and d==c0==0
                        full += 1
                    counter[(r,c,e,a,d,c0)] += 1
                    checked += 1
        assert full == 2*l
        assert checked <= (l+1)**2*l**(4*l)*4**l
        rows.append(dict(l=l,matching_patterns=exact_M,pairs=exact_M**2,
                         contraction_terms=checked,full_contractions=full,
                         distinct_descriptors=len(counter)))
    return rows


def independent_checks():
    count = 0
    rng = random.Random(357)
    for l in [2,3,4]:
        ms = list(mappings(l))
        pairs = list(product(ms,repeat=2)) if l<=3 else [
            (rng.choice(ms),rng.choice(ms)) for _ in range(250)]
        # Include all identical-edge-set orientations: these have many contractions.
        if l == 4:
            e0=edges(tuple(range(l)),tuple(range(l)))
            for rm,_ in ms:
                for cm,_ in ms:
                    if edges(rm,cm)==e0:
                        pairs.append(((rm,l),(cm,l)))
        for (rm,r),(cm,c) in pairs:
            for n,k,beta in [(11,1,F(1,3)), (13,5,F(7,4)), (17,17,F(3))]:
                assert latent_moment(l,rm,cm,n,k,beta)==wick_moment(l,rm,cm,n,k,beta)
                count+=1
    return count


def binomial_checks():
    checks = 0
    cases = []
    for n in [2,3,5,8,12]:
        for k in [F(1),F(n,2),F(n)]:
            p=k/n
            pmf=[F(math.comb(n,t))*p**t*(1-p)**(n-t) for t in range(n+1)]
            for l in range(2,n+1):
                mean=sum(pmf[t]*falling(t,l) for t in range(n+1))
                second=sum(pmf[t]*falling(t,l)**2 for t in range(n+1))
                overlap=sum(F(math.comb(l,r)**2*math.factorial(r)*falling(n,2*l-r))*p**(2*l-r) for r in range(l+1))
                cov=sum(pmf[t]*falling(t,l)*(t-k) for t in range(n+1))
                assert mean == falling(n,l)*p**l
                assert second == overlap
                assert cov == l*(1-p)*mean
                assert (second-mean**2)/mean**2 >= l*l*(1-p)/k
                checks+=1
    for n,N,k,beta,l in [(2,2,F(1),F(2),2),(3,4,F(3,2),F(1,2),2),
                          (5,4,F(2),F(3,2),3),(4,4,F(4),F(3),4),
                          (12,9,F(1),F(1,10),3),(12,9,F(12),F(10),3)]:
        cases.append(exact_statistics(l,n,N,k,beta,independent=True))
    return dict(factorial_moment_cases=checks,exact_moments=cases)


def numerical_constant_checks():
    """Termwise bound checks, including beta<1 and both aspect orientations."""
    count=0
    for l in [2,3]:
        ms=list(mappings(l))
        descriptors=set()
        for rm,r in ms:
            for cm,c in ms:
                descriptors.update(subset_descriptors(l,rm,cm))
        for n,N,k,beta in [(19,7,1,F(1,10)),(7,19,7,F(10)),
                           (101,103,3,F(2,3)),(103,101,103,F(7,5))]:
            per=(3*max(F(1),F(n,N))*max(F(1),beta**(-2)))**l*(F(1,k)+F(1,N))
            for r,c,e,a,d,c0 in descriptors:
                if e==2*l or (e==0 and r+c==0):
                    continue
                term=beta**(-e)*F(n,N)**a*F(N)**(a-c)*F(k)**(-d)*3**c0
                assert term <= per
                count+=1
    # A_l product inequality, including l at the dimension boundary.
    Achecks=0
    for n in range(2,21):
        for N in range(2,21):
            for l in range(2,min(n,N)+1):
                A=F(falling(n,l)*falling(N,l),(n*N)**l)
                assert 0<A<=1
                assert 1-A <= F(l*(l-1),2)*(F(1,n)+F(1,N))
                Achecks+=1
    return dict(termwise_cases=count,falling_factor_cases=Achecks)


def asymptotic_checks():
    """Use log m rather than creating huge dimensions. Values are bounds, not data."""
    rows=[]
    for logm in [100,1000,10000,1000000]:
        l=max(2,math.isqrt(logm))
        # gamma=1, beta=lambda=1.1, so H=(l+1)^2*l^(4l)*12^l.
        logH=2*math.log(l+1)+4*l*math.log(l)+l*math.log(12)
        rows.append(dict(log_m=logm,l=l,
                         log_H_over_m=logH-logm,
                         log_null_relative_bound=math.log(2*l)-2*l*math.log(1.1)))
    assert rows[-1]['log_H_over_m'] < -900000
    assert rows[-1]['log_null_relative_bound'] < -180
    return rows


def labeled_enumeration_checks():
    """Enumerate actual matrix cycles, independently of overlap patterns."""
    results=[]
    for n,N,l,k,beta in [(2,2,2,F(1),F(2)),(3,3,2,F(3,2),F(1,3)),
                          (3,3,3,F(1),F(3)),(4,3,3,F(4),F(2))]:
        cycles=Counter(edges(r,c) for r in permutations(range(n),l)
                       for c in permutations(range(N),l))
        assert set(cycles.values())=={2*l}
        assert sum(cycles.values())==falling(n,l)*falling(N,l)
        mean=sum(w*wick_edge_moment(list(E),n,k,beta) for E,w in cycles.items())
        second=F(0)
        null_second=F(0)
        for E,w in cycles.items():
            for G,v in cycles.items():
                second+=w*v*wick_edge_moment(list(E)+list(G),n,k,beta)
                null_second+=w*v*wick_edge_moment(list(E)+list(G),n,k,F(0))
        reference=exact_statistics(l,n,N,k,beta)
        norm2=(n*N)**l
        assert mean**2/norm2==F(reference['mean_squared'])
        assert (second-mean**2)/norm2==F(reference['var_P'])
        assert null_second/norm2==F(reference['var_Q'])
        results.append(dict(n=n,N=N,l=l,k=str(k),beta=str(beta),
                            distinct_cycles=len(cycles),ordered_cycles=sum(cycles.values())))
    return results


def adversarial_checks():
    # Mixture variance identity: exact arithmetic, including the equality case.
    mixture_cases = 0
    for n in [2,5,20]:
        for k in [F(1), F(n,2)]:
            p0=(1-k/n)**n
            for muq,mur,vq,vr in [(F(0),F(1),F(0),F(0)),
                                   (F(-3),F(2),F(1,7),F(4))]:
                gap=(1-p0)*(mur-muq)
                vp=p0*vq+(1-p0)*vr+p0*(1-p0)*(mur-muq)**2
                assert gap**2/max(vp,vq) <= (1-p0)/p0
                if vq==vr==0:
                    assert gap**2/vp == (1-p0)/p0
                mixture_cases += 1
    # k proportional to log n and l proportional to log n violates separation.
    examples=[]
    for s in [3,5,10,20,100]:
        n=2**s
        lower=F(s)*(1-F(s,n))
        upper_ratio2=1/lower
        assert lower>0
        examples.append(dict(s=s,n=str(n),k=s,l=s,
                             relative_variance_lower=float(lower),
                             separation_ratio_squared_upper=float(upper_ratio2)))
    # Direct n=N=2 calculation without any pattern generator or Wick expansion.
    E2=F(1,4)*1+F(1,2)*9+F(1,4)*289
    assert E2==77 and E2-1==76
    return dict(mixture_cases=mixture_cases,logarithmic_length_failures=examples,
                direct_four_cycle_second_moment=str(E2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',default='checks.json')
    args=p.parse_args()
    results={}
    results['graph_checks']=exhaustive_graph_checks()
    print('Graph overlap checks passed.',flush=True)
    results['independent_wick_checks']=independent_checks()
    print('Independent conditional-Wick checks passed.',flush=True)
    results['binomial_and_full_moments']=binomial_checks()
    results['constant_checks']=numerical_constant_checks()
    results['asymptotic_bounds']=asymptotic_checks()
    results['adversarial_checks']=adversarial_checks()
    results['actual_labeled_enumerations']=labeled_enumeration_checks()
    results['status']='PASS'
    Path(args.output).write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    main()
