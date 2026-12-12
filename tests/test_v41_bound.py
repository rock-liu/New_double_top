from itertools import combinations, combinations_with_replacement
from scripts.v41_bound import maximum


def test_bound_bruteforce():
    for group in combinations_with_replacement(list(combinations(range(4),2)),5):
        for slots in (1,2,3):
            optimum = max(n for n in range(6) for subset in combinations(group,n)
                          if all(sum(a<=t<b for a,b in subset)<=slots for t in range(4)))
            assert maximum(group,slots)==optimum
