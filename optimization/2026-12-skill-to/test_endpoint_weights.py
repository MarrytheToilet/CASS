"""Cross-check the uniform baseline against literal subset search, including ties."""

from collections import Counter
from itertools import combinations
import random
import unittest

from endpoint_weights import uniform_weights
from chain import choose


class EndpointTests(unittest.TestCase):
    def test_skipped_search(self):
        self.assertEqual(uniform_weights({}, ["a"], 0, 0.3), {"adaptive": 1.0})

    def test_against_all_shortlists(self):
        rng = random.Random(141)
        for n in range(1, 9):
            names = list("abcdefgh")[:n]
            for trial in range(10):
                scores = {
                    path: (rng.randint(1, 4), rng.randint(1, 4))
                    for end in names
                    for path in [end] + [a + "|" + end for a in names if a != end]
                }
                for size in range(1, n + 1):
                    with self.subTest(n=n, trial=trial, size=size):
                        counts = Counter(
                            choose(scores, s, 4) for s in combinations(names, size)
                        )
                        want = {k: v / sum(counts.values()) for k, v in counts.items()}
                        self.assertEqual(uniform_weights(scores, names, size, 4), want)


if __name__ == "__main__":
    unittest.main()
