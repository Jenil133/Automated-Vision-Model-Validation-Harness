from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

from ..grading.builtin import normalize


def modal_agreement(groups: Mapping[str, Sequence[str]]) -> float:
    """Mean over groups of (most-common normalized answer count / group size). 1.0 = fully
    consistent. Callers exclude errored answers before grouping."""
    per = [Counter(normalize(a) for a in ans).most_common(1)[0][1] / len(ans)
           for ans in groups.values() if ans]
    return sum(per) / len(per) if per else 0.0


def normalized_entropy(groups: Mapping[str, Sequence[str]]) -> float:
    """Mean Shannon entropy of each group's answer distribution, normalized by log2(n):
    0.0 = identical answers, 1.0 = all distinct. Complements modal agreement by
    distinguishing 'one outlier' from 'uniform scatter'."""
    vals = []
    for ans in groups.values():
        n = len(ans)
        if n <= 1:
            vals.append(0.0)
            continue
        counts = Counter(normalize(a) for a in ans).values()
        h = -sum((c / n) * math.log2(c / n) for c in counts)
        vals.append(h / math.log2(n))
    return sum(vals) / len(vals) if vals else 0.0
