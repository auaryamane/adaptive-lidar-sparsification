
import numpy as np


def optimized_keep_far_indices(points, budget, seed=42):

    rng = np.random.default_rng(seed)

    n = len(points)

    assert 0 < budget <= 1

    n_keep = round(n * budget)

    if n_keep == n:
        return np.arange(n)

    # Squared distances avoid unnecessary square roots
    distance_sq = (
        points[:, 0] ** 2 +
        points[:, 1] ** 2
    )

    buckets = [
        np.flatnonzero(distance_sq < 100),

        np.flatnonzero(
            (distance_sq >= 100) &
            (distance_sq < 900)
        ),

        np.flatnonzero(distance_sq >= 900)
    ]

    counts = np.array(
        [len(bucket) for bucket in buckets]
    )

    weights = np.array([0.25, 0.65, 1.0])

    # Calculate capacity-aware weighted quotas
    low, high = 0.0, 4.0

    for _ in range(40):

        scale = (low + high) / 2

        expected = np.minimum(
            counts,
            counts * weights * scale
        )

        if expected.sum() < n_keep:
            low = scale
        else:
            high = scale

    expected = np.minimum(
        counts,
        counts * weights * high
    )

    quotas = np.floor(expected).astype(int)

    # Correct rounding to preserve exact budget
    remaining = n_keep - quotas.sum()

    fractions = expected - quotas

    for i in np.argsort(-fractions):

        if remaining == 0:
            break

        if quotas[i] < counts[i]:

            quotas[i] += 1
            remaining -= 1

    # Uniform sampling within each bucket
    selected = []

    for bucket, quota in zip(buckets, quotas):

        if quota == 0:
            continue

        if quota == len(bucket):
            selected.append(bucket)

        else:
            selected.append(
                rng.choice(
                    bucket,
                    size=quota,
                    replace=False
                )
            )

    if not selected:
        return np.empty(0, dtype=np.int64)

    indices = np.sort(np.concatenate(selected))

    assert len(indices) == n_keep

    return indices


def optimized_keep_far(points, budget, seed=42):

    indices = optimized_keep_far_indices(
        points, budget, seed
    )

    return points[indices]