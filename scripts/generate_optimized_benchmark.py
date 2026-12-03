from pathlib import Path

source = Path(
    "/content/benchmark_sampling.py"
).read_text()

source = (
    "from optimized_sampling import optimized_keep_far\n"
    + source
)

source = source.replace(
    "    rng = np.random.default_rng(seed)",
    """    if strategy == "Optimized-Keep-Far":
        return optimized_keep_far(points, budget, seed)

    rng = np.random.default_rng(seed)""",
    1
)

source = source.replace(
    '"Keep-Far"\n        ]:',
    '"Keep-Far",\n            "Optimized-Keep-Far"\n        ]:'
)

source = source.replace(
    "/content/sampling_benchmark.csv",
    "/content/optimized_sampling_benchmark.csv"
)

assert '"Optimized-Keep-Far"\n        ]:' in source

Path(
    "/content/benchmark_optimized_sampling.py"
).write_text(source)

print("Optimized benchmark created!")