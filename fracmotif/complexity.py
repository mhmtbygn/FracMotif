"""Operation counts of the operators (kernel recurrences excluded once cached)."""
def counts(N, M, A, T, S, d):
    g = sum(1.0 / s for s in S)
    return dict(kernel=A * N, encoding=g * N * d * (d - 1) / 2, memory_endpoint=g * A * N, transition_tensor=g * A * T * N,
                memory_trajectory_direct=M * A * N * (N + 1) / 2, tensor_cells=A * T * len(S) * M * M)
