import os
# os.environ['OMP_NUM_THREADS'] = '1'  # Set number of threads to 1 for fair comparison

import numpy as np
import google_benchmark as benchmark

@benchmark.register
@benchmark.option.range_multiplier(2)
@benchmark.option.range(1024, 1024)
@benchmark.option.unit(benchmark.kMillisecond)

def BM_NumpyMatMul(state):
    SIZE = state.range(0)
    
    # Initialize matrices with random values
    A = np.random.rand(SIZE, SIZE).astype(np.float32)
    B = np.random.rand(SIZE, SIZE).astype(np.float32)
    
    total_flops = 0
    while state.keep_running:
        C = np.matmul(A, B)
        total_flops += 2 * SIZE * SIZE * SIZE  # 2 operations per multiply-add
    
    state.counters["GFLOPS"] = benchmark.Counter(
        total_flops / 1e9,
        benchmark.Counter.kIsRate
    )
    

if __name__ == "__main__":
    benchmark.main()