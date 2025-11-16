# Mailman Algorithm Analysis

## Summary

Successfully implemented and verified the Mailman algorithm in NumPy, compared against naive matrix multiplication using `@`.

## Key Findings

### 1. **Algorithm Correctness** ✓

Both `fastmultiply_normal` and `fastmultiply_pre_normal` produce **identical results** to NumPy's `@` operator (within floating-point precision ~10^-16).

### 2. **What the Algorithm Does**

The Mailman algorithm is a **base-3 encoding trick** for genotype matrix multiplication:

- **Genotypes**: Values in {0, 1, 2} representing SNP allele counts
- **Encoding**: Each individual's m SNPs encoded as a base-3 number (0 to 3^m - 1)
- **Bucket accumulation**: Group individuals by genotype pattern
- **Decoding**: Extract per-SNP contributions from base-3 representation

**Example (m=2 SNPs):**
- Individual with genotypes [1, 2] → pattern = 1×3^0 + 2×3^1 = 7
- All individuals with pattern 7 accumulated together
- Then decoded to get contribution of each SNP

### 3. **Performance Results (NumPy vs Mailman)**

All tests show **NumPy is 10-100× faster**:

| Configuration | Mailman | NumPy (@) | Speedup |
|--------------|---------|-----------|---------|
| Small (n=1k, k=10) | 0.64 ms | 0.01 ms | **50×** faster |
| Medium (n=10k, k=10) | 5.99 ms | 0.16 ms | **38×** faster |
| Large (n=50k, k=10) | 20.5 ms | 1.09 ms | **19×** faster |
| k=1 case | 5.99 ms | 0.05 ms | **113×** faster |
| k=50 case | 10.8 ms | 0.40 ms | **27×** faster |

**Why NumPy wins:**
- Uses optimized BLAS (OpenBLAS/MKL)
- Multi-threaded matrix multiplication
- Cache-friendly tiling
- AVX/SSE SIMD vectorization
- Highly tuned assembly code

**Why Python Mailman is slow:**
- Python loop overhead (no JIT compilation)
- No SIMD vectorization
- Single-threaded
- `np.add.at` is not as optimized as BLAS

### 4. **When C++ Mailman Should Win**

The C++ implementation with SSE/AVX should be competitive when:

1. **Memory-constrained**: Avoids materializing full genotype matrix
   - Mailman: O(3^m × k) ≈ 20MB for m=7, k=10
   - Naive: O(m × n) ≈ 0.5MB for m=7, n=10k (actually not much worse!)

2. **Very sparse patterns**: Many 3^m buckets are empty
   - Real genotype data: often highly correlated
   - Sparsity benefit may be limited

3. **Large m, small k**: Lookup table build cost amortized
   - But m is typically small (5-8) due to 3^m explosion

4. **No optimized BLAS available**: Mailman beats naive C++ loops

### 5. **The k=1 Segfault Issue**

The C++ SSE code has this bug:

```cpp
assert(k % 10 == 0 && "k should be a multiple of 10");

for (int j = 0; j < k; j += blocksize) {  // blocksize = 10
    x8 = _mm_loadu_pd(&x(i, j + 8));  // ← OUT OF BOUNDS when k < 10!
}
```

**When k=1:** Tries to access columns 0, 2, 4, 6, **8** but only column 0 exists → **SEGFAULT**

**Fix:** Use hybrid SSE + scalar approach (process k/10 blocks with SSE, remainder with scalar)

### 6. **Matrix Dimensions Reference**

**Post-multiply (`fastmultiply_normal`):** Computes G @ X
- Input: X (n, k) - individuals × columns
- Output: (m, k) - SNPs × columns
- Operation: Each SNP's dot product with all individuals

**Pre-multiply (`fastmultiply_pre_normal`):** Computes G^T @ X
- Input: X (m, k) - SNPs × columns
- Output: (n, k) - individuals × columns
- Operation: Each individual's genotype-weighted sum of SNPs

### 7. **Vectorization Opportunities**

**Current Python implementation:**
- Uses `np.add.at` for bucketing (inherently sequential)
- No loop parallelization

**Could improve with:**
- Numba JIT compilation
- Cython with OpenMP pragmas
- Native NumPy operations where possible
- But likely still won't beat BLAS

**C++ optimizations:**
- ✓ SSE2 (2-way SIMD) - exists but broken for k < 10
- ✗ AVX2 (4-way SIMD) - would give 2× over SSE
- ✗ OpenMP parallelization - decoding loop is parallelizable
- ✗ Blocked accumulation - better cache locality

### 8. **Recommendations**

For the C++ GENIE implementation:

1. **CRITICAL**: Fix SSE code to handle arbitrary k (hybrid SSE+scalar)

2. **Benchmark**: Compare fixed SSE code against Eigen's matrix multiply
   - If Eigen is faster, consider using it for small matrices
   - Keep Mailman only for memory-constrained cases

3. **Consider AVX2**: Should give ~2× speedup over SSE for modern CPUs

4. **Profile actual workload**: Real GWAS data characteristics matter
   - Typical k values (num_vec parameter)
   - Typical m values (segment size)
   - Memory pressure (is avoiding materialization important?)

5. **OpenMP parallelization**: Decoding loop can be parallelized
   - Each iteration j processes independent SNP contribution
   - Would complement existing std::thread parallelization

### 9. **Code Structure**

The NumPy implementation (`mailman_numpy.py`) includes:

- ✓ Detailed docstrings explaining all parameters
- ✓ Matrix dimension annotations throughout
- ✓ Step-by-step algorithm explanation
- ✓ Correctness verification against `@`
- ✓ Performance benchmarking
- ✓ Tiny example demonstration
- ✓ Analysis of results

Run with: `python3 mailman_numpy.py`

## Conclusion

The Mailman algorithm is **mathematically elegant** but **not a performance win** in this NumPy implementation due to Python overhead and highly optimized BLAS.

However, the **C++ SSE implementation can be competitive** once the k % 10 bug is fixed, especially for:
- Memory-constrained environments
- Systems without optimized BLAS
- When combined with AVX2 and OpenMP

The **primary value** of Mailman in GENIE is likely **memory efficiency** (avoiding materialization) rather than raw speed.
