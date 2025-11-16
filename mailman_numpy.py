#!/usr/bin/env python3
"""
NumPy implementation of the Mailman algorithm for fast genotype matrix multiplication.

The Mailman algorithm is a clever approach for multiplying genotype matrices without
explicitly storing them. It exploits the fact that genotypes are ternary {0, 1, 2}
and uses base-3 encoding to group individuals by their genotype patterns.

Author: Analysis of GENIE C++ implementation
"""

import numpy as np
import time
from typing import Tuple


def encode_genotypes_base3(genotypes: np.ndarray) -> np.ndarray:
    """
    Encode genotype patterns as base-3 numbers.

    For m SNPs, each individual's genotype pattern is encoded as:
    p = g[0] * 3^0 + g[1] * 3^1 + ... + g[m-1] * 3^(m-1)

    Parameters
    ----------
    genotypes : np.ndarray
        Genotype matrix of shape (m, n) where:
        - m = number of SNPs in segment
        - n = number of individuals
        - values are in {0, 1, 2}

    Returns
    -------
    p : np.ndarray
        Base-3 encoded genotype patterns, shape (n,)
        Each element is in range [0, 3^m - 1]

    Example
    -------
    For genotypes [[1, 0], [2, 1], [0, 2]] (3 SNPs, 2 individuals):
    Individual 0: p = 1*3^0 + 2*3^1 + 0*3^2 = 1 + 6 + 0 = 7
    Individual 1: p = 0*3^0 + 1*3^1 + 2*3^2 = 0 + 3 + 18 = 21
    """
    m, n = genotypes.shape
    powers_of_3 = 3 ** np.arange(m)  # [3^0, 3^1, ..., 3^(m-1)], shape (m,)
    # Matrix multiply: (m,) @ (m, n) = (n,)
    p = powers_of_3 @ genotypes
    return p.astype(np.int32)


def fastmultiply_normal(m: int, n: int, k: int, p: np.ndarray,
                       x: np.ndarray) -> np.ndarray:
    """
    Mailman algorithm for computing G^T @ X where G is genotype matrix.

    This computes the multiplication of a genotype matrix transpose with an input
    matrix without explicitly constructing the genotype matrix. Instead, it uses
    base-3 encoding to efficiently group and process individuals.

    Mathematical operation: G^T @ X
    - G: genotype matrix (m, n) - implicit, not stored
    - X: input matrix (n, k)
    - Result: (m, k)

    Algorithm:
    1. Accumulation phase: Group individuals by genotype pattern into 3^m buckets
    2. Decoding phase: Extract per-SNP contributions from base-3 representation

    Parameters
    ----------
    m : int
        Number of SNPs in segment (typically ~log_3(n))
    n : int
        Number of individuals
    k : int
        Number of columns in input matrix
    p : np.ndarray
        Base-3 encoded genotype patterns, shape (n,)
        Each p[i] ∈ [0, 3^m - 1] encodes individual i's genotypes
    x : np.ndarray
        Input matrix, shape (n, k)

    Returns
    -------
    y : np.ndarray
        Result matrix, shape (m, k)
        y[snp_idx, col_idx] = contribution of SNP snp_idx to column col_idx

    Notes
    -----
    Time complexity: O(n*k + 3^m * m * k)
    Space complexity: O(3^m * k)

    The algorithm exploits sparsity in genotype patterns - many patterns may be
    empty (no individuals have that pattern).
    """
    # Intermediate buffer: stores accumulated values for each of 3^m patterns
    # Shape: (3^m, k)
    yint = np.zeros((3**m, k), dtype=np.float64)

    # Output buffer for per-SNP contributions
    # Shape: (m, k)
    y = np.zeros((m, k), dtype=np.float64)

    # Accumulator for weighted sums during decoding
    # Shape: (k,)
    c = np.zeros(k, dtype=np.float64)

    # ========================================================================
    # PHASE 1: Accumulation - Group individuals by genotype pattern
    # ========================================================================
    # For each individual i, add their x[i, :] vector to the bucket p[i]
    # This is equivalent to: for each pattern, sum all x vectors of individuals
    # with that pattern
    #
    # Vectorized using NumPy's advanced indexing:
    # np.add.at performs: yint[p[i]] += x[i] for all i
    np.add.at(yint, p, x)
    # After this: yint[pattern, col] = sum of x[i, col] for all i where p[i] == pattern

    # ========================================================================
    # PHASE 2: Decoding - Extract per-SNP contributions from base-3 encoding
    # ========================================================================
    # The genotype pattern p encodes m SNPs in base-3.
    # We decode this by iterating through each SNP position (from most significant
    # to least significant digit in base-3).
    #
    # At each iteration j, we process digit j of the base-3 number:
    # - yint is organized into groups of size d = 3^(m-j)
    # - Each group is split into 3 sub-groups (genotype 0, 1, 2)
    # - We extract and aggregate contributions from genotype=1 and genotype=2

    d = 3 ** m  # Current divisor for base-3 decoding

    for j in range(m):
        # At iteration j, we're extracting SNP (m-1-j)'s contribution
        # The base-3 decoding extracts from most significant to least significant digit
        # j=0 extracts SNP m-1, j=1 extracts SNP m-2, ..., j=m-1 extracts SNP 0
        d = d // 3

        # Reset accumulator for this SNP
        c[:] = 0

        # Process each base group
        # There are d groups, each representing different patterns for SNPs > (m-1-j)
        for i in range(d):
            # For pattern i, the three sub-patterns are:
            # - i + 0*d: genotype[m-1-j] = 0
            # - i + 1*d: genotype[m-1-j] = 1  (extract this)
            # - i + 2*d: genotype[m-1-j] = 2  (extract this)

            # Extract contributions from genotype=1 and genotype=2
            z1 = yint[i + d, :]      # Contribution from genotype=1, shape (k,)
            z2 = yint[i + 2*d, :]    # Contribution from genotype=2, shape (k,)

            # Aggregate into genotype=0 bucket (accumulate all)
            yint[i, :] += z1 + z2

            # Weighted sum: genotype contributes its value (1 or 2) times the count
            c += z1 + 2 * z2

            # Zero out the extracted buckets
            yint[i + d, :] = 0
            yint[i + 2*d, :] = 0

        # Store the result for SNP (m-1-j) - note the reversal!
        y[m - 1 - j, :] = c

    # Clean up: zero out the first element (not needed, but matches C++ behavior)
    yint[0, :] = 0

    return y


def fastmultiply_pre_normal(m: int, n: int, k: int, start: int,
                            p: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Mailman algorithm for computing G @ X where G is genotype matrix.

    This is the "pre-multiplication" version that multiplies the genotype matrix
    (not transposed) with an input matrix.

    Mathematical operation: G @ X
    - G: genotype matrix (n, m) - implicit, not stored
    - X: input matrix (num_snps, k), we use rows [start:start+m]
    - Result: (n, k)

    Algorithm:
    1. Build lookup table: Precompute all 3^m possible partial sums
    2. Lookup phase: For each individual, retrieve their precomputed sum

    Parameters
    ----------
    m : int
        Number of SNPs in segment
    n : int
        Number of individuals
    k : int
        Number of columns in input matrix
    start : int
        Starting row index in x (SNP offset)
    p : np.ndarray
        Base-3 encoded genotype patterns, shape (n,)
    x : np.ndarray
        Input matrix, shape (num_snps, k) where num_snps >= start + m
        Only rows x[start:start+m, :] are used

    Returns
    -------
    y : np.ndarray
        Result matrix, shape (n, k)
        y[individual_idx, col_idx] = dot product of individual's genotype with x

    Notes
    -----
    Time complexity: O(3^m * m * k + n * k)
    Space complexity: O(3^m * k)

    This is more efficient than post-multiply when k << n (many individuals,
    few columns).
    """
    # Intermediate buffer: stores precomputed partial sums for all 3^m patterns
    # Shape: (3^m, k)
    yint = np.zeros((3**m, k), dtype=np.float64)

    # Output buffer: accumulated results for each individual
    # Shape: (n, k)
    y = np.zeros((n, k), dtype=np.float64)

    # ========================================================================
    # PHASE 1: Build lookup table - Precompute all possible partial sums
    # ========================================================================
    # We build a complete lookup table of all 3^m possible genotype patterns.
    # This is done iteratively, one SNP at a time, tripling the table size
    # at each step.
    #
    # At iteration i (processing SNP i from m-1 down to 0):
    # - Current table size: 3^(m-1-i) patterns
    # - We expand to: 3^(m-i) patterns by adding SNP i's contribution
    #
    # For each existing pattern j:
    #   - pattern j + 0*prefix: genotype[i] = 0 (no change)
    #   - pattern j + 1*prefix: genotype[i] = 1 (add x[start+i])
    #   - pattern j + 2*prefix: genotype[i] = 2 (add 2*x[start+i])

    prefix = 1  # Current number of patterns processed so far

    # Process SNPs from highest index to lowest (reverse order)
    # This builds the base-3 number from least to most significant digit
    # IMPORTANT: iteration i (counting down from m-1 to 0) processes SNP position (m-1-i)
    # because the first iteration handles the 3^0 coefficient (least significant digit)
    for i in range(m - 1, -1, -1):
        # Iteration i=m-1 processes SNP 0 (weight 3^0)
        # Iteration i=m-2 processes SNP 1 (weight 3^1)
        # ...
        # Iteration i=0 processes SNP m-1 (weight 3^(m-1))
        snp_position = m - 1 - i  # SNP index in the segment
        snp_idx = start + snp_position  # Global SNP index in matrix x

        # For each existing pattern, create 3 variants with genotype ∈ {0, 1, 2}
        for j in range(prefix):
            offset0 = j           # Base pattern (genotype = 0)
            offset1 = prefix + j  # Pattern with genotype = 1
            offset2 = 2*prefix + j  # Pattern with genotype = 2

            # Genotype = 0: no contribution, keep base value
            # (yint[offset0] stays unchanged)

            # Genotype = 1: add 1 * x[snp_idx, :]
            yint[offset1, :] = yint[offset0, :] + x[snp_idx, :]

            # Genotype = 2: add 2 * x[snp_idx, :]
            yint[offset2, :] = yint[offset0, :] + 2 * x[snp_idx, :]

        # Move to next SNP (table size triples)
        prefix *= 3

    # ========================================================================
    # PHASE 2: Lookup - Retrieve precomputed values for each individual
    # ========================================================================
    # Now yint[pattern, :] contains the dot product of genotype vector
    # corresponding to 'pattern' with x[start:start+m, :]
    #
    # For each individual i, we simply look up yint[p[i], :] and accumulate

    # Vectorized lookup using advanced indexing
    # y[i, :] = yint[p[i], :] for all i
    y[:, :] = yint[p, :]

    return y


def naive_genotype_multiply(genotypes: np.ndarray, x: np.ndarray,
                            transpose_g: bool = True) -> np.ndarray:
    """
    Naive matrix multiplication using explicit genotype matrix (for verification).

    Parameters
    ----------
    genotypes : np.ndarray
        Genotype matrix, shape (m, n)
        - m = number of SNPs
        - n = number of individuals
        - values in {0, 1, 2}
    x : np.ndarray
        Input matrix, shape depends on transpose_g:
        - If transpose_g=True: shape (n, k) for G^T @ X
        - If transpose_g=False: shape (m, k) for G @ X
    transpose_g : bool
        If True, compute G^T @ X (post-multiply)
        If False, compute G @ X (pre-multiply)

    Returns
    -------
    result : np.ndarray
        Matrix multiplication result
        - If transpose_g=True: shape (m, k)
        - If transpose_g=False: shape (n, k)
    """
    if transpose_g:
        # G^T @ X where G is (m, n), X is (n, k) -> result (m, k)
        return genotypes @ x
    else:
        # G @ X where G is (n, m), X is (m, k) -> result (n, k)
        return genotypes.T @ x


def generate_synthetic_data(m: int, n: int, k: int, seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic genotype data and input matrix for testing.

    Parameters
    ----------
    m : int
        Number of SNPs in segment
    n : int
        Number of individuals
    k : int
        Number of columns in input matrix
    seed : int
        Random seed for reproducibility

    Returns
    -------
    genotypes : np.ndarray
        Genotype matrix, shape (m, n), values in {0, 1, 2}
    x : np.ndarray
        Input matrix for post-multiply, shape (n, k)
    p : np.ndarray
        Base-3 encoded genotype patterns, shape (n,)
    """
    np.random.seed(seed)

    # Generate genotypes with realistic allele frequencies
    # Use multinomial to simulate genotypes: P(0,1,2) ≈ (0.5, 0.4, 0.1)
    # This mimics real SNP data where homozygous reference is most common
    genotypes = np.random.choice([0, 1, 2], size=(m, n),
                                 p=[0.5, 0.4, 0.1])

    # Generate random input matrix with normal distribution
    x = np.random.randn(n, k)

    # Encode genotypes
    p = encode_genotypes_base3(genotypes)

    return genotypes, x, p


def verify_correctness():
    """
    Verify that Mailman algorithm produces same results as naive multiplication.
    Tests both post-multiply (G^T @ X) and pre-multiply (G @ X) variants.
    """
    print("=" * 80)
    print("CORRECTNESS VERIFICATION")
    print("=" * 80)

    # Test parameters
    test_cases = [
        (3, 10, 2),    # Small: m=3 SNPs, n=10 individuals, k=2 columns
        (5, 100, 5),   # Medium: m=5 SNPs, n=100 individuals, k=5 columns
        (4, 50, 1),    # k=1 case (the one causing segfault in C++)
    ]

    for m, n, k in test_cases:
        print(f"\nTest case: m={m} SNPs, n={n} individuals, k={k} columns")
        print(f"  Genotype matrix G: ({m}, {n})")
        print(f"  Input matrix X: ({n}, {k})")
        print(f"  Number of possible genotype patterns: 3^{m} = {3**m}")

        # Generate data
        genotypes, x, p = generate_synthetic_data(m, n, k)

        # ====================================================================
        # Test 1: Post-multiply (G^T @ X)
        # ====================================================================
        print(f"\n  Test 1: Post-multiply (G^T @ X)")
        print(f"    Expected output shape: ({m}, {k})")

        # Mailman algorithm
        result_mailman = fastmultiply_normal(m, n, k, p, x)

        # Naive multiplication
        result_naive = naive_genotype_multiply(genotypes, x, transpose_g=True)

        # Compare
        max_diff = np.max(np.abs(result_mailman - result_naive))
        rel_error = max_diff / (np.max(np.abs(result_naive)) + 1e-10)

        print(f"    Mailman result shape: {result_mailman.shape}")
        print(f"    Naive result shape: {result_naive.shape}")
        print(f"    Max absolute difference: {max_diff:.2e}")
        print(f"    Relative error: {rel_error:.2e}")

        if np.allclose(result_mailman, result_naive, rtol=1e-10, atol=1e-12):
            print(f"    ✓ PASS: Results match!")
        else:
            print(f"    ✗ FAIL: Results differ!")
            print(f"    Mailman result:\n{result_mailman}")
            print(f"    Naive result:\n{result_naive}")

        # ====================================================================
        # Test 2: Pre-multiply (G @ X)
        # ====================================================================
        print(f"\n  Test 2: Pre-multiply (G @ X)")

        # Create input matrix for pre-multiply (shape: m, k)
        x_pre = np.random.randn(m, k)
        print(f"    Input matrix shape: ({m}, {k})")
        print(f"    Expected output shape: ({n}, {k})")

        # Mailman algorithm (start=0 means use rows 0:m from x_pre)
        result_mailman_pre = fastmultiply_pre_normal(m, n, k, 0, p, x_pre)

        # Naive multiplication: G @ X where G is (n, m)
        result_naive_pre = naive_genotype_multiply(genotypes, x_pre, transpose_g=False)

        # Compare
        max_diff_pre = np.max(np.abs(result_mailman_pre - result_naive_pre))
        rel_error_pre = max_diff_pre / (np.max(np.abs(result_naive_pre)) + 1e-10)

        print(f"    Mailman result shape: {result_mailman_pre.shape}")
        print(f"    Naive result shape: {result_naive_pre.shape}")
        print(f"    Max absolute difference: {max_diff_pre:.2e}")
        print(f"    Relative error: {rel_error_pre:.2e}")

        if np.allclose(result_mailman_pre, result_naive_pre, rtol=1e-10, atol=1e-12):
            print(f"    ✓ PASS: Results match!")
        else:
            print(f"    ✗ FAIL: Results differ!")


def benchmark_performance():
    """
    Compare performance of Mailman algorithm vs naive NumPy matrix multiplication.
    Tests various problem sizes to understand scaling behavior.
    """
    print("\n" + "=" * 80)
    print("PERFORMANCE BENCHMARK")
    print("=" * 80)

    # Benchmark configurations: (m, n, k, description)
    benchmarks = [
        (5, 1000, 10, "Small dataset"),
        (7, 10000, 10, "Medium dataset (typical)"),
        (8, 50000, 10, "Large dataset"),
        (7, 10000, 1, "Single column (k=1 case)"),
        (7, 10000, 50, "Many columns (k=50)"),
    ]

    print("\nConfiguration:")
    print("  - Each test runs 10 iterations (first is warmup)")
    print("  - Times are averaged over 9 iterations (excluding warmup)")
    print("  - Memory: measuring peak array sizes")
    print()

    for m, n, k, description in benchmarks:
        print(f"\n{description}")
        print(f"  Problem size: m={m} SNPs, n={n:,} individuals, k={k} columns")
        print(f"  Genotype patterns: 3^{m} = {3**m:,}")

        # Generate data
        genotypes, x, p = generate_synthetic_data(m, n, k, seed=42)

        # Memory usage estimate
        genotype_mem = genotypes.nbytes / 1024**2  # MB
        input_mem = x.nbytes / 1024**2
        lookup_mem = (3**m * k * 8) / 1024**2  # yint buffer size

        print(f"  Memory usage:")
        print(f"    Genotype matrix: {genotype_mem:.2f} MB")
        print(f"    Input matrix: {input_mem:.2f} MB")
        print(f"    Mailman lookup table: {lookup_mem:.2f} MB")

        # ====================================================================
        # Benchmark: Post-multiply (G^T @ X)
        # ====================================================================
        print(f"\n  Post-multiply (G^T @ X):")

        # Warmup + timing for Mailman
        times_mailman = []
        for i in range(10):
            start = time.perf_counter()
            result_mailman = fastmultiply_normal(m, n, k, p, x)
            elapsed = time.perf_counter() - start
            if i > 0:  # Skip warmup
                times_mailman.append(elapsed)

        time_mailman = np.mean(times_mailman)
        std_mailman = np.std(times_mailman)

        # Warmup + timing for NumPy
        times_numpy = []
        for i in range(10):
            start = time.perf_counter()
            result_numpy = genotypes @ x
            elapsed = time.perf_counter() - start
            if i > 0:  # Skip warmup
                times_numpy.append(elapsed)

        time_numpy = np.mean(times_numpy)
        std_numpy = np.std(times_numpy)

        # Speedup
        speedup = time_numpy / time_mailman

        print(f"    Mailman:     {time_mailman*1000:8.3f} ± {std_mailman*1000:5.3f} ms")
        print(f"    NumPy (@):   {time_numpy*1000:8.3f} ± {std_numpy*1000:5.3f} ms")
        print(f"    Speedup:     {speedup:8.3f}x {'(Mailman faster)' if speedup > 1 else '(NumPy faster)'}")

        # Verify correctness
        if not np.allclose(result_mailman, result_numpy, rtol=1e-10):
            print(f"    ⚠ WARNING: Results don't match!")

        # ====================================================================
        # Benchmark: Pre-multiply (G @ X)
        # ====================================================================
        print(f"\n  Pre-multiply (G @ X):")

        x_pre = np.random.randn(m, k)

        # Warmup + timing for Mailman
        times_mailman_pre = []
        for i in range(10):
            start = time.perf_counter()
            result_mailman_pre = fastmultiply_pre_normal(m, n, k, 0, p, x_pre)
            elapsed = time.perf_counter() - start
            if i > 0:
                times_mailman_pre.append(elapsed)

        time_mailman_pre = np.mean(times_mailman_pre)
        std_mailman_pre = np.std(times_mailman_pre)

        # Warmup + timing for NumPy
        times_numpy_pre = []
        for i in range(10):
            start = time.perf_counter()
            result_numpy_pre = genotypes.T @ x_pre
            elapsed = time.perf_counter() - start
            if i > 0:
                times_numpy_pre.append(elapsed)

        time_numpy_pre = np.mean(times_numpy_pre)
        std_numpy_pre = np.std(times_numpy_pre)

        # Speedup
        speedup_pre = time_numpy_pre / time_mailman_pre

        print(f"    Mailman:     {time_mailman_pre*1000:8.3f} ± {std_mailman_pre*1000:5.3f} ms")
        print(f"    NumPy (@):   {time_numpy_pre*1000:8.3f} ± {std_numpy_pre*1000:5.3f} ms")
        print(f"    Speedup:     {speedup_pre:8.3f}x {'(Mailman faster)' if speedup_pre > 1 else '(NumPy faster)'}")

        # Verify correctness
        if not np.allclose(result_mailman_pre, result_numpy_pre, rtol=1e-10):
            print(f"    ⚠ WARNING: Results don't match!")


def demonstrate_algorithm():
    """
    Demonstrate the algorithm with a tiny example to show how it works.
    """
    print("\n" + "=" * 80)
    print("ALGORITHM DEMONSTRATION (Tiny Example)")
    print("=" * 80)

    # Tiny example: 2 SNPs, 4 individuals, 2 columns
    m, n, k = 2, 4, 2

    # Manually create genotype matrix (2 SNPs x 4 individuals)
    genotypes = np.array([
        [0, 1, 2, 1],  # SNP 0: individual genotypes
        [1, 0, 1, 2],  # SNP 1: individual genotypes
    ])

    print(f"\nGenotype matrix G (shape {genotypes.shape}):")
    print(f"  Rows = SNPs, Columns = Individuals")
    print(genotypes)

    # Encode
    p = encode_genotypes_base3(genotypes)
    print(f"\nBase-3 encoded patterns p (shape {p.shape}):")
    print(f"  p[i] = genotype pattern for individual i")
    for i in range(n):
        g0, g1 = genotypes[0, i], genotypes[1, i]
        print(f"  Individual {i}: genotype=[{g0}, {g1}] -> p={p[i]} "
              f"(= {g0}*3^0 + {g1}*3^1 = {g0} + {g1*3})")

    # Input matrix
    x = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
        [7.0, 8.0],
    ])

    print(f"\nInput matrix X (shape {x.shape}):")
    print(x)

    # Run Mailman
    result_mailman = fastmultiply_normal(m, n, k, p, x)

    print(f"\nMailman result: G^T @ X (shape {result_mailman.shape}):")
    print(result_mailman)

    # Naive multiplication
    result_naive = genotypes @ x

    print(f"\nNumPy result: G @ X (shape {result_naive.shape}):")
    print(result_naive)

    # Verify
    print(f"\nMatch: {np.allclose(result_mailman, result_naive)}")
    print(f"Max difference: {np.max(np.abs(result_mailman - result_naive)):.2e}")


def main():
    """
    Main function to run all tests and benchmarks.
    """
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "  Mailman Algorithm - NumPy Implementation & Analysis".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "═" * 78 + "╝")

    # Small demonstration
    demonstrate_algorithm()

    # Verify correctness
    verify_correctness()

    # Performance benchmark
    benchmark_performance()

    print("\n" + "=" * 80)
    print("ANALYSIS SUMMARY")
    print("=" * 80)
    print("""
The Mailman algorithm shows different performance characteristics compared to
NumPy's optimized BLAS-backed matrix multiplication (@):

1. **When Mailman wins:**
   - Very sparse genotype patterns (many 3^m buckets are empty)
   - Large m (many SNPs per segment) - lookup table build cost is amortized
   - The algorithm avoids materializing the full genotype matrix

2. **When NumPy wins:**
   - Small m (few SNPs) - overhead of bucketing isn't worth it
   - Dense patterns - most buckets used, little sparsity to exploit
   - NumPy uses highly optimized BLAS (like OpenBLAS/MKL) with:
     * Cache-friendly tiled matrix multiply
     * SIMD vectorization (AVX/SSE)
     * Multi-threading (if BLAS is multi-threaded)

3. **The k=1 segfault case:**
   - The C++ SSE implementation crashes because it assumes k % 10 == 0
   - NumPy handles arbitrary k values gracefully
   - Performance difference is less pronounced for k=1

4. **Memory trade-off:**
   - Mailman: O(3^m * k) temporary space for lookup table
   - Naive: O(m * n) for explicit genotype matrix
   - For typical GWAS: n >> 3^m, so Mailman uses less memory

**Recommendation for C++ implementation:**
The hybrid SSE+scalar fix is essential. Consider also:
- Implementing AVX2 version (4-way SIMD instead of 2-way)
- Using OpenMP to parallelize the decoding loop
- Benchmarking against optimized BLAS to determine crossover point
""")
    print("=" * 80)


if __name__ == "__main__":
    main()
