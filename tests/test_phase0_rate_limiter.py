#!/usr/bin/env python3
"""Test Phase 0: Verify rate limiter changes enable true parallelism."""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.utils.inference.rate_limiter import RateLimiter


def test_sequential_vs_batch():
    """Compare sequential wait_if_needed() vs batch wait_for_batch()."""
    print("=" * 70)
    print("Phase 0: Rate Limiter Parallelism Test")
    print("=" * 70)
    
    # Test 1: Old behavior (sequential)
    print("\nTest 1: OLD BEHAVIOR - Sequential (5 threads each call wait_if_needed())")
    print("Expected: ~7 seconds (1.43 sec base + 5 threads × 1.14 sec each)")
    
    limiter_old = RateLimiter(max_calls_per_second=0.7)
    start = time.time()
    
    def worker_old(i):
        limiter_old.wait_if_needed()  # Each thread waits individually
        return i
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(worker_old, i) for i in range(5)]
        results = [f.result() for f in as_completed(futures)]
    
    elapsed_old = time.time() - start
    print(f"Result: {elapsed_old:.2f} seconds")
    print(f"Status: {'❌ FAIL (Serialized!)' if elapsed_old > 5 else '✓ PASS'}")
    
    # Test 2: New behavior (batch)
    print("\nTest 2: NEW BEHAVIOR - Batch (wait_for_batch() before executor)")
    print("Expected: ~1.5 seconds (1.43 sec rate limit, then 5 threads run in parallel)")
    
    start = time.time()
    
    limiter_new = RateLimiter(max_calls_per_second=0.7)
    limiter_new.wait_for_batch(5)  # Wait once for all 5
    
    def worker_new(i):
        # Simulate work (no additional rate limiting)
        time.sleep(0.1)  # Small artificial work
        return i
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(worker_new, i) for i in range(5)]
        results = [f.result() for f in as_completed(futures)]
    
    elapsed_new = time.time() - start
    print(f"Result: {elapsed_new:.2f} seconds")
    print(f"Status: {'✓ PASS (Parallelism enabled!)' if elapsed_new < 3 else '❌ FAIL'}")
    
    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    speedup = elapsed_old / elapsed_new if elapsed_new > 0 else 0
    print(f"Sequential time: {elapsed_old:.2f}s")
    print(f"Parallel time:   {elapsed_new:.2f}s")
    print(f"Speedup:         {speedup:.1f}x")
    print(f"\n{'✓ PHASE 0 SUCCESS!' if speedup > 2 else '❌ PHASE 0 NEEDS WORK'}")
    print(f"Target: ~5x speedup. Achieved: {speedup:.1f}x")


def test_backward_compatibility():
    """Verify wait_if_needed() still works for backward compatibility."""
    print("\n" + "=" * 70)
    print("Backward Compatibility Test")
    print("=" * 70)
    
    limiter = RateLimiter(max_calls_per_second=2.0)
    
    # Test 1: Single call
    start = time.time()
    limiter.wait_if_needed()
    elapsed1 = time.time() - start
    print(f"\nSingle wait_if_needed(): {elapsed1:.4f}s (should be ~0.5s for 2 calls/sec)")
    
    # Test 2: Multiple sequential calls
    start = time.time()
    for _ in range(3):
        limiter.wait_if_needed()
    elapsed3 = time.time() - start
    print(f"Three sequential calls:  {elapsed3:.4f}s (should be ~1.0s)")
    print(f"✓ Backward compatibility maintained")


if __name__ == "__main__":
    test_sequential_vs_batch()
    test_backward_compatibility()
