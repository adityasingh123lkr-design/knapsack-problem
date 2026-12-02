"""Optimal item selection using 0/1 Knapsack (Bottom-Up, Top-Down, Brute Force)
and Fractional Knapsack (Greedy by Profit/Weight Ratio).
"""

from functools import lru_cache
import time


def knapsack_brute_force(weights, values, capacity):
    """Naive exponential O(2^n) recursion for 0/1 Knapsack."""

    def helper(i, rem):
        if i == 0 or rem == 0:
            return 0
        if weights[i - 1] > rem:
            return helper(i - 1, rem)
        return max(
            helper(i - 1, rem),
            values[i - 1] + helper(i - 1, rem - weights[i - 1]),
        )

    return helper(len(weights), capacity)


def knapsack_top_down(weights, values, capacity):
    """Top-down memoized DP for 0/1 Knapsack returning (max_value, selected_indices)."""
    n = len(weights)

    @lru_cache(maxsize=None)
    def solve(i, rem):
        if i == 0 or rem == 0:
            return 0
        if weights[i - 1] > rem:
            return solve(i - 1, rem)
        return max(
            solve(i - 1, rem),
            values[i - 1] + solve(i - 1, rem - weights[i - 1]),
        )

    best_value = solve(n, capacity)

    selected = []
    rem = capacity
    for i in range(n, 0, -1):
        if solve(i, rem) != solve(i - 1, rem):
            selected.append(i - 1)
            rem -= weights[i - 1]
    selected.reverse()

    return best_value, selected


def knapsack_bottom_up(weights, values, capacity):
    """Bottom-up tabulation DP for 0/1 Knapsack returning (max_value, selected_indices, dp)."""
    n = len(weights)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        wt = weights[i - 1]
        val = values[i - 1]
        for w in range(capacity + 1):
            if wt <= w:
                dp[i][w] = max(dp[i - 1][w], val + dp[i - 1][w - wt])
            else:
                dp[i][w] = dp[i - 1][w]

    selected = []
    w = capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            selected.append(i - 1)
            w -= weights[i - 1]
    selected.reverse()

    return dp[n][capacity], selected, dp


def fractional_knapsack(profits, weights, capacity):
    """Greedy by profit/weight ratio for Fractional Knapsack -> O(n log n)."""
    n = len(profits)
    items = [(profits[i], weights[i], profits[i] / weights[i]) for i in range(n)]
    items.sort(key=lambda item: item[2], reverse=True)

    total_profit = 0.0
    remaining = capacity
    chosen = []

    for profit, weight, _ in items:
        if remaining <= 0:
            break
        if weight <= remaining:
            total_profit += profit
            remaining -= weight
            chosen.append((profit, weight, 1.0))
        else:
            fraction = remaining / weight
            total_profit += profit * fraction
            chosen.append((profit, weight, fraction))
            remaining = 0

    return total_profit, chosen


if __name__ == "__main__":
    # 1. 0/1 Knapsack: Bottom-Up vs. Top-Down vs. Brute Force
    values = [60, 100, 120]
    weights = [10, 20, 30]
    capacity = 50

    bf_val = knapsack_brute_force(weights, values, capacity)
    td_val, td_items = knapsack_top_down(weights, values, capacity)
    bu_val, bu_items, _ = knapsack_bottom_up(weights, values, capacity)

    print("=== 0/1 Knapsack (Values=[60, 100, 120], Weights=[10, 20, 30], M=50) ===")
    print(f"Brute Force : max value = {bf_val}")
    print(f"Top-Down DP : max value = {td_val}, selected item indices = {td_items}")
    print(f"Bottom-Up DP: max value = {bu_val}, selected item indices = {bu_items}")

    # 2. Speed comparison on a larger 0/1 Knapsack instance
    bench_weights = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
    bench_values = [5, 7, 9, 11, 13, 15, 18, 20, 22, 24, 27, 29, 31, 33, 36, 38, 40, 42, 45, 48]
    bench_capacity = 100

    t0 = time.perf_counter()
    bf_bench = knapsack_brute_force(bench_weights, bench_values, bench_capacity)
    bf_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    td_bench, _ = knapsack_top_down(bench_weights, bench_values, bench_capacity)
    td_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    bu_bench, _, _ = knapsack_bottom_up(bench_weights, bench_values, bench_capacity)
    bu_time = time.perf_counter() - t0

    print("\n=== 0/1 Knapsack Speed Comparison (20 items, M=100) ===")
    print(f"Brute Force : value={bf_bench}, time={bf_time:.6f}s")
    print(f"Top-Down DP : value={td_bench}, time={td_time:.6f}s")
    print(f"Bottom-Up DP: value={bu_bench}, time={bu_time:.6f}s")

    # 3. Fractional Knapsack (Greedy by Ratio) from PDF worked examples
    print("\n=== Fractional Knapsack (Worked Example: M=20) ===")
    total, chosen = fractional_knapsack([25, 24, 15], [18, 15, 10], 20)
    print(f"Maximum profit: {total}")
    for p, w, frac in chosen:
        print(f"  profit={p:<3} weight={w:<3} fraction taken={frac:.2f}")

    print("\n=== Fractional Knapsack (Try It Yourself: M=50) ===")
    total2, chosen2 = fractional_knapsack([60, 100, 120], [10, 20, 30], 50)
    print(f"Maximum profit: {total2}")
    for p, w, frac in chosen2:
        print(f"  profit={p:<3} weight={w:<3} fraction taken={frac:.2f}")
