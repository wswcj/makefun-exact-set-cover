#!/usr/bin/env python3
"""Exact Set Cover benchmark solver (standard library only, no network).

Input (stdin):  T, then per case "U M" followed by M lines, each starting
with k followed by k element indices in [0, U-1].
Output: one integer per case -- the minimum number of subsets needed to
cover {0..U-1}, or -1 if impossible.

Method: bitmask branch-and-bound.
  * dominated subsets (subset of another) are discarded up front;
  * a greedy cover gives the initial upper bound;
  * essential subsets (sole cover of some element) are forced;
  * branching picks the uncovered element with the fewest covering
    subsets, and dominated branches are skipped;
  * lower bounds: ceil(uncovered / largest subset) and a packing bound
    (a set of uncovered elements no two of which share a subset);
  * memoisation on the uncovered mask.
"""

import sys

sys.setrecursionlimit(10000)


def greedy_cover(full, masks):
    """Size of a greedy cover of `full`, or a large number if impossible."""
    uncovered = full
    count = 0
    while uncovered:
        best_gain = 0
        best_mask = 0
        for m in masks:
            gain = (m & uncovered).bit_count()
            if gain > best_gain:
                best_gain = gain
                best_mask = m
        if best_gain == 0:
            return 10 ** 9
        uncovered &= ~best_mask
        count += 1
    return count


def solve_case(u, subsets):
    full = (1 << u) - 1
    if full == 0:
        return 0

    masks = []
    seen = set()
    for s in subsets:
        m = 0
        for e in s:
            if 0 <= e < u:
                m |= 1 << e
        if m and m not in seen:
            seen.add(m)
            masks.append(m)

    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1

    # Drop dominated subsets: if A <= B, some optimal solution avoids A.
    masks.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        dominated = False
        for k in kept:
            if m & ~k == 0:
                dominated = True
                break
        if not dominated:
            kept.append(m)
    masks = kept

    # covering[e] = indices of subsets containing element e.
    covering = [[] for _ in range(u)]
    for idx, m in enumerate(masks):
        mm = m
        while mm:
            lsb = mm & -mm
            covering[lsb.bit_length() - 1].append(idx)
            mm ^= lsb

    covering_mask = [0] * u
    for e in range(u):
        cm = 0
        for idx in covering[e]:
            cm |= 1 << idx
        covering_mask[e] = cm

    # conflict[e] = union of all subsets covering e (for the packing bound:
    # elements outside conflict[e] share no subset with e).
    conflict = [0] * u
    for e in range(u):
        c = 0
        for idx in covering[e]:
            c |= masks[idx]
        conflict[e] = c

    best = [greedy_cover(full, masks)]
    memo = {}
    degree = [len(c) for c in covering]

    def search(uncovered, depth, masks=masks, covering=covering,
               conflict=conflict, degree=degree, memo=memo, best=best):
        if not uncovered:
            if depth < best[0]:
                best[0] = depth
            return
        # Sets we may still use and beat the incumbent.
        room = best[0] - depth - 1
        if room < 0:
            return
        bits = uncovered.bit_count()
        gains_all = sorted(
            ((m & uncovered).bit_count() for m in masks), reverse=True)
        # Even the `room` widest subsets (ignoring overlap) must cover
        # everything left, or this branch cannot beat the incumbent.
        if sum(gains_all[:room]) < bits:
            return
        # Packing bound: uncovered elements pairwise sharing no subset
        # each need a distinct subset.
        rest = uncovered
        packing = 0
        while rest:
            lsb = rest & -rest
            packing += 1
            if packing > room:
                return
            rest &= ~conflict[lsb.bit_length() - 1]
        prev = memo.get(uncovered)
        if prev is not None and prev <= depth:
            return
        memo[uncovered] = depth

        # Branch on the uncovered element with the fewest covering
        # subsets (degrees are static: subsets are never excluded).
        branch_e = -1
        branch_deg = 10 ** 9
        mm = uncovered
        while mm:
            lsb = mm & -mm
            e = lsb.bit_length() - 1
            mm ^= lsb
            d = degree[e]
            if d < branch_deg:
                branch_deg = d
                branch_e = e
                if d == 1:
                    break
        if branch_deg == 0:
            return

        # Widest coverage first; skip branches dominated by another
        # branch (both cover branch_e, so the wider is never worse).
        gains = sorted(
            (masks[i] & uncovered for i in covering[branch_e]),
            key=lambda g: -g.bit_count(),
        )
        tried = []
        for gain in gains:
            dominated = False
            for t in tried:
                if gain & ~t == 0:
                    dominated = True
                    break
            if dominated:
                continue
            tried.append(gain)
            search(uncovered & ~gain, depth + 1)

    search(full, 0)
    return best[0]


def run(data):
    if not data:
        return ""
    pos = 0
    t = data[pos]
    pos += 1
    out_lines = []
    for _ in range(t):
        if pos + 1 >= len(data):
            break
        u, m = data[pos], data[pos + 1]
        pos += 2
        subsets = []
        for _ in range(m):
            if pos >= len(data):
                subsets.append([])
                continue
            k = data[pos]
            pos += 1
            subsets.append(data[pos:pos + k])
            pos += k
        out_lines.append(str(solve_case(u, subsets)))
    return "\n".join(out_lines) + ("\n" if out_lines else "")


def main():
    # Grader mode: /input/<id>.in files are transformed into
    # /output/<id>.out. Otherwise read stdin and write stdout.
    import os
    names = []
    if os.path.isdir("/input"):
        names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open(os.path.join("/input", name), "rb") as fh:
                data = list(map(int, fh.read().split()))
            with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
                fh.write(run(data))
    else:
        sys.stdout.write(run(list(map(int, sys.stdin.buffer.read().split()))))


if __name__ == "__main__":
    main()
