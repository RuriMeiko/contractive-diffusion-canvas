"""Maze data for the loop-diffusion vs autoregressive experiment.

A maze with n x n cells lives on a (2n+1) x (2n+1) grid. Cell (i, j) sits at grid
(2i+1, 2j+1); grid cells between two maze cells are either wall or open corridor.

Every sample has a UNIQUE shortest path (rejection sampling), so both models have a
single correct answer:
  * loop-diffusion model: output canvas = grid with path cells set to 1 (image-like)
  * AR model:             output = move sequence U/D/L/R, one grid step per move

Replan samples simulate an agent that already walked a prefix of its plan when a new
wall appears on the remaining route. The prefix is fixed ("committed"); the model must
fill in the rest: inpainting for the canvas model, continuation for the AR model.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np

WALL, FREE, START, GOAL, CUR = 0, 1, 2, 3, 4
N_TYPES = 5
MOVES = {(-1, 0): 0, (1, 0): 1, (0, -1): 2, (0, 1): 3}  # U D L R
DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def gen_maze(n: int, rng: np.random.Generator, braid: float) -> np.ndarray:
    """Return a bool grid (True = open) of a DFS-backtracker maze, then remove a
    fraction `braid` of the remaining internal walls to create loops."""
    G = 2 * n + 1
    open_ = np.zeros((G, G), dtype=bool)
    seen = np.zeros((n, n), dtype=bool)
    stack = [(int(rng.integers(n)), int(rng.integers(n)))]
    seen[stack[0]] = True
    open_[2 * stack[0][0] + 1, 2 * stack[0][1] + 1] = True
    while stack:
        i, j = stack[-1]
        nbrs = [(i + di, j + dj) for di, dj in DELTAS
                if 0 <= i + di < n and 0 <= j + dj < n and not seen[i + di, j + dj]]
        if not nbrs:
            stack.pop()
            continue
        ni, nj = nbrs[int(rng.integers(len(nbrs)))]
        seen[ni, nj] = True
        open_[2 * ni + 1, 2 * nj + 1] = True
        open_[i + ni + 1, j + nj + 1] = True  # corridor between the two cells
        stack.append((ni, nj))
    if braid > 0:
        walls = [(r, c) for r in range(1, G - 1) for c in range(1, G - 1)
                 if not open_[r, c] and (r % 2) != (c % 2)]
        k = int(round(braid * len(walls)))
        for idx in rng.permutation(len(walls))[:k]:
            open_[walls[idx]] = True
    return open_


def unique_shortest_path(open_: np.ndarray, src, dst):
    """BFS with shortest-path counting (capped at 2). Returns the path as a list of
    grid coords if exactly one shortest path exists, else None."""
    G = open_.shape[0]
    dist = np.full((G, G), -1, dtype=np.int32)
    cnt = np.zeros((G, G), dtype=np.int8)
    dist[src] = 0
    cnt[src] = 1
    q = deque([src])
    while q:
        r, c = q.popleft()
        for dr, dc in DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < G and 0 <= nc < G and open_[nr, nc]:
                if dist[nr, nc] == -1:
                    dist[nr, nc] = dist[r, c] + 1
                    cnt[nr, nc] = cnt[r, c]
                    q.append((nr, nc))
                elif dist[nr, nc] == dist[r, c] + 1:
                    cnt[nr, nc] = min(2, cnt[nr, nc] + cnt[r, c])
    if dist[dst] == -1 or cnt[dst] != 1:
        return None
    path = [dst]
    cur = dst
    while cur != src:
        r, c = cur
        for dr, dc in DELTAS:
            p = (r + dr, c + dc)
            if 0 <= p[0] < G and 0 <= p[1] < G and dist[p] == dist[cur] - 1 and cnt[p] == 1:
                cur = p
                break
        path.append(cur)
    return path[::-1]


@dataclass
class Sample:
    types: np.ndarray    # (G, G) int8: WALL/FREE/START/GOAL/CUR
    target: np.ndarray   # (G, G) int8: 1 on path cells
    clamp: np.ndarray    # (G, G) bool: committed prefix cells (replan only)
    moves: list          # full move sequence from start (ints 0..3)
    k: int               # number of moves already committed (0 for plain samples)


def make_sample(n: int, rng: np.random.Generator, braid: float, replan: bool) -> Sample:
    G = 2 * n + 1
    while True:
        open_ = gen_maze(n, rng, braid)
        a, b = rng.choice(n * n, size=2, replace=False)
        src = (2 * (a // n) + 1, 2 * (a % n) + 1)
        dst = (2 * (b // n) + 1, 2 * (b % n) + 1)
        P = unique_shortest_path(open_, src, dst)
        if P is None or len(P) < 5:
            continue
        k = 0
        if replan:
            # agent has walked P[0..k]; a new wall appears at P[j] further ahead
            k = int(rng.integers(1, max(2, len(P) // 2)))
            cands = [j for j in range(k + 2, len(P) - 1) if (P[j][0] % 2) != (P[j][1] % 2)]
            if not cands:
                continue
            j = cands[int(rng.integers(len(cands)))]
            open_ = open_.copy()
            open_[P[j]] = False
            rest = unique_shortest_path(open_, P[k], dst)
            if rest is None or set(rest[1:]) & set(P[:k + 1]):
                continue  # no route, ambiguous, or route walks back over the prefix
            P = P[:k] + rest
        types = np.where(open_, FREE, WALL).astype(np.int8)
        types[src] = START
        types[dst] = GOAL
        if replan:
            types[P[k]] = CUR
        target = np.zeros((G, G), dtype=np.int8)
        for p in P:
            target[p] = 1
        clamp = np.zeros((G, G), dtype=bool)
        for p in P[:k + 1] if replan else []:
            clamp[p] = True
        moves = [MOVES[(P[t + 1][0] - P[t][0], P[t + 1][1] - P[t][1])] for t in range(len(P) - 1)]
        return Sample(types, target, clamp, moves, k)


def _worker(args):
    n, count, braid, replan_frac, seed = args
    rng = np.random.default_rng(seed)
    return [make_sample(n, rng, braid, bool(rng.random() < replan_frac)) for _ in range(count)]


def make_pool(n: int, count: int, braid: float = 0.1, replan_frac: float = 0.3,
              seed: int = 0, procs: int = 12) -> dict:
    """Generate `count` samples for maze size n in parallel and pack them into arrays."""
    chunk = (count + procs - 1) // procs
    jobs = [(n, min(chunk, count - i * chunk), braid, replan_frac, seed * 1000 + i)
            for i in range(procs) if count - i * chunk > 0]
    with Pool(len(jobs)) as pool:
        samples = [s for part in pool.map(_worker, jobs) for s in part]
    G = 2 * n + 1
    max_moves = G * G
    moves = np.full((len(samples), max_moves), -1, dtype=np.int16)
    for i, s in enumerate(samples):
        moves[i, :len(s.moves)] = s.moves
    return {
        "n": n,
        "types": np.stack([s.types for s in samples]),
        "target": np.stack([s.target for s in samples]),
        "clamp": np.stack([s.clamp for s in samples]),
        "moves": moves,
        "k": np.array([s.k for s in samples], dtype=np.int16),
    }
