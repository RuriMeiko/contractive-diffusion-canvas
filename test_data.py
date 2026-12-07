import numpy as np
import torch

from data import CUR, DELTAS, GOAL, START, WALL, make_sample, unique_shortest_path
from models import ARModel, LoopDiff


def walk(types, moves, start):
    pos, cells = start, [start]
    for m in moves:
        dr, dc = DELTAS[m]
        pos = (pos[0] + dr, pos[1] + dc)
        assert types[pos] != WALL, "path walks into a wall"
        cells.append(pos)
    return cells


def test_plain_samples_are_unique_shortest_paths():
    rng = np.random.default_rng(1)
    for n in (4, 5, 7):
        for _ in range(50):
            s = make_sample(n, rng, braid=0.1, replan=False)
            start = tuple(np.argwhere(s.types == START)[0])
            goal = tuple(np.argwhere(s.types == GOAL)[0])
            cells = walk(s.types, s.moves, start)
            assert cells[-1] == goal
            assert len(set(cells)) == len(cells)
            assert set(map(tuple, np.argwhere(s.target == 1))) == set(cells)
            ref = unique_shortest_path(s.types != WALL, start, goal)
            assert ref == cells
            assert s.k == 0 and not s.clamp.any()


def test_replan_samples_keep_prefix_and_reroute_shortest():
    rng = np.random.default_rng(2)
    for _ in range(50):
        s = make_sample(5, rng, braid=0.1, replan=True)
        start = tuple(np.argwhere(s.types == START)[0])
        goal = tuple(np.argwhere(s.types == GOAL)[0])
        cur = tuple(np.argwhere(s.types == CUR)[0])
        cells = walk(s.types, s.moves, start)
        assert cells[s.k] == cur and cells[-1] == goal
        assert set(map(tuple, np.argwhere(s.clamp))) == set(cells[: s.k + 1])
        assert unique_shortest_path(s.types != WALL, cur, goal) == cells[s.k:]
        assert set(map(tuple, np.argwhere(s.target == 1))) == set(cells)


def test_models_forward_shapes():
    B, L = 2, 121
    rows = torch.arange(11).repeat_interleave(11)[None].expand(B, -1)
    cols = torch.arange(11).repeat(11)[None].expand(B, -1)
    m = LoopDiff(d=48, heads=2)
    types = torch.randint(0, 5, (B, L))
    canvas = torch.randint(0, 3, (B, L))
    logits, s = m.step(types, canvas, rows, cols, m.init_state(B, L, "cpu"), r=3, grad_iters=2)
    assert logits.shape == (B, L, 2) and s.shape == (B, L, 48)
    logits.sum().backward()
    ar = ARModel(d=48, heads=2, n_layers=2)
    out = ar(torch.randint(0, ARModel.VOCAB, (B, L)), rows, cols,
             key_pad=torch.zeros(B, L, dtype=torch.bool))
    assert out.shape == (B, L, ARModel.VOCAB)
