import numpy as np
from canvas import gen_add_task, gen_deps_task, gen_maze_task, make_set, K, E_SELF, E_PAD, N_SUM, N_ADIG, N_BDIG

def test_add_targets_are_correct_sums():
    rng = np.random.default_rng(0)
    for n in (1, 5, 30):
        node, nb, nt, tg = gen_add_task(rng, n)
        a = [int(x) - N_ADIG for x in node[:n]]; b = [int(x) - N_BDIG for x in node[n:2*n]]
        val = lambda ds: sum(d * 10**i for i, d in enumerate(ds))
        assert val([int(x) for x in tg[2*n:]]) == val(a) + val(b)
        assert (tg[:2*n] == -1).all() and (node[2*n:] == N_SUM).all()

def test_deps_targets_are_ancestor_closure():
    rng = np.random.default_rng(1)
    for V in (8, 40, 300):
        node, nb, nt, tg = gen_deps_task(rng, V)
        # recompute: ancestors = nodes from which target reachable along SUCC edges
        t = int(np.argmax(node == 41))
        succ = {i: [int(nb[i, k]) for k in range(K) if nt[i, k] == 12] for i in range(V)}
        anc = {i for i in range(V) if i == t}
        changed = True
        while changed:
            changed = False
            for i in range(V):
                if i not in anc and any(j in anc for j in succ[i]):
                    anc.add(i); changed = True
        assert set(np.flatnonzero(tg == 1)) == anc

def test_maze_graph_and_padding():
    rng = np.random.default_rng(2)
    node, nb, nt, tg = gen_maze_task(rng, 5)
    assert (nt[:, 0] == E_SELF).all() and (nb[:, 0] == np.arange(len(node))).all()
    assert tg.sum() >= 5 and set(np.unique(tg)) <= {0, 1}
    ds = make_set("add", [3, 4], 20, seed=0, procs=2, pad_to=20)
    assert ds["node"].shape == (20, 20) and ds["nbr"].shape == (20, 20, K)
    pad = ds["target"] == -1
    assert (ds["nbr"][..., 0] == np.arange(20)).all()
