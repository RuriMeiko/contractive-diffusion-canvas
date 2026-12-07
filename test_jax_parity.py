"""JAX trainer's model == models.py (same weights -> same outputs)."""
import jax, jax.numpy as jnp, numpy as np, torch
import jax_train as J
from models import LoopDiff, ARModel
from data import make_sample
from common import ar_batch

def to_torch(params, model):
    sd = {k: torch.from_numpy(v) for k, v in J.flatten_torch(jax.device_get(params)).items()}
    missing = set(model.state_dict()) ^ set(sd)
    assert not missing, missing
    model.load_state_dict(sd)
    return model.eval()

def test_loop_parity():
    p = J.init_loop(jax.random.key(0), 48)
    m = to_torch(p, LoopDiff(d=48, heads=2))
    rng = np.random.default_rng(0)
    s = [make_sample(4, rng, 0.1, False) for _ in range(3)]
    types = np.stack([x.types.reshape(-1) for x in s]).astype(np.int64)
    canvas = np.where(rng.random(types.shape) < 0.5, 2, np.stack([x.target.reshape(-1) for x in s])).astype(np.int64)
    G = 9; rows = np.tile(np.arange(G).repeat(G), (3, 1)) + 3; cols = np.tile(np.tile(np.arange(G), G), (3, 1)) + 1
    state = rng.standard_normal((3, 81, 48)).astype(np.float32) * 0.02
    for r in (1, 3, 6):
        lj = J.loop_step(p, jnp.array(types), jnp.array(canvas), jnp.array(rows), jnp.array(cols), jnp.array(state), r, heads=2)
        with torch.no_grad():
            lt, _ = m.step(*map(torch.from_numpy, (types, canvas, rows, cols)), torch.from_numpy(state), r=r)
        np.testing.assert_allclose(np.asarray(lj), lt.numpy(), atol=0.05, rtol=0.05)

def test_ar_parity_and_batch():
    p = J.init_ar(jax.random.key(1), 48, 2)
    m = to_torch(p, ARModel(d=48, heads=2, n_layers=2))
    rng = np.random.default_rng(0)
    from data import make_pool
    pool = make_pool(4, 24, procs=2, seed=3)
    arr = J.ar_arrays(pool)
    tok, rows, cols, lmask, _ = ar_batch(pool, np.arange(24), "cpu", rng, offset=False, fixed_len=arr["tokens"].shape[1])
    np.testing.assert_array_equal(arr["tokens"], tok.numpy())
    np.testing.assert_array_equal(arr["rows"], rows.numpy())
    np.testing.assert_array_equal(arr["cols"], cols.numpy())
    np.testing.assert_array_equal(arr["lmask"], lmask.numpy())
    lj = J.ar_loss(p, None, jnp.array(tok.numpy()), jnp.array(rows.numpy()), jnp.array(cols.numpy()), jnp.array(lmask.numpy()), heads=2)
    from common import ar_loss
    with torch.no_grad():
        lt = ar_loss(m, tok, rows, cols, lmask, tok == ARModel.PAD)
    assert abs(float(lj) - float(lt)) < 0.02, (float(lj), float(lt))

def test_loop_loss_grad_runs():
    p = J.init_loop(jax.random.key(0), 48)
    rng = np.random.default_rng(1)
    s = [make_sample(4, rng, 0.1, True) for _ in range(2)]
    a = lambda f: jnp.array(np.stack([getattr(x, f).reshape(-1) for x in s]))
    G = 9; rows = jnp.tile(jnp.arange(G).repeat(G), (2, 1)); cols = jnp.tile(jnp.tile(jnp.arange(G), G), (2, 1))
    f = jax.jit(lambda p, k: jax.value_and_grad(J.loop_loss)(p, k, a("types").astype(jnp.int32), a("target").astype(jnp.int32), a("clamp"), rows, cols, 2, 48))
    for seed in range(3):
        l, g = f(p, jax.random.key(seed))
        assert np.isfinite(float(l)) and all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(g))

def test_local_loop_parity():
    p = J.init_loop(jax.random.key(2), 48)
    m = to_torch(p, LoopDiff(d=48, heads=2, radius=1))
    rng = np.random.default_rng(0)
    s = [make_sample(4, rng, 0.1, False) for _ in range(2)]
    types = np.stack([x.types.reshape(-1) for x in s]).astype(np.int64)
    canvas = np.where(rng.random(types.shape) < 0.5, 2, np.stack([x.target.reshape(-1) for x in s])).astype(np.int64)
    G = 9; rows = np.tile(np.arange(G).repeat(G), (2, 1)); cols = np.tile(np.tile(np.arange(G), G), (2, 1))
    state = rng.standard_normal((2, 81, 48)).astype(np.float32) * 0.02
    for r in (2, 7):
        lj = J.loop_step(p, jnp.array(types), jnp.array(canvas), jnp.array(rows), jnp.array(cols), jnp.array(state), r, heads=2, radius=1)
        with torch.no_grad():
            lt, _ = m.step(*map(torch.from_numpy, (types, canvas, rows, cols)), torch.from_numpy(state), r=r)
        np.testing.assert_allclose(np.asarray(lj), lt.numpy(), atol=0.05, rtol=0.05)
