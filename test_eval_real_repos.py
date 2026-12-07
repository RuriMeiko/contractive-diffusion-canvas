"""Unit test for real-repo zero-shot topology benchmark (`eval_real_repos.py`)."""
import os

from eval_real_repos import sample_repo_tasks


def test_sample_real_repo_tasks():
    here = os.path.dirname(os.path.abspath(__file__))
    tasks = sample_repo_tasks("loopdiff-lab", here, max_tasks=5, seed=42)
    assert len(tasks) > 0
    for t in tasks:
        assert t["nodes"] >= 20
        assert t["n_pos"] >= 3
        assert t["node"].shape[0] == t["nodes"]
        assert t["target"].shape[0] == t["nodes"]
