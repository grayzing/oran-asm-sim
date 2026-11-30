"""tools/convert_checkpoint.py: old 5-command VDN / GNN-VDN modules -> 4-command ones."""
import os
import pickle
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("ray.rllib")

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from ray.rllib.core.columns import Columns  # noqa: E402
from ray.rllib.core.rl_module.rl_module import RLModule  # noqa: E402

from oran_asm_sim.graph_env import ObsLayout  # noqa: E402
from oran_asm_sim.vdn import DRQNModule, GraphDRQNModule  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import convert_checkpoint as cc  # noqa: E402

MC = dict(double_q=True, dueling=True, epsilon=0.0, fc_dim=8, rnn_dim=8, max_seq_len=6)


def _old_graph(thpt=True):
    lay = ObsLayout(max_ues=4, ue_dim=6, oru_dim=(2 + 3 if thpt else 2) + 9 * 3, max_neighbors=2,
                    has_shared_copy=True)
    return GraphDRQNModule(observation_space=gym.spaces.Box(-1, 2, (lay.obs_dim,), np.float32),
                           action_space=gym.spaces.MultiDiscrete([5] * 3),
                           model_config=dict(MC, enc_dim=8, obs_layout=lay.to_dict(), message_passing=True))


def _old_pooled():
    return DRQNModule(observation_space=gym.spaces.Box(-1, 2, (3 * 25,), np.float32),
                      action_space=gym.spaces.MultiDiscrete([5] * 3), model_config=dict(MC))


def _old_obs(spec, n):
    x = torch.rand(n, 1, spec.old_obs_dim) * 2 - 0.5
    x[..., spec.obs_drop] = 0.0                                # SM4 was never the command in force
    if spec.graph:                                             # binary UE masks
        lay = spec.old_layout
        K, F, L = lay.max_ues, lay.ue_dim, lay.local_dim
        starts = [0, L] + [2 * L + lay.max_neighbors + m * L for m in range(lay.max_neighbors)]
        for s in starts:
            x[..., s + K * F:s + K * F + K] = (torch.rand(n, 1, K) < 0.6).float()
        x[..., 2 * L:2 * L + lay.max_neighbors] = torch.tensor([1.0, -1.0])
    return x


@pytest.mark.parametrize("make", [_old_graph, lambda: _old_graph(thpt=False), _old_pooled])
def test_convert_preserves_q_values_of_remaining_commands(make, tmp_path):
    old = make()
    old.make_target_networks()
    with torch.no_grad():                                      # distinct target weights
        for p in old._target_net.parameters():
            p.add_(0.1 * torch.randn_like(p))
    src = tmp_path / "old"
    old.save_to_path(str(src))
    spec = cc.convert(str(src))                                # in place on the copy
    new = RLModule.from_checkpoint(str(src))
    new.make_target_networks()
    new.set_state(pickle.load(open(src / "module_state.pkl", "rb")))

    assert new.action_space == gym.spaces.MultiDiscrete([4] * 3)
    assert new.observation_space.shape == (spec.new_obs_dim,)
    # one cmd4 column per sector, in every local-observation block (own, own_shared, M neighbours)
    n_blocks = 2 + spec.old_layout.max_neighbors if spec.graph else 1
    assert spec.old_obs_dim - spec.new_obs_dim == 3 * n_blocks
    if spec.graph:
        assert new.net.lay.oru_dim == spec.old_layout.oru_dim - 3
        assert new.net.lay.obs_dim == spec.new_obs_dim
    x_old = _old_obs(spec, 5)
    x_new = torch.as_tensor(np.delete(x_old.numpy(), spec.obs_drop, axis=-1))
    with torch.no_grad():
        for f in ("compute_q_values", "forward_target"):
            qo = getattr(old, f)({Columns.OBS: x_old})["qf_preds"]
            qn = getattr(new, f)({Columns.OBS: x_new})["qf_preds"]
            assert qn.shape == qo.shape[:-1] + (4,)
            assert torch.allclose(qo[..., :4], qn, atol=1e-6)


def test_already_converted_is_refused(tmp_path):
    m = _old_pooled()
    m.make_target_networks()
    m.save_to_path(str(tmp_path / "m"))
    cc.convert(str(tmp_path / "m"))
    with pytest.raises(SystemExit, match="already"):
        cc.convert(str(tmp_path / "m"))
