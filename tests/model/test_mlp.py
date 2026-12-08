import dataclasses

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP as HFMLP

from folio.model.config import tiny_config
from folio.model.mlp import Qwen2MLP


def test_silu_values():
    x = torch.tensor([-2.0, 0.0, 1.0, 3.0])
    torch.testing.assert_close(
        F.silu(x), torch.tensor([-0.2384, 0.0, 0.7311, 2.8577]), atol=1e-4, rtol=0
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_matches_hf_mlp(dtype):
    torch.manual_seed(0)
    cfg = tiny_config()
    ours = Qwen2MLP(cfg)
    ref = HFMLP(Qwen2Config(hidden_size=cfg.hidden_size, intermediate_size=cfg.intermediate_size))
    ref.load_state_dict(ours.state_dict())
    ours, ref = ours.to(dtype), ref.to(dtype)
    x = torch.randn(5, cfg.hidden_size, dtype=dtype)
    with torch.no_grad():
        assert torch.equal(ours(x), ref(x))


def test_param_count_real_dims():
    cfg = dataclasses.replace(tiny_config(), hidden_size=896, intermediate_size=4864)
    with torch.device("meta"):  # shapes only: no memory is allocated for the weights
        mlp = Qwen2MLP(cfg)
    assert sum(p.numel() for p in mlp.parameters()) == 13_074_432
