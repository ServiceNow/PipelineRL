"""Weight-decay grouping in pipelinerl.finetune.optim (issue #147).

Runs on CPU with tiny randomly initialised models; nothing is downloaded.
"""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from pipelinerl.finetune.optim import get_grouped_params, get_optimizer

TINY = dict(
    vocab_size=64,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=8,
)


def _names(model, params):
    by_id = {id(p): n for n, p in model.named_parameters()}
    return {by_id[id(p)] for p in params}


@pytest.fixture(params=["llama", "qwen3"])
def model(request):
    torch.manual_seed(0)
    if request.param == "llama":
        return LlamaForCausalLM(LlamaConfig(**TINY))
    return Qwen3ForCausalLM(Qwen3Config(**TINY))


def test_norm_weights_are_not_decayed(model):
    with_wd, without_wd = get_grouped_params(model, weight_decay=0.1)
    decayed = _names(model, with_wd["params"])
    not_decayed = _names(model, without_wd["params"])

    norm_names = {n for n in dict(model.named_parameters()) if "norm" in n}
    assert norm_names, "fixture should contain norm parameters"
    assert norm_names <= not_decayed
    assert not (norm_names & decayed)
    assert without_wd["weight_decay"] == 0.0
    assert with_wd["weight_decay"] == 0.1


def test_matrix_weights_are_still_decayed(model):
    with_wd, without_wd = get_grouped_params(model, weight_decay=0.1)
    decayed = _names(model, with_wd["params"])
    matrices = {n for n, p in model.named_parameters() if p.ndim == 2}
    assert matrices <= decayed
    # every parameter lands in exactly one group
    assert len(with_wd["params"]) + len(without_wd["params"]) == len(list(model.parameters()))


def test_qwen3_qk_norm_is_not_decayed():
    model = Qwen3ForCausalLM(Qwen3Config(**TINY))
    _, without_wd = get_grouped_params(model, weight_decay=0.1)
    not_decayed = _names(model, without_wd["params"])
    assert "model.layers.0.self_attn.q_norm.weight" in not_decayed
    assert "model.layers.0.self_attn.k_norm.weight" in not_decayed


def test_classic_layernorm_and_bias_still_excluded():
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4)
            self.LayerNorm = torch.nn.LayerNorm(4)

    model = Block()
    with_wd, without_wd = get_grouped_params(model, weight_decay=0.1)
    assert _names(model, with_wd["params"]) == {"proj.weight"}
    assert _names(model, without_wd["params"]) == {"proj.bias", "LayerNorm.weight", "LayerNorm.bias"}


def test_adamw_step_leaves_norm_weights_untouched_without_grad_signal(model):
    """With zero gradients, AdamW only applies decoupled weight decay: norm gains must stay at 1."""
    optimizer = get_optimizer("adamw_torch", model, learning_rate=1e-1, weight_decay=0.5)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    norm_before = {n: p.detach().clone() for n, p in model.named_parameters() if "norm" in n}
    optimizer.step()
    for n, p in model.named_parameters():
        if n in norm_before:
            torch.testing.assert_close(p, norm_before[n])
