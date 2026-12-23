"""Inspect a tiny nanochat GPT forward pass on CPU; no training."""
import sys
from pathlib import Path

# Allow running this file from the repository root without installing nanochat.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["NANOCHAT_DTYPE"] = "float32"

import torch
from nanochat.gpt import GPT, GPTConfig


def main():
    torch.manual_seed(42)
    config = GPTConfig(
        sequence_len=16,
        vocab_size=256,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=64,
        window_pattern="L",
    )
    model = GPT(config)
    model.init_weights()
    model.eval()

    # The same prefix, followed by different subsequent tokens.
    inputs = torch.tensor([[1, 2, 3, 4], [1, 2, 9, 8]])
    targets = torch.tensor([[2, 3, 4, 5], [2, 9, 8, 7]])

    with torch.inference_mode():
        logits = model(inputs)
        loss = model(inputs, targets)

    print("input:", tuple(inputs.shape))
    print("logits:", tuple(logits.shape))
    print("cross-entropy:", round(loss.item(), 4))
    assert logits.shape == (2, 4, 256)
    torch.testing.assert_close(logits[0, :2], logits[1, :2])
    print("Causal prefix check passed")

    # The upstream initializes attention output projections to zero.
    # Give them nonzero weights so the next check exercises attention itself.
    with torch.no_grad():
        for block in model.transformer.h:
            torch.nn.init.normal_(block.attn.c_proj.weight, std=0.05)
        changed_logits = model(inputs)
        different_prefix = model(torch.tensor([[9, 2, 3, 4]]))

    torch.testing.assert_close(changed_logits[0, :2], changed_logits[1, :2])
    assert not torch.allclose(changed_logits[0, -1], different_prefix[0, -1])
    print("Active attention causal check passed")


if __name__ == "__main__":
    main()

