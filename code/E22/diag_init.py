"""Descriptive: for two new-row covariances (1 and 1e-5), the logit scale of new vs old words at the is position and the initial loss before fine-tuning."""
import numpy as np
import torch
from transformers import GPTNeoXForCausalLM

from plm import BOS_ID, IS_ID, SNAP, RowSampler, set_vocab

m = GPTNeoXForCausalLM.from_pretrained(SNAP, dtype=torch.float32).eval()
bi, bo = m.gpt_neox.embed_in.weight.detach().clone(), m.lm_head.weight.detach().clone()
for scale in (1.0, 1e-5):
    si, so = RowSampler(bi, scale), RowSampler(bo, scale)
    n_new = 105
    set_vocab(m, bi, bo, si.sample(n_new, torch.Generator().manual_seed(1)), so.sample(n_new, torch.Generator().manual_seed(2)))
    ids = torch.stack([torch.full((20,), BOS_ID), 50304 + torch.arange(20), torch.full((20,), IS_ID)], 1)
    with torch.no_grad():
        lg = m(ids).logits[:, 2]
    old, new = lg[:, :50277], lg[:, 50304:50304 + n_new]
    lp = torch.log_softmax(lg, -1)
    print(f"cov_scale={scale}: old logits mean {old.mean():.1f} sd {old.std():.1f} max {old.max(1).values.mean():.1f} | "
          f"new logits mean {new.mean():.1f} sd {new.std():.1f} max {new.max(1).values.mean():.1f} | "
          f"mean log p(new term) {lp[:, 50304 + 100:50304 + 105].mean():.1f} | p(mass on new) {lp[:, 50304:].exp().sum(1).mean():.3f}")
