"""Known-answer tests (CPU is enough): Pythia readout position, sampling of new rows, adding vocabulary leaves old words unchanged, random-initialization scale."""
import numpy as np
import torch
from transformers import AutoTokenizer, GPTNeoXForCausalLM

from plm import BOS_ID, DOT_ID, IS_ID, N_TOK, SNAP, Reader, RowSampler, readout, set_vocab

tok = AutoTokenizer.from_pretrained(SNAP)
assert tok.encode(" is") == [IS_ID] and tok.encode(".") == [DOT_ID] and tok.encode("<|endoftext|>") == [BOS_ID]
assert len(tok) == N_TOK
m = GPTNeoXForCausalLM.from_pretrained(SNAP, dtype=torch.float32)
m.eval()
reader = Reader(m)
ids = torch.tensor([[BOS_ID, 1000, IS_ID]])
with torch.no_grad():
    out = m(ids, output_hidden_states=True)
pre = reader.cap["x"]
# 1. The hook gets the last-layer output before the final LN: LN(hook) equals the last HF hidden_states and reproduces the logits
assert not torch.allclose(pre, out.hidden_states[-1])
assert torch.allclose(m.gpt_neox.final_layer_norm(pre), out.hidden_states[-1], atol=1e-5)
assert torch.allclose(m.lm_head(m.gpt_neox.final_layer_norm(pre)), out.logits, atol=1e-3)
print("readout position ok")

# 2. Empirical mean and covariance of the new rows are close to the target distribution
base_in = m.gpt_neox.embed_in.weight.detach().clone()
base_out = m.lm_head.weight.detach().clone()
s = RowSampler(base_in)
X = s.sample(20000, torch.Generator().manual_seed(0)).double()
mu = base_in[:N_TOK].double().mean(0)
cov = torch.cov(base_in[:N_TOK].double().T, correction=0)
# sampling error of the whole covariance matrix is about sqrt(d/n)~0.2, not suitable for a direct comparison; compare variances along a few directions instead (sampling error about sqrt(2/n)~1%)
evals, evecs = torch.linalg.eigh(cov)
U = torch.cat([evecs[:, -5:], torch.nn.functional.normalize(torch.randn(768, 5, dtype=torch.float64), dim=0)], 1)
ratio = (((X - X.mean(0)) @ U).var(0, correction=0) / torch.einsum("di,de,ei->i", U, cov, U))
print("mean err", float((X.mean(0) - mu).abs().max()), "variance ratios", [round(float(v), 3) for v in ratio])
assert float((ratio - 1).abs().max()) < 0.05
# same generator seed -> same batch of new rows
assert torch.equal(s.sample(5, torch.Generator().manual_seed(3)), s.sample(5, torch.Generator().manual_seed(3)))

# 3. After adding new words, logits and readout of old words are unchanged; the new word rows are the sampled rows
new_in, new_out = s.sample(7, torch.Generator().manual_seed(1)), RowSampler(base_out).sample(7, torch.Generator().manual_seed(2))
set_vocab(m, base_in, base_out, new_in, new_out)
with torch.no_grad():
    out2 = m(ids)
assert torch.allclose(out2.logits[..., :base_out.shape[0]], out.logits, atol=1e-4)
assert torch.equal(m.gpt_neox.embed_in.weight[-7:], new_in) and torch.equal(m.lm_head.weight[-7:], new_out)
assert torch.equal(m.gpt_neox.embed_in.weight[:base_in.shape[0]], base_in)
pre_s, post_s, logp = readout(m, reader, np.arange(3) + 50304, np.arange(4) + 50307)
assert pre_s.shape == (3, 768) and logp.shape == (3, 4)
print("vocab extension ok")

# 4. Random initialization: weight std ~ 0.02
torch.manual_seed(0)
r = GPTNeoXForCausalLM(m.config.__class__.from_dict({**m.config.to_dict(), "vocab_size": 50304}))
print("random init std", float(r.gpt_neox.layers[3].mlp.dense_h_to_4h.weight.std()),
      float(r.gpt_neox.embed_in.weight.std()), float(r.lm_head.weight.std()))
assert abs(float(r.gpt_neox.layers[3].mlp.dense_h_to_4h.weight.std()) - 0.02) < 0.002
print("all ok")
