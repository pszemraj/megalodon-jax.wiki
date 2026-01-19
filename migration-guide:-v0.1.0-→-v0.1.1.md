# `megalodon-jax` migration guide: v0.1.0 → v0.1.1

This guide covers all user-visible and downstream-relevant changes between `megalodon-jax` v0.1.0 and v0.1.1, with concrete updates you should make in training, inference, and conversion pipelines.

v0.1.1 is not a cosmetic release. It formalizes mixed-precision semantics and bakes numerical-stability assumptions into the library. If you were making bf16 "work" in v0.1.0 by blanket-casting the entire model tree, stop: v0.1.1 is explicitly designed to prevent that failure mode.

---

## Executive summary

**What you must change (most users):**

- **Stop blanket-casting** the model tree to bf16. Use the new dtype policy fields on `MegalodonConfig`.
- Expect **loss to be fp32** by default (`softmax_dtype`), even when compute is bf16.
- Expect **some parameters to remain fp32** ("sensitive parameters"), even when you request bf16 (including in JAX→Torch export).
- If you call attention primitives directly, update for the new `accum_dtype` argument (positional calls can break).

**What you should adopt (recommended policy):**

- `param_dtype=float32` (master weights)
- `compute_dtype=bfloat16` (matmul operands / activations)
- `accum_dtype=float32` (GEMM + attention accumulation)
- `softmax_dtype=float32` (log-softmax + loss)

---

## What changed in v0.1.1

### 1) Explicit precision policy on `MegalodonConfig` (new fields)

v0.1.1 adds an explicit dtype/precision policy to `MegalodonConfig`:

- `param_dtype` (default `jnp.float32`): parameter _storage_
- `compute_dtype` (default `jnp.float32`): matmul/activation _compute_
- `accum_dtype` (default `jnp.float32`): GEMM/reduction _accumulation_
- `softmax_dtype` (default `jnp.float32`): softmax/log-softmax/loss dtype
- `gemm_backend` (default `"default"`): reserved (only `"default"` is implemented)

**New validation rules:**

- `float16` is rejected (use `float32` or `bfloat16`).
- `accum_dtype` must be at least as wide as `compute_dtype` (`bits(accum) >= bits(compute)`).
- `gemm_backend` must be `"default"`.

**Impact:**

- Any config (de)serialization code that assumes `MegalodonConfig` has only architectural fields may need updates.
- The library now supports a clean "AMP-style" setup without manual casting.

---

### 2) Sensitive parameters are forced to fp32

v0.1.1 enforces fp32 for parameters known to be numerically sensitive. This applies:

- at initialization,
- after loads,
- and during JAX→Torch export.

**Sensitive parameter set (enforced by `megalodon_jax.precision`):**

Per layer:

- ComplexEMA: `cema.alpha`, `cema.delta`, `cema.theta`, `cema.gamma_real`, `cema.gamma_imag`, `cema.omega`
- Per-head Q/K affine: `attn.gamma`, `attn.beta`
- TimestepNorm (when affine): `timenorm.weight`, `timenorm.bias`
- RMSNorm (when affine): `rmsnorm.gamma`
- FFN LayerNorm (when affine): `ffn.norm.weight`, `ffn.norm.bias`

Final norm:

- `norm.weight`, `norm.bias` (when affine)

**Impact:**

- "Everything bf16" checkpoints are no longer the default or the goal.
- If you previously tree-cast the model to bf16, you must either stop or repair sensitive params afterward.

---

### 3) Loss and softmax now follow `softmax_dtype`

`MegalodonForCausalLM.compute_loss()` now explicitly casts logits to `config.softmax_dtype` before `log_softmax`, and returns loss in that dtype.

Default behavior is **fp32 loss**, even when `compute_dtype=bfloat16`.

**Impact:**

- Any dtype assertions in training code must be updated.
- If you were using bf16 loss for some reason, you must opt in (`softmax_dtype=jnp.bfloat16`) and accept the stability tradeoff.

---

### 4) Attention primitives: new `accum_dtype` argument (positional calls can break)

The pure attention helpers changed:

- `attention_single_chunk(..., kv_mask=None, accum_dtype=jnp.float32, causal=True, ...)`
- `attention_multi_chunk(..., mask=None, accum_dtype=jnp.float32, dropout_rate=..., ...)`

In v0.1.0, `accum_dtype` did not exist.

**Impact:**

- If you call these functions directly and use positional args after `kv_mask`/`mask`, you may now be passing the wrong values.

**Fix:**

- Switch to keyword args (`causal=...`, `accum_dtype=...`).

---

### 5) Low-level matmul/linear ops now live in `megalodon_jax.ops` (new module)

v0.1.1 adds `megalodon_jax.ops`:

- `linear_3d(eqx.nn.Linear, x, compute_dtype, accum_dtype, gemm_backend)`
- `matmul_3d_weight(x, weight, compute_dtype, accum_dtype, gemm_backend)`

v0.1.0 had an internal helper `_linear_3d` in `layers/attention.py`; it is gone.

**Impact:**

- If you imported or copied `_linear_3d`, update to `ops.linear_3d`.
- If you implement custom projections or heads, you should use these helpers (or replicate their casting + `preferred_element_type`) so accumulation honors `accum_dtype`.
- `ops` also enforces `gemm_backend == "default"` and will raise `NotImplementedError` otherwise.

---

### 6) Layer constructors accept dtype-policy arguments (manual instantiation may break)

Core layers now carry dtype policy explicitly:

- `MegalodonAttention(..., param_dtype, compute_dtype, accum_dtype, gemm_backend, ...)`
- `NormalizedFFN(..., param_dtype, compute_dtype, accum_dtype, gemm_backend, ...)`

**Impact:**

- If you instantiate these layers directly (not via `MegalodonModel(config, ...)`), thread the dtype policy through.

---

### 7) Parameter storage now follows `param_dtype` at initialization

v0.1.1 initializes major parameter arrays using `config.param_dtype`:

- token embeddings: `eqx.nn.Embedding(..., dtype=config.param_dtype)`
- Linear layers (projections + LM head): `eqx.nn.Linear(..., dtype=param_dtype)`

**Impact:**

- Parameter dtype is no longer a proxy for compute dtype.
- A common and correct setup is fp32 weights + bf16 compute.

---

### 8) Rotary embedding math is fp32 internally

RoPE now:

- casts `start_index` to fp32,
- computes `cos/sin` in fp32,
- applies rotation in fp32,
- casts back to the original q/k dtype.

**Impact:**

- Expect small numeric differences vs v0.1.0 (typically improved stability).

---

### 9) Q/K per-head affine + RMS normalization are fp32 internally

The Q/K path in attention now explicitly does:

- per-head RMS normalization in fp32,
- gamma/beta affine in fp32,
- then casts Q/K back to `compute_dtype`.

Gamma/beta parameters themselves are stored in fp32.

---

### 10) Empty-input path dtype changed

When `B==0` or `L==0`, the model now returns zeros in `config.compute_dtype`.

- v0.1.0 used `self.embed.weight.dtype`.

**Impact:**

- If you have dtype-sensitive JIT signatures or tests that hit the empty path, update expectations.

---

### 11) Cache initialization defaults to `config.compute_dtype`

`init_cache(config, batch_size, dtype=None, ...)` now defaults the cache dtype to `config.compute_dtype`.

- Pass `dtype=jnp.float32` if you explicitly want fp32 KV buffers.

---

### 12) JAX→Torch conversion: sensitive params exported fp32; loads re-enforce

`convert_jax_to_torch(..., dtype=torch.bfloat16)` now:

- exports most weights in the requested dtype,
- but **forces sensitive parameters to fp32**.

`load_weights_from_torch` / `load_from_pretrained` also call `ensure_sensitive_param_dtype(...)` so sensitive parameters end up fp32 in JAX after load.

**Impact:**

- Cross-framework checkpoint comparisons should expect mixed dtypes.
- "All bf16 state dict" is no longer expected.

---

## Recommended dtype policy (best default)

This is the highest-leverage setup: fast bf16 compute with stable fp32 masters and fp32 reduction.

```python
import jax.numpy as jnp
from megalodon_jax import MegalodonConfig

config = MegalodonConfig(
    # ...architecture...
    param_dtype=jnp.float32,     # master weights
    compute_dtype=jnp.bfloat16,  # activations + GEMM operands
    accum_dtype=jnp.float32,     # GEMM + attention accumulation
    softmax_dtype=jnp.float32,   # log-softmax + loss
    gemm_backend="default",
)
```

If you change one thing, change this: **do not downcast sensitive params**. If you really need bf16 weights for memory, accept that the library will still keep sensitive parameters in fp32.

---

## Migration steps

### Step 1 --- Remove blanket casting and switch to config-driven precision

**v0.1.0 anti-pattern (stop doing this):**

```python
# DON'T
model = MegalodonForCausalLM(config, key=key)
model = jax.tree.map(lambda x: x.astype(jnp.bfloat16), model)
```

**v0.1.1 approach (do this):**

```python
import jax
import jax.numpy as jnp
from megalodon_jax import MegalodonConfig, MegalodonForCausalLM

config = MegalodonConfig(
    # ...
    param_dtype=jnp.float32,
    compute_dtype=jnp.bfloat16,
    accum_dtype=jnp.float32,
    softmax_dtype=jnp.float32,
)
model = MegalodonForCausalLM(config, key=jax.random.PRNGKey(0))
```

---

### Step 2 --- If you must cast a model tree, repair sensitive params afterward

```python
import jax
import jax.numpy as jnp
from megalodon_jax.precision import ensure_sensitive_param_dtype

model = jax.tree.map(
    lambda x: x.astype(jnp.bfloat16) if hasattr(x, "dtype") else x,
    model,
)
model = ensure_sensitive_param_dtype(model, dtype=jnp.float32)
```

If you need this frequently, your pipeline is fighting the library instead of using it.

---

### Step 3 --- Update loss dtype assumptions

`compute_loss()` returns `config.softmax_dtype`.

```python
loss = model.compute_loss(input_ids, labels)
assert loss.dtype == model.config.softmax_dtype
```

---

### Step 4 --- Update cache initialization expectations

Default cache dtype is now `config.compute_dtype`.

```python
from megalodon_jax.inference import init_cache

cache = init_cache(config, batch_size=bs)              # defaults to compute_dtype
cache_fp32 = init_cache(config, batch_size=bs, dtype=jnp.float32)  # force fp32
```

---

### Step 5 --- Update direct calls to attention primitives (if you have any)

Because `accum_dtype` was inserted into the signature, use keyword args.

```python
out = attention_single_chunk(q, k, v, kv_mask=mask, accum_dtype=jnp.float32, causal=True)
```

Same for `attention_multi_chunk(..., accum_dtype=..., ...)`.

---

### Step 6 --- Route custom projections through `megalodon_jax.ops`

If you have custom heads or projections, use the ops helpers so `accum_dtype` is respected.

```python
from megalodon_jax.ops import linear_3d, matmul_3d_weight

h = linear_3d(linear, x, config.compute_dtype, config.accum_dtype, config.gemm_backend)
logits = matmul_3d_weight(h, weight, config.compute_dtype, config.accum_dtype, config.gemm_backend)
```

---

### Step 7 --- Torch interop and config serialization

- JAX→Torch exports **sensitive params in fp32**, regardless of requested dtype.
- Torch→JAX loads reapply fp32 to sensitive params.

If you build another framework config (e.g., a HuggingFace config) from `MegalodonConfig`, strip the new dtype policy fields; they are not part of typical HF config schemas.

---

## Validation: confirm your precision policy is correct

Use the audit helper to catch accidental downcasts.

```python
from megalodon_jax.precision import audit_sensitive_param_dtypes

mismatches = audit_sensitive_param_dtypes(model, expected_dtype=jnp.float32)
assert not mismatches, mismatches
```

---

## Common pitfalls

- **Positional args into attention helpers**: `accum_dtype` insertion can silently miswire `causal`/`dropout` if you use positional calls.
- **Assuming parameter dtype implies compute dtype**: in v0.1.1, `param_dtype` is explicitly decoupled.
- **Expecting all-bf16 exported state dicts**: sensitive params are fp32 by design.
- **Setting `gemm_backend` to anything but `"default"`**: config validation and `ops` will reject it.

---

## Additional reference

- New documentation in v0.1.1: `docs/dtypes-and-stability.md` (explains the rationale and intended usage patterns).
