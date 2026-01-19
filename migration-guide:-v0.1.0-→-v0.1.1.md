# Migrating megalodon-jax from v0.1.0 to v0.1.1

This isn't a cosmetic release. Version 0.1.1 formalizes how the library handles mixed-precision training and bakes numerical stability assumptions directly into the API. If you were making bf16 "work" in v0.1.0 by blanket-casting your entire model tree, stop-v0.1.1 is explicitly designed to prevent that failure mode.

## What you need to do

Most users need to make these changes:

- Stop blanket-casting the model tree to bf16. Use the new dtype policy fields on `MegalodonConfig` instead.
- Expect loss to be fp32 by default (via `softmax_dtype`), even when compute runs in bf16.
- Expect certain numerically sensitive parameters to remain fp32 regardless of your requested dtype-this applies to JAX→Torch exports too.
- If you call attention primitives directly, switch to keyword arguments-the new `accum_dtype` parameter can break positional calls.

The recommended precision policy going forward:

- `param_dtype=float32` (master weights)
- `compute_dtype=bfloat16` (matmul operands and activations)
- `accum_dtype=float32` (GEMM and attention accumulation)
- `softmax_dtype=float32` (log-softmax and loss)

## What changed

### Explicit precision policy on MegalodonConfig

The biggest change is four new dtype fields on `MegalodonConfig`: `param_dtype` for parameter storage, `compute_dtype` for matmul and activation compute, `accum_dtype` for GEMM and reduction accumulation, and `softmax_dtype` for softmax and loss computation. All default to float32. There's also a `gemm_backend` field reserved for future use (only "default" is implemented).

The library now validates these fields. It rejects float16 outright, requires `accum_dtype` to be at least as wide as `compute_dtype`, and enforces `gemm_backend="default"`. If your config serialization code assumed `MegalodonConfig` only contained architectural fields, update it.

### Sensitive parameters are forced to fp32

Version 0.1.1 enforces fp32 for parameters known to be numerically sensitive-at initialization, after checkpoint loads, and during JAX→Torch export. The affected parameters:

- ComplexEMA: `alpha`, `delta`, `theta`, `gamma_real`, `gamma_imag`, `omega`
- Per-head Q/K affine: `gamma`, `beta`
- TimestepNorm (when affine): `weight`, `bias`
- RMSNorm (when affine): `gamma`
- FFN LayerNorm (when affine): `weight`, `bias`
- Final norm: `weight`, `bias`

The era of "everything bf16" checkpoints is over. If you were tree-casting to bf16, either stop entirely or repair the sensitive parameters afterward using `ensure_sensitive_param_dtype`.

### Loss computation follows softmax_dtype

The `compute_loss()` method now casts logits to `config.softmax_dtype` before log_softmax and returns loss in that dtype. Default is fp32 loss even when `compute_dtype` is bf16. Update any dtype assertions in your training code. You can opt into bf16 loss by setting `softmax_dtype=jnp.bfloat16`, but you're accepting the stability tradeoff.

### Attention primitives gained accum_dtype

Both `attention_single_chunk` and `attention_multi_chunk` now have `accum_dtype=jnp.float32` in their signatures. If you call these directly with positional arguments after `kv_mask`/`mask`, you're probably passing values to the wrong parameters. Switch to keyword arguments:

```python
out = attention_single_chunk(q, k, v, kv_mask=mask, accum_dtype=jnp.float32, causal=True)
```

### New megalodon_jax.ops module

Low-level matmul and linear operations moved to `megalodon_jax.ops`, providing `linear_3d` and `matmul_3d_weight` with proper dtype handling. The old internal `_linear_3d` helper is gone. Custom projections should use these helpers so accumulation respects `accum_dtype`.

### Other changes

- Layer constructors (`MegalodonAttention`, `NormalizedFFN`) now accept dtype-policy arguments directly. If you instantiate these outside of `MegalodonModel(config, ...)`, thread the policy through.
- Parameter storage follows `param_dtype` at initialization. Parameter dtype is no longer a proxy for compute dtype.
- Rotary embedding math runs in fp32 internally, then casts back. Same for Q/K per-head normalization and affine transforms.
- Empty-input paths return zeros in `config.compute_dtype` (was `self.embed.weight.dtype`).
- Cache initialization defaults to `config.compute_dtype`. Pass `dtype=jnp.float32` explicitly if you want fp32 KV buffers.
- JAX→Torch conversion exports sensitive params in fp32 regardless of requested dtype.

## Migration steps

### Step 1: Replace blanket casting with config-driven precision

The old anti-pattern:

```python
model = MegalodonForCausalLM(config, key=key)
model = jax.tree.map(lambda x: x.astype(jnp.bfloat16), model)  # DON'T
```

The v0.1.1 approach:

```python
config = MegalodonConfig(
    # ...architecture fields...
    param_dtype=jnp.float32,
    compute_dtype=jnp.bfloat16,
    accum_dtype=jnp.float32,
    softmax_dtype=jnp.float32,
)
model = MegalodonForCausalLM(config, key=jax.random.PRNGKey(0))
```

### Step 2: If you must cast a tree, repair sensitive params

```python
from megalodon_jax.precision import ensure_sensitive_param_dtype

model = jax.tree.map(lambda x: x.astype(jnp.bfloat16) if hasattr(x, "dtype") else x, model)
model = ensure_sensitive_param_dtype(model, dtype=jnp.float32)
```

If you're doing this frequently, your pipeline is fighting the library.

### Step 3: Update dtype assertions

```python
loss = model.compute_loss(input_ids, labels)
assert loss.dtype == model.config.softmax_dtype  # fp32 by default
```

### Step 4: Update cache initialization

```python
from megalodon_jax.inference import init_cache

cache = init_cache(config, batch_size=bs)  # defaults to compute_dtype now
cache_fp32 = init_cache(config, batch_size=bs, dtype=jnp.float32)  # explicit fp32
```

### Step 5: Validate your setup

```python
from megalodon_jax.precision import audit_sensitive_param_dtypes

mismatches = audit_sensitive_param_dtypes(model, expected_dtype=jnp.float32)
assert not mismatches, mismatches
```

## Common pitfalls

- **Positional args into attention helpers**: The `accum_dtype` insertion can silently misroute `causal` or `dropout` values.
- **Assuming param dtype implies compute dtype**: v0.1.1 explicitly decouples them.
- **Expecting all-bf16 state dicts**: Sensitive params are fp32 by design.
- **Setting gemm_backend to anything but "default"**: Config validation and ops will reject it.
- **Building HF configs from MegalodonConfig**: Strip the dtype policy fields; they aren't part of typical HF schemas.

For the rationale behind these choices, see [docs/dtypes-and-stability.md](https://github.com/pszemraj/megalodon-jax/blob/b62c5c3dae85db233e3ffd01a2864ff5371e9be2/docs/dtypes-and-stability.md) in the v0.1.1 release.