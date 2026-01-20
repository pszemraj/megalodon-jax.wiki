# megalodon-jax API Reference

> [!NOTE]
> updated as of v0.1.1

Complete API documentation for the JAX/Equinox implementation of Megalodon.

---

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Model Classes](#model-classes)
- [Inference Utilities](#inference-utilities)
- [Cache & State Types](#cache--state-types)
- [Layer Modules](#layer-modules)
- [Weight Conversion](#weight-conversion)
- [Precision Utilities](#precision-utilities)
- [Low-Level Operations](#low-level-operations)

---

## Installation

```bash
# Latest version
pip install "git+https://github.com/pszemraj/megalodon-jax.git"

# With conversion utilities (requires torch)
pip install "git+https://github.com/pszemraj/megalodon-jax.git#egg=megalodon-jax[convert]"

# Development install
git clone https://github.com/pszemraj/megalodon-jax.git
cd megalodon-jax && pip install -e ".[dev]"
```

**Requirements:** Python 3.11+, JAX 0.7.0+, Equinox 0.12.0+

---

## Quick Start

```python
import jax
import jax.numpy as jnp
from megalodon_jax import MegalodonConfig, MegalodonForCausalLM, generate

# Initialize
key = jax.random.PRNGKey(0)
config = MegalodonConfig(vocab_size=32_000, model_dim=512, num_layers=8)
model = MegalodonForCausalLM(config, key=key)

# Forward pass
input_ids = jax.random.randint(key, (1, 128), 0, config.vocab_size)
logits, cache = model(input_ids, return_cache=True)

# Generation
tokens, cache, key = generate(model, input_ids, max_new_tokens=16, key=key)
```

---

## Configuration

### `MegalodonConfig`

Frozen dataclass defining all model hyperparameters.

```python
from megalodon_jax import MegalodonConfig
```

#### Constructor Parameters

| Parameter           | Type            | Default       | Description                                    |
| ------------------- | --------------- | ------------- | ---------------------------------------------- |
| `vocab_size`        | `int`           | `32_000`      | Vocabulary size                                |
| `model_dim`         | `int`           | `1024`        | Hidden dimension D                             |
| `num_layers`        | `int`           | `12`          | Number of decoder blocks                       |
| `num_heads`         | `int`           | `1`           | Number of attention heads                      |
| `z_dim`             | `int`           | `256`         | Shared Q/K projection width                    |
| `value_dim`         | `int`           | `2048`        | Value projection dimension                     |
| `ffn_hidden_dim`    | `int`           | `2560`        | FFN intermediate dimension                     |
| `cema_ndim`         | `int`           | `16`          | ComplexEMA orders per channel                  |
| `chunk_size`        | `int`           | `2048`        | Attention chunk size                           |
| `max_cache_len`     | `int \| None`   | `None`        | Max KV cache length (defaults to `chunk_size`) |
| `cache_unbounded`   | `bool`          | `False`       | Disable chunk boundary resets                  |
| `norm_num_groups`   | `int`           | `32`          | Groups for TimestepNorm                        |
| `norm_eps`          | `float`         | `1e-5`        | Normalization epsilon                          |
| `rope_base`         | `float \| None` | `None`        | RoPE frequency base (defaults to `10000.0`)    |
| `swiglu`            | `bool`          | `False`       | Use SwiGLU activation in FFN                   |
| `rescale_nffn`      | `bool`          | `False`       | Apply residual rescaling                       |
| `scale_emb`         | `bool`          | `False`       | Scale embeddings by √dim                       |
| `norm_affine`       | `bool`          | `True`        | Include affine params in norms                 |
| `dropout`           | `float`         | `0.0`         | Output dropout rate                            |
| `attention_dropout` | `float`         | `0.0`         | Attention weight dropout                       |
| `hidden_dropout`    | `float`         | `0.0`         | Hidden layer dropout                           |
| `pad_token_id`      | `int`           | `0`           | Padding token ID                               |
| `bos_token_id`      | `int`           | `1`           | Beginning-of-sequence token ID                 |
| `eos_token_id`      | `int`           | `2`           | End-of-sequence token ID                       |
| `max_positions`     | `int`           | `1_000_000`   | Maximum sequence positions                     |
| `init_mode`         | `InitMode`      | `"gaussian"`  | Weight initialization mode                     |
| `use_checkpoint`    | `bool`          | `False`       | Enable gradient checkpointing                  |
| `output_size`       | `int`           | `-1`          | LM head size (`-1` ties to vocab_size)         |
| `param_dtype`       | `jnp.dtype`     | `jnp.float32` | Parameter storage dtype                        |
| `compute_dtype`     | `jnp.dtype`     | `jnp.float32` | Compute dtype for matmuls                      |
| `accum_dtype`       | `jnp.dtype`     | `jnp.float32` | Accumulation dtype for GEMM                    |
| `softmax_dtype`     | `jnp.dtype`     | `jnp.float32` | Softmax/loss dtype                             |
| `gemm_backend`      | `GemmBackend`   | `"default"`   | GEMM backend selector                          |

#### Properties

| Property                  | Type    | Description                                          |
| ------------------------- | ------- | ---------------------------------------------------- |
| `head_dim`                | `int`   | Per-head Q/K dimension (`z_dim // num_heads`)        |
| `value_head_dim`          | `int`   | Per-head value dimension (`value_dim // num_heads`)  |
| `effective_rope_base`     | `float` | RoPE base (returns `10000.0` if `rope_base` is None) |
| `effective_max_cache_len` | `int`   | Cache length (returns `chunk_size` if None)          |

#### Class Methods

```python
@classmethod
def from_7b(cls) -> MegalodonConfig
```

Returns a pre-configured 7B parameter model configuration.

#### Type Aliases

```python
InitMode = Literal["gaussian", "xavier", "he", "bert", "none"]
GemmBackend = Literal["default"]
```

#### Example: AMP-style bf16 Training

```python
config = MegalodonConfig(
    model_dim=1024,
    param_dtype=jnp.float32,      # Master weights in fp32
    compute_dtype=jnp.bfloat16,   # Compute in bf16
    accum_dtype=jnp.float32,      # Accumulate in fp32
    softmax_dtype=jnp.float32,    # Stable softmax
)
```

---

## Model Classes

### `MegalodonForCausalLM`

Complete model with LM head for causal language modeling.

```python
from megalodon_jax import MegalodonForCausalLM
```

#### Constructor

```python
MegalodonForCausalLM(config: MegalodonConfig, *, key: PRNGKeyArray)
```

#### Attributes

| Attribute | Type                    | Description              |
| --------- | ----------------------- | ------------------------ |
| `model`   | `MegalodonModel`        | Core decoder model       |
| `lm_head` | `eqx.nn.Linear \| None` | LM head (None when tied) |
| `tied`    | `bool`                  | Whether weights are tied |
| `config`  | `MegalodonConfig`       | Model configuration      |

#### Methods

##### `__call__`

```python
def __call__(
    self,
    input_ids: Int[Array, "batch seq"],
    attention_mask: Bool[Array, "batch seq"] | None = None,
    cache: ModelCache | None = None,
    return_cache: bool = False,
    deterministic: bool = True,
    key: PRNGKeyArray | None = None,
) -> tuple[Float[Array, "batch seq vocab"], ModelCache | None]
```

Forward pass returning logits.

**Parameters:**

- `input_ids`: Token IDs of shape `(batch, seq)`
- `attention_mask`: Boolean mask where `True` = valid position
- `cache`: Optional streaming cache from previous call
- `return_cache`: Whether to return updated cache
- `deterministic`: If `True`, disable dropout
- `key`: PRNG key for dropout (required when `deterministic=False` and dropout > 0)

**Returns:** Tuple of `(logits, cache)`

**Raises:** `ValueError` if dropout enabled without PRNG key

##### `compute_loss`

```python
def compute_loss(
    self,
    input_ids: Int[Array, "batch seq"],
    labels: Int[Array, "batch seq"],
    attention_mask: Bool[Array, "batch seq"] | None = None,
    ignore_index: int = -100,
    deterministic: bool = True,
    key: PRNGKeyArray | None = None,
) -> Float[Array, ""]
```

Compute causal LM cross-entropy loss with automatic label shifting.

**Parameters:**

- `input_ids`: Input token IDs
- `labels`: Target token IDs (position `i` predicts `i+1`)
- `attention_mask`: Optional attention mask
- `ignore_index`: Label value to exclude from loss (default: `-100`)
- `deterministic`: If `True`, disable dropout
- `key`: PRNG key for dropout

**Returns:** Scalar loss value

---

### `MegalodonModel`

Core decoder: embeddings + layer stack + final TimestepNorm (no LM head).

```python
from megalodon_jax import MegalodonModel
```

#### Constructor

```python
MegalodonModel(config: MegalodonConfig, *, key: PRNGKeyArray)
```

#### Attributes

| Attribute | Type                         | Description            |
| --------- | ---------------------------- | ---------------------- |
| `embed`   | `eqx.nn.Embedding`           | Token embeddings       |
| `layers`  | `tuple[MegalodonBlock, ...]` | Decoder blocks         |
| `norm`    | `TimestepNorm`               | Final normalization    |
| `scale`   | `float`                      | Embedding scale factor |
| `config`  | `MegalodonConfig`            | Model configuration    |

#### `__call__`

```python
def __call__(
    self,
    input_ids: Int[Array, "batch seq"],
    attention_mask: Bool[Array, "batch seq"] | None = None,
    cache: ModelCache | None = None,
    return_cache: bool = False,
    deterministic: bool = True,
    key: PRNGKeyArray | None = None,
) -> tuple[Float[Array, "batch seq dim"], ModelCache | None]
```

**Returns:** Tuple of `(hidden_states, cache)`

---

### `MegalodonBlock`

Single decoder block: Attention + FFN with two-hop residual.

```python
from megalodon_jax import MegalodonBlock
```

#### Architecture

```
residual_base = x
x = MegalodonAttention(x)
x = NormalizedFFN(x, residual_base)  # Two-hop: FFN adds residual from block input
```

#### Constructor

```python
MegalodonBlock(config: MegalodonConfig, layer_id: int, *, key: PRNGKeyArray)
```

#### Attributes

| Attribute  | Type                 | Description         |
| ---------- | -------------------- | ------------------- |
| `attn`     | `MegalodonAttention` | Attention module    |
| `ffn`      | `NormalizedFFN`      | Feed-forward module |
| `layer_id` | `int`                | Block index         |

---

## Inference Utilities

```python
from megalodon_jax import (
    init_cache, trim_cache, index_cache,
    greedy_token, sample_token,
    generate, generate_jit,
)
```

### Cache Helpers

#### `init_cache`

```python
def init_cache(
    config: MegalodonConfig,
    batch_size: int,
    dtype: jnp.dtype | None = None,
    *,
    allocate_kv: bool = False,
    allocate_norm: bool = False,
    allocate_ema: bool = False,
) -> ModelCache
```

Create an empty cache for autoregressive generation.

**Parameters:**

- `config`: Model configuration
- `batch_size`: Batch size for cached tensors
- `dtype`: Floating dtype (defaults to `config.compute_dtype`)
- `allocate_kv`: Pre-allocate KV buffers
- `allocate_norm`: Pre-allocate TimestepNorm state
- `allocate_ema`: Pre-allocate ComplexEMA state

#### `trim_cache`

```python
def trim_cache(cache: ModelCache, max_len: int) -> ModelCache
```

Trim KV cache to the most recent `max_len` tokens.

#### `index_cache`

```python
def index_cache(cache: ModelCache, indices: Int[Array, "new_batch"]) -> ModelCache
```

Select batch elements from a cache. Only valid when all batch elements share the same history length.

---

### Sampling Functions

#### `greedy_token`

```python
def greedy_token(logits: Float[Array, "batch vocab"]) -> Int[Array, "batch"]
```

Deterministic argmax sampling.

#### `sample_token`

```python
def sample_token(
    logits: Float[Array, "batch vocab"],
    key: PRNGKeyArray,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> Int[Array, "batch"]
```

Sample with temperature, top-k, and nucleus (top-p) filtering.

**Parameters:**

- `logits`: Unnormalized log probabilities
- `key`: PRNG key
- `temperature`: Sampling temperature (`0.0` = greedy)
- `top_k`: Keep only top-k logits
- `top_p`: Nucleus sampling threshold

---

### Generation

#### `generate`

```python
def generate(
    model: MegalodonForCausalLM,
    prompt_ids: Int[Array, "batch prompt_len"],
    max_new_tokens: int,
    key: PRNGKeyArray | None = None,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    bos_token_id: int | None = None,
    eos_token_id: int | None = None,
    attention_mask: Bool[Array, "batch prompt_len"] | None = None,
    cache: ModelCache | None = None,
    return_cache: bool = False,
) -> tuple[Int[Array, "batch total_len"], ModelCache | None, PRNGKeyArray | None]
```

Autoregressive text generation.

**Parameters:**

- `model`: Model to generate from
- `prompt_ids`: Prompt token IDs
- `max_new_tokens`: Number of tokens to generate
- `key`: PRNG key (required when `temperature > 0`)
- `temperature`: Sampling temperature
- `top_k`, `top_p`: Sampling filters
- `bos_token_id`, `eos_token_id`: Special token IDs
- `attention_mask`: Prompt attention mask
- `cache`: Optional initial cache
- `return_cache`: Whether to return final cache

**Returns:** `(output_ids, cache, next_key)`

**Constraints:**

- Cannot use cache with padded `attention_mask`
- `max_new_tokens` must be > 0

#### `generate_jit`

JIT-compiled version of the generation core. Same signature as `generate`.

---

## Cache & State Types

All types are JAX pytrees, compatible with `jit`, `vmap`, and `scan`.

```python
from megalodon_jax import (
    ModelCache, LayerCache, AttentionCache, NormState, EMAState
)
```

### `ModelCache`

Full model streaming state.

```python
@dataclass
class ModelCache:
    layer_caches: tuple[LayerCache | None, ...]
    final_norm: NormState | None = None
```

### `LayerCache`

Per-layer streaming state.

```python
@dataclass
class LayerCache:
    attn: AttentionCache | None = None
    norm: NormState | None = None
    ema: EMAState | None = None
    position: Int[Array, ""]  # JAX scalar (absolute position)
```

### `AttentionCache`

KV cache for streaming attention. Uses ring buffer indexing.

```python
@dataclass
class AttentionCache:
    k: Float[Array, "batch seq heads head_dim"]
    v: Float[Array, "batch seq heads value_head_dim"]
    count: Int[Array, ""]  # Total tokens processed
```

### `NormState`

Running statistics for TimestepNorm (Welford's algorithm).

```python
@dataclass
class NormState:
    count: Int[Array, "batch"]
    mean: Float[Array, "batch groups"]
    var: Float[Array, "batch groups"]
```

### `EMAState`

ComplexEMA hidden state.

```python
@dataclass
class EMAState:
    h: Complex[Array, "batch dim ndim"]
```

> **Critical:** All position/count fields are JAX arrays, not Python ints. Python ints cause recompilation on each value change.

---

## Layer Modules

### `MegalodonAttention`

Complete attention block with CEMA, gating, and normalized attention.

```python
from megalodon_jax.layers import MegalodonAttention
```

#### Architecture Flow

```
x → TimestepNorm → CEMA → RMSNorm → mx
                              ↓
        ┌──────────┬──────────┴──────────┐
        ↓          ↓                     ↓
      wz(mx)    wv(x_tn)              wr(mx)
        ↓          ↓                     ↓
    Q/K split    SiLU → V             SiLU → r
        ↓
  per-head RMS norm + affine
        ↓
    attention(Q, K, V)
        ↓
    out * r → wh2
        ↓
    wh1(mx) + wh2(gated) → h
        ↓
    h + x (residual)
```

#### Constructor

```python
MegalodonAttention(
    model_dim: int,
    z_dim: int,
    value_dim: int,
    num_heads: int,
    cema_ndim: int,
    chunk_size: int,
    norm_num_groups: int,
    norm_eps: float = 1e-5,
    norm_affine: bool = True,
    rope_base: float = 10000.0,
    max_cache_len: int | None = None,
    cache_unbounded: bool = False,
    dropout: float = 0.0,
    attention_dropout: float = 0.0,
    hidden_dropout: float = 0.0,
    param_dtype: jnp.dtype = jnp.float32,
    compute_dtype: jnp.dtype = jnp.float32,
    accum_dtype: jnp.dtype = jnp.float32,
    gemm_backend: str = "default",
    *,
    key: PRNGKeyArray,
)
```

#### Class Method: `with_init`

Factory method with custom weight initialization.

```python
@classmethod
def with_init(cls, ..., init_mode: InitMode = "gaussian", *, key) -> MegalodonAttention
```

---

### `ComplexEMA`

Complex exponential moving average for long-range memory.

```python
from megalodon_jax.layers import ComplexEMA
```

#### Recurrence

```
h[t] = q * h[t-1] + p * x[t]
y[t] = Re(sum(h[t] * gamma)) + omega * x[t]
```

#### Computation Paths

| Path       | Complexity | When Used                                     |
| ---------- | ---------- | --------------------------------------------- |
| FFT        | O(L log L) | Training (`return_state=False`, no `h_init`)  |
| Sequential | O(L)       | Streaming (cache needed or `h_init` provided) |

#### Constructor

```python
ComplexEMA(embed_dim: int, ndim: int, *, key: PRNGKeyArray)
```

#### `__call__`

```python
def __call__(
    self,
    x: Float[Array, "batch dim seq"],
    h_init: Complex[Array, "batch dim ndim"] | None = None,
    return_state: bool = False,
    mask: Bool[Array, "batch seq"] | None = None,
) -> tuple[Float[Array, "batch dim seq"], Complex[Array, "batch dim ndim"] | None]
```

---

### `TimestepNorm`

Streaming GroupNorm using cumulative statistics (Welford's algorithm).

```python
from megalodon_jax.layers import TimestepNorm
```

At position `t`, normalizes using only statistics from positions `0..t`.

#### Constructor

```python
TimestepNorm(
    num_features: int,
    num_groups: int,
    eps: float = 1e-5,
    affine: bool = True,
)
```

#### `__call__`

```python
def __call__(
    self,
    x: Float[Array, "batch seq dim"],
    state: NormState | None = None,
    mask: Bool[Array, "batch seq"] | None = None,
) -> tuple[Float[Array, "batch seq dim"], NormState]
```

---

### `ChunkedAttention`

Inner attention module with RoPE and KV cache.

```python
from megalodon_jax.layers import ChunkedAttention
```

#### Cache Modes

| `cache_unbounded` | `max_cache_len` | Behavior                           |
| ----------------- | --------------- | ---------------------------------- |
| `False`           | `= chunk_size`  | Chunk-local (block-diagonal)       |
| `False`           | `> chunk_size`  | Sliding window                     |
| `True`            | any             | No boundary resets (still bounded) |

---

### `NormalizedFFN`

Pre-norm FFN with optional SwiGLU and two-hop residual.

```python
from megalodon_jax.layers import NormalizedFFN
```

#### Paths

**Standard:** `x → LayerNorm → SiLU(fc1) → fc2 → + residual`

**SwiGLU:** `x → LayerNorm → SiLU(fc1) * fc3 → fc2 → + residual`

#### Constructor

```python
NormalizedFFN(
    model_dim: int,
    ffn_hidden_dim: int,
    norm_eps: float = 1e-5,
    norm_affine: bool = True,
    swiglu: bool = False,
    rescale: bool = False,
    layer_id: int = 0,
    hidden_dropout: float = 0.0,
    dropout: float = 0.0,
    param_dtype: jnp.dtype = jnp.float32,
    compute_dtype: jnp.dtype = jnp.float32,
    accum_dtype: jnp.dtype = jnp.float32,
    gemm_backend: str = "default",
    *,
    key: PRNGKeyArray,
)
```

---

### Other Layers

#### `RMSNorm`

```python
from megalodon_jax.layers import RMSNorm

RMSNorm(dim: int, eps: float = 1e-6, affine: bool = True)
```

Uses `(gamma + 1)` parameterization (init `gamma=0` gives scale=1).

#### `RotaryEmbedding`

```python
from megalodon_jax.layers import RotaryEmbedding

RotaryEmbedding(dim: int, base: float = 10000.0)
```

---

## Weight Conversion

Requires torch. Install with `pip install megalodon-jax[convert]`.

```python
from megalodon_jax.convert import (
    load_from_pretrained,
    load_weights_from_torch,
    convert_jax_to_torch,
    save_safetensors,
)
```

### `load_from_pretrained`

```python
def load_from_pretrained(
    path: str | Path,
    config: MegalodonConfig,
    dtype: jnp.dtype = jnp.float32,
    *,
    key: Array,
) -> MegalodonForCausalLM
```

Load from `.safetensors`, `.pt`, or `.bin` checkpoint.

### `load_weights_from_torch`

```python
def load_weights_from_torch(
    model: MegalodonForCausalLM,
    state_dict: dict[str, Any],
) -> MegalodonForCausalLM
```

Load PyTorch state dict into existing JAX model. Validates shapes and layer counts.

### `convert_jax_to_torch`

```python
def convert_jax_to_torch(
    model: MegalodonForCausalLM,
    *,
    dtype: torch.dtype | None = None,
    include_rope_inv_freq: bool = False,
) -> dict[str, torch.Tensor]
```

Export JAX model to PyTorch state dict. Precision-sensitive params exported in fp32.

### `save_safetensors`

```python
def save_safetensors(
    model: MegalodonForCausalLM,
    path: str | Path,
    *,
    dtype: torch.dtype | None = None,
    include_rope_inv_freq: bool = False,
) -> None
```

Save model to SafeTensors format.

---

## Precision Utilities

```python
from megalodon_jax.precision import (
    audit_sensitive_param_dtypes,
    ensure_sensitive_param_dtype,
)
```

### Precision-Sensitive Parameters

These should always remain in fp32:

- **ComplexEMA:** `alpha`, `delta`, `theta`, `gamma_real`, `gamma_imag`, `omega`
- **Norms:** RMSNorm, LayerNorm, TimestepNorm weights/biases
- **Per-head Q/K affine:** `gamma`, `beta`

### `audit_sensitive_param_dtypes`

```python
def audit_sensitive_param_dtypes(
    model: MegalodonForCausalLM | MegalodonModel,
    *,
    expected_dtype: jnp.dtype = jnp.float32,
) -> dict[str, jnp.dtype]
```

Returns dict of params with unexpected dtype. Empty dict = all correct.

### `ensure_sensitive_param_dtype`

```python
def ensure_sensitive_param_dtype(
    model: MegalodonForCausalLM | MegalodonModel,
    *,
    dtype: jnp.dtype = jnp.float32,
) -> MegalodonForCausalLM | MegalodonModel
```

Cast sensitive params to the specified dtype.

---

## Low-Level Operations

```python
from megalodon_jax.ops import linear_3d, matmul_3d_weight
```

### `linear_3d`

```python
def linear_3d(
    linear: eqx.nn.Linear,
    x: Float[Array, "batch seq in_dim"],
    compute_dtype: jnp.dtype,
    accum_dtype: jnp.dtype,
    gemm_backend: str,
) -> Float[Array, "batch seq out_dim"]
```

Apply Linear layer over `(batch, seq, dim)` tensor with precision policy.

### `matmul_3d_weight`

```python
def matmul_3d_weight(
    x: Float[Array, "batch seq in_dim"],
    weight: Float[Array, "out_dim in_dim"],
    compute_dtype: jnp.dtype,
    accum_dtype: jnp.dtype,
    gemm_backend: str,
) -> Float[Array, "batch seq out_dim"]
```

Weight matrix multiplication with precision control.

---

## Utilities

```python
from megalodon_jax.utils import get_initializer, reinit_linear_weights
```

### `get_initializer`

```python
def get_initializer(
    mode: InitMode,
    dim: int | None = None,
) -> Callable[[PRNGKeyArray, tuple[int, ...], jnp.dtype], Array]
```

Get JAX initializer function.

| Mode         | Description                                       |
| ------------ | ------------------------------------------------- |
| `"gaussian"` | Truncated normal, std=1/√dim (or 1.0 if dim=None) |
| `"xavier"`   | Glorot uniform                                    |
| `"he"`       | He normal                                         |
| `"bert"`     | Normal with std=0.02                              |
| `"none"`     | Skip reinitialization                             |

### `reinit_linear_weights`

```python
def reinit_linear_weights(
    model: T,
    mode: InitMode,
    key: PRNGKeyArray,
    dim: int | None = None,
) -> T
```

Reinitialize all Linear weights in a module tree.

---

## Notes

### Padding Constraints

- **Cached generation does not support padding.** Use unpadded prompts for streaming.
- `generate()` rejects padded `attention_mask` when cache is involved.

### Dtype Guidelines

1. **Never use float16** — causes EMA/FFT overflow
2. **Keep master weights in fp32** — use `param_dtype=jnp.float32`
3. **Avoid blanket bf16 casts** — use `ensure_sensitive_param_dtype` after any tree cast

### Performance Tips

- Pad sequences to consistent lengths (powers of 2) to minimize recompilation
- Use FFT path for training (`return_cache=False`)
- Sequential EMA path is ~6x slower but required for streaming
