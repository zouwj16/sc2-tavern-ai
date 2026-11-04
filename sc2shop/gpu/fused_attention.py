"""Unchanged 32-token, four-head BF16 attention in fused device kernels.

The score GEMM is rounded to BF16 before FP32 softmax, matching the existing
entity actor. Softmax probabilities are rounded to BF16 for the value GEMM.
"""
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

HEADS = 4
TOKENS = 32
WIDTH = 32


def reference(qkv, present):
    batch, tokens, total = qkv.shape
    q, k, v = jnp.transpose(qkv.reshape(batch, tokens, 3, HEADS, total // (3 * HEADS)), (2, 0, 3, 1, 4))
    scores = (q @ jnp.swapaxes(k, -1, -2)).astype(jnp.float32) / WIDTH ** .5
    probabilities = jax.nn.softmax(jnp.where(present[:, None, None, :], scores, -1e9), -1)
    return jnp.transpose(probabilities.astype(qkv.dtype) @ v, (0, 2, 1, 3)).reshape(batch, tokens, total // 3)


def _forward_kernel(qkv, present, output, probabilities, *, save_probabilities):
    batch, head = pl.program_id(0), pl.program_id(1)
    rows, columns = jnp.arange(TOKENS), jnp.arange(WIDTH)
    index = (batch, rows[:, None], head * WIDTH + columns[None, :])
    q = pl.load(qkv, index)
    k = pl.load(qkv, (index[0], index[1], index[2] + HEADS * WIDTH))
    v = pl.load(qkv, (index[0], index[1], index[2] + 2 * HEADS * WIDTH))
    legal = pl.load(present, (batch, rows))
    scores = pl.dot(q, k.T).astype(qkv.dtype).astype(jnp.float32) / WIDTH ** .5
    p = jax.nn.softmax(jnp.where(legal[None, :], scores, -1e9), -1)
    result = pl.dot(p.astype(qkv.dtype), v).astype(qkv.dtype)
    pl.store(output, index, result)
    if save_probabilities:
        pl.store(probabilities, (batch, head, rows[:, None], rows[None, :]), p)


def _forward(qkv, present, save_probabilities):
    if qkv.shape[1:] != (TOKENS, 3 * HEADS * WIDTH) or qkv.dtype != jnp.bfloat16:
        raise ValueError('Fused attention requires BF16 [batch,32,384] QKV')
    from functools import partial
    batch = qkv.shape[0]
    output = jax.ShapeDtypeStruct((batch, TOKENS, HEADS * WIDTH), qkv.dtype)
    p_shape = (batch, HEADS, TOKENS, TOKENS) if save_probabilities else (1,)
    probabilities = jax.ShapeDtypeStruct(p_shape, jnp.float32)
    return pl.pallas_call(partial(_forward_kernel, save_probabilities=save_probabilities),
        out_shape=(output, probabilities), grid=(batch, HEADS),
        compiler_params=plt.CompilerParams(num_warps=4), name='entity_attention_forward')(qkv, present)


def _backward_kernel(qkv, present, probabilities, gradient, result):
    batch, head = pl.program_id(0), pl.program_id(1)
    rows, columns = jnp.arange(TOKENS), jnp.arange(WIDTH)
    index = (batch, rows[:, None], head * WIDTH + columns[None, :])
    q = pl.load(qkv, index)
    k = pl.load(qkv, (index[0], index[1], index[2] + HEADS * WIDTH))
    v = pl.load(qkv, (index[0], index[1], index[2] + 2 * HEADS * WIDTH))
    dy = pl.load(gradient, index)
    p = pl.load(probabilities, (batch, head, rows[:, None], rows[None, :]))
    legal = pl.load(present, (batch, rows))
    dp = pl.dot(dy, v.T).astype(qkv.dtype).astype(jnp.float32)
    ds = jnp.where(legal[None, :], p * (dp - (p * dp).sum(-1)[:, None]) / WIDTH ** .5, 0.).astype(qkv.dtype)
    dq = pl.dot(ds, k).astype(qkv.dtype)
    dk = pl.dot(ds.T, q).astype(qkv.dtype)
    dv = pl.dot(p.astype(qkv.dtype).T, dy).astype(qkv.dtype)
    pl.store(result, index, dq)
    pl.store(result, (index[0], index[1], index[2] + HEADS * WIDTH), dk)
    pl.store(result, (index[0], index[1], index[2] + 2 * HEADS * WIDTH), dv)


@jax.custom_vjp
def attention(qkv, present):
    if jax.default_backend() != 'gpu':
        return reference(qkv, present)
    return _forward(qkv, present, False)[0]


def _attention_forward(qkv, present):
    if jax.default_backend() != 'gpu':
        return reference(qkv, present), (qkv, present, None)
    output, probabilities = _forward(qkv, present, True)
    return output, (qkv, present, probabilities)


def _attention_backward(saved, gradient):
    qkv, present, probabilities = saved
    if probabilities is None:
        return jax.vjp(lambda x:reference(x, present), qkv)[1](gradient)[0], None
    result = pl.pallas_call(_backward_kernel, out_shape=jax.ShapeDtypeStruct(qkv.shape, qkv.dtype),
        grid=(qkv.shape[0], HEADS), compiler_params=plt.CompilerParams(num_warps=4),
        name='entity_attention_backward')(qkv, present, probabilities, gradient)
    return result, None


attention.defvjp(_attention_forward, _attention_backward)
