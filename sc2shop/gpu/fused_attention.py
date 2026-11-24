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


def _forward_kernel(qkv, present, output):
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


def _forward(qkv, present):
    if qkv.shape[1:] != (TOKENS, 3 * HEADS * WIDTH) or qkv.dtype != jnp.bfloat16:
        raise ValueError('Fused attention requires BF16 [batch,32,384] QKV')
    batch = qkv.shape[0]
    output = jax.ShapeDtypeStruct((batch, TOKENS, HEADS * WIDTH), qkv.dtype)
    return pl.pallas_call(_forward_kernel, out_shape=output, grid=(batch, HEADS),
        compiler_params=plt.CompilerParams(num_warps=4), name='entity_attention_forward')(qkv, present)


def _backward_kernel(qkv, present, gradient, result):
    batch, head = pl.program_id(0), pl.program_id(1)
    rows, columns = jnp.arange(TOKENS), jnp.arange(WIDTH)
    index = (batch, rows[:, None], head * WIDTH + columns[None, :])
    q = pl.load(qkv, index)
    k = pl.load(qkv, (index[0], index[1], index[2] + HEADS * WIDTH))
    v = pl.load(qkv, (index[0], index[1], index[2] + 2 * HEADS * WIDTH))
    dy = pl.load(gradient, index)
    legal = pl.load(present, (batch, rows))
    # Recompute probabilities from register-resident Q/K to avoid HBM traffic.
    scores = pl.dot(q, k.T).astype(qkv.dtype).astype(jnp.float32) / WIDTH ** .5
    p = jax.nn.softmax(jnp.where(legal[None, :], scores, -1e9), -1)
    dp = pl.dot(dy, v.T).astype(qkv.dtype).astype(jnp.float32)
    ds = jnp.where(legal[None, :], p * (dp - (p * dp).sum(-1)[:, None]) / WIDTH ** .5, 0.).astype(qkv.dtype)
    dq = pl.dot(ds, k).astype(qkv.dtype)
    dk = pl.dot(ds.T, q).astype(qkv.dtype)
    dv = pl.dot(p.astype(qkv.dtype).T, dy).astype(qkv.dtype)
    pl.store(result, index, dq)
    pl.store(result, (index[0], index[1], index[2] + HEADS * WIDTH), dk)
    pl.store(result, (index[0], index[1], index[2] + 2 * HEADS * WIDTH), dv)


def _forward_bias_kernel(qkv, bias, present, output):
    batch, head = pl.program_id(0), pl.program_id(1)
    rows, columns = jnp.arange(TOKENS), jnp.arange(WIDTH)
    col_q = head * WIDTH + columns
    col_k = col_q + HEADS * WIDTH
    col_v = col_q + 2 * HEADS * WIDTH
    bq = pl.load(bias, (col_q,)).astype(qkv.dtype)
    bk = pl.load(bias, (col_k,)).astype(qkv.dtype)
    bv = pl.load(bias, (col_v,)).astype(qkv.dtype)
    q = pl.load(qkv, (batch, rows[:, None], col_q[None, :])) + bq[None, :]
    k = pl.load(qkv, (batch, rows[:, None], col_k[None, :])) + bk[None, :]
    v = pl.load(qkv, (batch, rows[:, None], col_v[None, :])) + bv[None, :]
    legal = pl.load(present, (batch, rows))
    scores = pl.dot(q, k.T).astype(qkv.dtype).astype(jnp.float32) / WIDTH ** .5
    p = jax.nn.softmax(jnp.where(legal[None, :], scores, -1e9), -1)
    result = pl.dot(p.astype(qkv.dtype), v).astype(qkv.dtype)
    pl.store(output, (batch, rows[:, None], col_q[None, :]), result)


def _backward_bias_kernel(qkv, bias, present, gradient, result, dbias):
    batch, head = pl.program_id(0), pl.program_id(1)
    rows, columns = jnp.arange(TOKENS), jnp.arange(WIDTH)
    col_q = head * WIDTH + columns
    col_k = col_q + HEADS * WIDTH
    col_v = col_q + 2 * HEADS * WIDTH
    bq = pl.load(bias, (col_q,)).astype(qkv.dtype)
    bk = pl.load(bias, (col_k,)).astype(qkv.dtype)
    bv = pl.load(bias, (col_v,)).astype(qkv.dtype)
    q = pl.load(qkv, (batch, rows[:, None], col_q[None, :])) + bq[None, :]
    k = pl.load(qkv, (batch, rows[:, None], col_k[None, :])) + bk[None, :]
    v = pl.load(qkv, (batch, rows[:, None], col_v[None, :])) + bv[None, :]
    dy = pl.load(gradient, (batch, rows[:, None], col_q[None, :]))
    legal = pl.load(present, (batch, rows))
    scores = pl.dot(q, k.T).astype(qkv.dtype).astype(jnp.float32) / WIDTH ** .5
    p = jax.nn.softmax(jnp.where(legal[None, :], scores, -1e9), -1)
    dp = pl.dot(dy, v.T).astype(qkv.dtype).astype(jnp.float32)
    ds = jnp.where(legal[None, :], p * (dp - (p * dp).sum(-1)[:, None]) / WIDTH ** .5, 0.).astype(qkv.dtype)
    dq = pl.dot(ds, k).astype(qkv.dtype)
    dk = pl.dot(ds.T, q).astype(qkv.dtype)
    dv = pl.dot(p.astype(qkv.dtype).T, dy).astype(qkv.dtype)
    pl.store(result, (batch, rows[:, None], col_q[None, :]), dq)
    pl.store(result, (batch, rows[:, None], col_k[None, :]), dk)
    pl.store(result, (batch, rows[:, None], col_v[None, :]), dv)
    pl.store(dbias, (batch, col_q), dq.astype(jnp.float32).sum(0))
    pl.store(dbias, (batch, col_k), dk.astype(jnp.float32).sum(0))
    pl.store(dbias, (batch, col_v), dv.astype(jnp.float32).sum(0))


def _forward_bias(qkv, bias, present):
    if qkv.shape[1:] != (TOKENS, 3 * HEADS * WIDTH) or qkv.dtype != jnp.bfloat16:
        raise ValueError('Fused attention requires BF16 [batch,32,384] QKV')
    batch = qkv.shape[0]
    output = jax.ShapeDtypeStruct((batch, TOKENS, HEADS * WIDTH), qkv.dtype)
    return pl.pallas_call(_forward_bias_kernel, out_shape=output, grid=(batch, HEADS),
        compiler_params=plt.CompilerParams(num_warps=4), name='entity_attention_bias_forward')(qkv, bias, present)


@jax.custom_vjp
def attention_with_bias(qkv, bias, present):
    if jax.default_backend() != 'gpu':
        return reference(qkv + bias.astype(qkv.dtype), present)
    return _forward_bias(qkv, bias, present)


def _attention_bias_forward(qkv, bias, present):
    if jax.default_backend() != 'gpu':
        return reference(qkv + bias.astype(qkv.dtype), present), (qkv, bias, present, False)
    return _forward_bias(qkv, bias, present), (qkv, bias, present, True)


def _attention_bias_backward(saved, gradient):
    qkv, bias, present, on_gpu = saved
    if not on_gpu:
        dqkv, db = jax.vjp(lambda x, b: reference(x + b.astype(x.dtype), present), qkv, bias)[1](gradient)
        return dqkv, db, None
    batch = qkv.shape[0]
    outputs = (jax.ShapeDtypeStruct(qkv.shape, qkv.dtype),
               jax.ShapeDtypeStruct((batch, 3 * HEADS * WIDTH), jnp.float32))
    dqkv, db_part = pl.pallas_call(_backward_bias_kernel, out_shape=outputs, grid=(batch, HEADS),
        compiler_params=plt.CompilerParams(num_warps=4), name='entity_attention_bias_backward')(qkv, bias, present, gradient)
    return dqkv, db_part.sum(0).astype(bias.dtype), None


attention_with_bias.defvjp(_attention_bias_forward, _attention_bias_backward)


@jax.custom_vjp
def _attention_nobias(qkv, present):
    if jax.default_backend() != 'gpu':
        return reference(qkv, present)
    return _forward(qkv, present)


def _attention_forward(qkv, present):
    if jax.default_backend() != 'gpu':
        return reference(qkv, present), (qkv, present, False)
    return _forward(qkv, present), (qkv, present, True)


def _attention_backward(saved, gradient):
    qkv, present, on_gpu = saved
    if not on_gpu:
        return jax.vjp(lambda x:reference(x, present), qkv)[1](gradient)[0], None
    result = pl.pallas_call(_backward_kernel, out_shape=jax.ShapeDtypeStruct(qkv.shape, qkv.dtype),
        grid=(qkv.shape[0], HEADS), compiler_params=plt.CompilerParams(num_warps=4),
        name='entity_attention_backward')(qkv, present, gradient)
    return result, None


_attention_nobias.defvjp(_attention_forward, _attention_backward)


def attention(qkv, present, bias=None):
    return _attention_nobias(qkv, present) if bias is None else attention_with_bias(qkv, bias, present)
