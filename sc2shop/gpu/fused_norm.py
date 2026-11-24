"""Row-tiled layer normalization (FP32 stats, input-dtype I/O) with grouped parameter gradients."""
import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt


def _tile_rows(rows):
    return 64 if rows >= 64 else 16


def _forward_kernel(x, w, b, out, mean, inv, *, width, columns, tile_rows):
    group = pl.program_id(0)
    rows = group * tile_rows + jnp.arange(tile_rows)
    cols = jnp.arange(columns)
    valid = (rows[:, None] < x.shape[0]) & (cols[None, :] < width)
    values = pl.load(x, (rows[:, None], cols[None, :]), mask=valid, other=0.).astype(jnp.float32)
    mu = values.sum(1) / width
    centered = jnp.where(valid, values - mu[:, None], 0.)
    rstd = jax.lax.rsqrt((centered * centered).sum(1) / width + 1e-5)
    weight = pl.load(w, (cols,), mask=cols < width, other=0.).astype(jnp.float32)
    bias = pl.load(b, (cols,), mask=cols < width, other=0.).astype(jnp.float32)
    y = ((centered * rstd[:, None]) * weight[None, :] + bias[None, :]).astype(x.dtype)
    pl.store(out, (rows[:, None], cols[None, :]), y, mask=valid)
    pl.store(mean, (rows,), mu, mask=rows < x.shape[0])
    pl.store(inv, (rows,), rstd, mask=rows < x.shape[0])


def _backward_kernel(x, w, mean, inv, dy, dx, dw, db, *, width, columns, tile_rows):
    group = pl.program_id(0)
    rows = group * tile_rows + jnp.arange(tile_rows)
    cols = jnp.arange(columns)
    valid = (rows[:, None] < x.shape[0]) & (cols[None, :] < width)
    values = pl.load(x, (rows[:, None], cols[None, :]), mask=valid, other=0.).astype(jnp.float32)
    grad = pl.load(dy, (rows[:, None], cols[None, :]), mask=valid, other=0.).astype(jnp.float32)
    mu = pl.load(mean, (rows,), mask=rows < x.shape[0], other=0.)
    rstd = pl.load(inv, (rows,), mask=rows < x.shape[0], other=0.)
    weight = pl.load(w, (cols,), mask=cols < width, other=0.).astype(jnp.float32)
    normalized = jnp.where(valid, (values - mu[:, None]) * rstd[:, None], 0.)
    scaled = grad * weight[None, :]
    out = ((scaled - scaled.sum(1)[:, None] / width - normalized * (scaled * normalized).sum(1)[:, None] / width) * rstd[:, None]).astype(x.dtype)
    pl.store(dx, (rows[:, None], cols[None, :]), out, mask=valid)
    pl.store(dw, (group, cols), (grad * normalized).sum(0), mask=cols < width)
    pl.store(db, (group, cols), grad.sum(0), mask=cols < width)


def _reference_forward(x, w, b):
    flat = x.reshape(-1, x.shape[-1]).astype(jnp.float32)
    mean = flat.mean(-1)
    centered = flat - mean[:, None]
    inv = jax.lax.rsqrt(jnp.square(centered).mean(-1) + 1e-5)
    out = ((centered * inv[:, None]) * w + b).astype(x.dtype).reshape(x.shape)
    return out, (x, w, mean, inv)


def _forward(x, w, b):
    if jax.default_backend() != 'gpu':
        return _reference_forward(x, w, b)
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    rows, width = flat.shape
    tile_rows = _tile_rows(rows)
    groups = pl.cdiv(rows, tile_rows)
    outputs = (jax.ShapeDtypeStruct(flat.shape, flat.dtype),
               jax.ShapeDtypeStruct((rows,), jnp.float32),
               jax.ShapeDtypeStruct((rows,), jnp.float32))
    out, mean, inv = pl.pallas_call(
        functools.partial(_forward_kernel, width=width, columns=pl.next_power_of_2(width), tile_rows=tile_rows),
        out_shape=outputs, grid=(groups,), compiler_params=plt.CompilerParams(num_warps=4),
        name='entity_norm_forward')(flat, w, b)
    return out.reshape(shape), (x, w, mean, inv)


def _backward(saved, gradient):
    if jax.default_backend() != 'gpu':
        # Small CPU math tests keep the same public forward and derivative.
        x, w, _, _ = saved
        return jax.vjp(lambda x, w, b: _reference_forward(x, w, b)[0], x, w, jnp.zeros_like(w))[1](gradient)
    x, w, mean, inv = saved
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    rows, width = flat.shape
    tile_rows = _tile_rows(rows)
    groups = pl.cdiv(rows, tile_rows)
    outputs = (jax.ShapeDtypeStruct(flat.shape, flat.dtype),
               jax.ShapeDtypeStruct((groups, width), jnp.float32),
               jax.ShapeDtypeStruct((groups, width), jnp.float32))
    dx, dw, db = pl.pallas_call(
        functools.partial(_backward_kernel, width=width, columns=pl.next_power_of_2(width), tile_rows=tile_rows),
        out_shape=outputs, grid=(groups,), compiler_params=plt.CompilerParams(num_warps=4),
        name='entity_norm_backward')(flat, w, mean, inv, gradient.reshape(flat.shape))
    return dx.reshape(shape), dw.sum(0), db.sum(0)


@jax.custom_vjp
def layer_norm(x, w, b):
    return _forward(x, w, b)[0]


layer_norm.defvjp(_forward, _backward)
