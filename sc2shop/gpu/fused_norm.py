"""Row-tiled FP32 layer normalization with grouped parameter gradients."""
import functools
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

ROWS=16


def _backward_kernel(x,w,mean,inv,dy,dx,dw,db,*,width,columns):
    group=pl.program_id(0);rows=group*ROWS+jnp.arange(ROWS);cols=jnp.arange(columns)
    valid=(rows[:,None]<x.shape[0])&(cols[None,:]<width)
    values=pl.load(x,(rows[:,None],cols[None,:]),mask=valid,other=0.)
    grad=pl.load(dy,(rows[:,None],cols[None,:]),mask=valid,other=0.)
    mu=pl.load(mean,(rows,),mask=rows<x.shape[0],other=0.)
    rstd=pl.load(inv,(rows,),mask=rows<x.shape[0],other=0.)
    weight=pl.load(w,(cols,),mask=cols<width,other=0.)
    normalized=jnp.where(valid,(values-mu[:,None])*rstd[:,None],0.)
    scaled=grad*weight
    out=(scaled-scaled.sum(1)[:,None]/width-normalized*(scaled*normalized).sum(1)[:,None]/width)*rstd[:,None]
    pl.store(dx,(rows[:,None],cols[None,:]),out,mask=valid)
    pl.store(dw,(group,cols),(grad*normalized).sum(0),mask=cols<width)
    pl.store(db,(group,cols),grad.sum(0),mask=cols<width)


def _backward(saved,gradient):
    if jax.default_backend()!='gpu':
        # Small CPU math tests keep the same public forward and derivative.
        x,w,_,_=saved
        return jax.vjp(lambda x,w,b:_reference_forward(x,w,b)[0],x,w,jnp.zeros_like(w))[1](gradient)
    x,w,mean,inv=saved;shape=x.shape;x=x.reshape(-1,shape[-1]);rows,width=x.shape;groups=pl.cdiv(rows,ROWS)
    outputs=(jax.ShapeDtypeStruct(x.shape,jnp.float32),
             jax.ShapeDtypeStruct((groups,width),jnp.float32),jax.ShapeDtypeStruct((groups,width),jnp.float32))
    dx,dw,db=pl.pallas_call(functools.partial(_backward_kernel,width=width,columns=pl.next_power_of_2(width)),
        out_shape=outputs,grid=(groups,),compiler_params=plt.CompilerParams(num_warps=4),name='entity_norm_backward')(
            x,w,mean,inv,gradient.reshape(x.shape))
    return dx.reshape(shape),dw.sum(0),db.sum(0)


def _reference_forward(x,w,b):
    flat=x.reshape(-1,x.shape[-1]);mean=flat.mean(-1)
    centered=flat-mean[:,None]
    inv=jax.lax.rsqrt(jnp.square(centered).mean(-1)+1e-5)
    return ((centered*inv[:,None])*w+b).reshape(x.shape),(x,w,mean,inv)


@jax.custom_vjp
def layer_norm(x,w,b):
    return _reference_forward(x,w,b)[0]


layer_norm.defvjp(_reference_forward,_backward)
