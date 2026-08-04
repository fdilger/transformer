import jax
import jax.numpy as jnp
from math import prod
from ..mtypes import Tensor, Shape, Any, Callable, Params, PRNGKey



def sigmoid(x):
    return 1 / (1+jnp.exp(-x))


def softmax(x):
    logits = x - jnp.max(x, axis=-1, keepdims=True)
    exps = jnp.exp(logits)
    return exps / exps.sum(axis=-1,keepdims=True)

def log_softmax(x):
    logits = x - jnp.max(x, axis=-1, keepdims=True)
    return logits - jnp.log(jnp.exp(logits).sum(axis=-1, keepdims=True))

def crossentropy(targets,logits,eps=1e-10):
    probs = softmax(logits)
    logprobs = jnp.log(probs+eps)
    target_logprobs = jnp.take_along_axis(logprobs, jnp.expand_dims(targets, axis=-1), axis=-1)
    loss = -jnp.mean(target_logprobs)
    return loss

def count_params(params : Params) -> int:
    if isinstance(params,jax.Array):
        return prod(params.shape)
    if isinstance(params,dict):
        return sum(count_params(item) for item in params.values())
    return 1
        
def dropout(x, rate, key, training=True):
    """Dropout using jnp.where for explicit masking."""
    if not training or rate == 0:
        return x
    
    keep_prob = 1 - rate
    mask = jax.random.bernoulli(key, keep_prob, shape=x.shape)
    
    # Use where to conditionally apply scaling
    return jnp.where(mask, x / keep_prob, 0.0)