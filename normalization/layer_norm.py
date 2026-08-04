import jax
import jax.numpy as jnp
from ..mtypes import Tensor, Shape, Any, Callable, Params, PRNGKey


class LayerNorm:
    def __init__(self, embed_dim : int, eps : float = 1e-9, **kwargs) -> None:
        self.eps = eps
        self.embed_dim = embed_dim

        
    def init(self, key : PRNGKey) -> Params:
        gamma = jnp.ones((self.embed_dim,)) 
        beta  = jnp.zeros((self.embed_dim,))
        return {'beta': beta, 'gamma': gamma}
    
    def __call__(self, params : Params, x : Tensor, key : PRNGKey, training : bool = True) -> Tensor:
        mean       = x.mean(axis=-1,keepdims=True)
        centered   = x - mean
        variance   = jnp.square(centered).mean(axis=-1,keepdims=True)
        normalised = centered / jnp.sqrt(variance+self.eps)
        return normalised * params['gamma'] + params['beta']

    
