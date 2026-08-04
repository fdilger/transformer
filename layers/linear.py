import jax
import jax.numpy as jnp
from ..activations.silu import silu
from ..mtypes import Tensor, Shape, Any, Callable, Params, PRNGKey
from ..utils.utils import dropout

class Embedding:
    def __init__(self, in_dim : int, out_dim : int) -> None:
        self.in_dim = in_dim
        self.out_dim = out_dim
        
    def init(self, key : PRNGKey) -> Params:
        scale = 1/jnp.sqrt(self.in_dim)
        return {'w_embed': jax.random.normal(key,(self.in_dim,self.out_dim))*scale}
    
    def __call__(
            self, 
            params   : Params, 
            x        : Tensor, 
            key      : PRNGKey = None, 
            training : bool    = None,
    ) -> Tensor:
        return jnp.einsum('btc,cj->btj', x, params['w_embed'])
     
class FFN:
    def __init__(
            self,
            in_dim  : int, 
            ff_dim  : int,
            out_dim : int, 
            dropout : float
    ) -> None:
        
        self.in_dim = in_dim
        self.ff_dim = ff_dim
        self.out_dim = out_dim
        self.dropout = dropout
    
    def init(self, key : PRNGKey) -> Params:
        k1, k2 = jax.random.split(key, 2)

        # scale each matrix by its fan-in
        ffn_w1 = jax.random.normal(k1, (self.in_dim, self.ff_dim))  * (1 / jnp.sqrt(self.in_dim))
        ffn_w2 = jax.random.normal(k2, (self.ff_dim, self.out_dim)) * (1 / jnp.sqrt(self.ff_dim))
        return {'ffn_w1': ffn_w1, 'ffn_w2': ffn_w2}

    def __call__(
            self,
            params : Params,
            x : Tensor,
            key : PRNGKey,
            training : bool
    )-> Tensor:

        key1,key2 = jax.random.split(key)
        y = jnp.einsum('btc,cj->btj', x, params['ffn_w1'])
        y = silu(y)
        y = dropout(y, self.dropout,key1,training)
        y = jnp.einsum('btc,cj->btj', y, params['ffn_w2'])
        y = dropout(y, self.dropout,key2,training)
        return y

    
