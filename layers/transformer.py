import jax
import jax.numpy as jnp

from ..mtypes import Tensor, Shape, Any, Callable, Params, PRNGKey, Cache
from ..normalization.layer_norm import LayerNorm
from ..layers.attention import LatentAttention,CrossAttention,Attention, vertical_attention
from ..layers.linear import FFN
from ..utils.utils import softmax

class TransformerDecoderBlock:
    def __init__(
            self,
            num_heads  : int,
            embed_dim  : int,
            ff_dim     : int,
            vocab_size : int,
            seq_len    : int,
            mask       : Tensor,
            dropout    : float, 
            latent_dim : int = None
            ) -> None:


        attention = Attention(num_heads, embed_dim, seq_len, mask, dropout)
        if latent_dim:
            attention = LatentAttention(
                num_heads,
                embed_dim,
                latent_dim,
                mask
            )

        self.layers = {
            'norm1': LayerNorm(embed_dim),
            'att'  : attention,
            'norm2': LayerNorm(embed_dim),
            'ffn'  :  FFN(embed_dim, ff_dim, embed_dim,dropout) #vertical_attention(embed_dim,1,dropout)
        }

    def init(self, key : PRNGKey) -> Params:
        keys = jax.random.split(key,4)
        return {
            name : layer.init(key1)
            for key1,(name,layer) in zip(keys,self.layers.items())
        }

    def init_cache(self, batch_size : int, fill : float = 0.0) -> Cache:
        # mirrors the params tree; only 'att' carries decode state
        return {'att' : self.layers['att'].init_cache(batch_size, fill)}

    def __call__(
            self,
            params   : Params,
            x        : Tensor,
            key      : PRNGKey,
            training = True,
            *,
            cache    : Cache = None
    ) -> Tensor:
        # pre-LN: the residual stream x is only ever added to, never normalised
        att_key, ffn_key = jax.random.split(key)

        h = self.layers['norm1'](params['norm1'], x, None, training)
        if cache is None:
            x = x + self.layers['att'](params['att'], h, att_key, training)
        else:
            att_out, att_cache = self.layers['att'](
                params['att'], h, att_key, training, cache=cache['att']
            )
            x = x + att_out

        h = self.layers['norm2'](params['norm2'], x, None, training)
        x = x + self.layers['ffn'](params['ffn'], h, ffn_key, training)

        if cache is None:
            return x
        return x, {'att' : att_cache}
