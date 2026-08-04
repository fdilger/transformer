import jax
import jax.numpy as jnp

from .layers.transformer import TransformerDecoderBlock
from .layers.linear import Embedding
from .normalization.layer_norm import LayerNorm
from .utils.utils import softmax, log_softmax,crossentropy,count_params
from .mtypes import Tensor, Shape, Any, Callable, Params, PRNGKey, Cache

class TransformerDecoder:
    def __init__(
            self,
            num_layers : int,
            num_heads  : int,
            embed_dim  : int,
            ff_dim     : int,
            vocab_size : int,
            seq_len    : int,
            mask       : Tensor,
            dropout    : float,
            latent_dim : int = None

    ) -> None:
        self.att_mask   = mask 
        self.seq_len    = seq_len
        self.num_layers = num_layers
        self.ff_dim     = ff_dim
        self.embed_dim  = embed_dim
        self.layers     = {'embed' : Embedding(vocab_size,embed_dim)}
        for idx in range(num_layers):
            block_name    = f'block{idx}'
            decoder_block = TransformerDecoderBlock(
                num_heads,
                embed_dim,
                ff_dim,
                vocab_size,
                seq_len,
                mask,
                dropout,
                latent_dim
            )
            self.layers[block_name] = decoder_block
            
        self.layers['norm_out'] = LayerNorm(embed_dim)
        self.layers['out_proj'] = Embedding(embed_dim, vocab_size)

    def init(self, key : PRNGKey) -> Params:
        keys = jax.random.split(key, len(self.layers))
        return {
            name : layer.init(key1)
            for key1,(name,layer) in zip(keys,self.layers.items())
        }

    def init_cache(self, batch_size : int, fill : float = 0.0) -> Cache:
        # only the blocks carry decode state; embed / norm_out / out_proj do not
        return {
            name : layer.init_cache(batch_size, fill)
            for name, layer in self.layers.items()
            if hasattr(layer, 'init_cache')
        }

    def __call__(
            self,
            params   : Params,
            x        : Tensor,
            key      : PRNGKey,
            training : bool,
            *,
            cache    : Cache = None
    ) -> Tensor:
        new_cache = None if cache is None else {}
        for name,layer in self.layers.items():
            key,l_key = jax.random.split(key)
            if cache is not None and name in cache:
                x, new_cache[name] = layer(
                    params[name], x, l_key, training, cache=cache[name]
                )
            else:
                x = layer(params[name],x,l_key,training)

        if cache is None:
            return x
        return x, new_cache

# d_latent = 4*(d_model // n_heads) 
