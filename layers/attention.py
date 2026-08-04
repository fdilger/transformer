import jax
import jax.numpy as jnp

from jax import random
from ..utils.utils import softmax,dropout
from ..layers.rope import Rope
from ..mtypes import Tensor, Params, PRNGKey, Cache

class Attention:
    def __init__(
            self,
            num_heads : int,
            embed_dim : int,
            seq_len   : int,
            mask      : Tensor,
            dropout   : float
    ) -> None:

        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.head_dim  = embed_dim // num_heads
        self.mask      = mask
        self.dropout   = dropout
        self.rope      = Rope(self.head_dim, seq_len)

    def init(self, key : PRNGKey):
        keys      = jax.random.split(key, 4)
        scale     = jnp.sqrt(1/self.embed_dim)
        in_shape  = (self.num_heads, self.embed_dim, self.head_dim)
        out_shape = (self.num_heads, self.head_dim, self.embed_dim)
        
        wq = jax.random.normal(keys[0], in_shape)  * scale
        wk = jax.random.normal(keys[1], in_shape)  * scale
        wv = jax.random.normal(keys[2], in_shape)  * scale
        wo = jax.random.normal(keys[3], out_shape) * scale

        return {
            'query_proj' : wq,
            'key_proj'   : wk,
            'value_proj' : wv,
            'out_proj'   : wo
        }

    def init_cache(self, batch_size : int, fill : float = 0.0) -> Cache:
        # window is taken from the mask so the two can never drift apart
        window = self.mask.shape[-1]
        shape  = (batch_size, self.num_heads, window, self.head_dim)
        return {
            'k'   : jnp.full(shape, fill),
            'v'   : jnp.full(shape, fill),
            'pos' : jnp.int32(0),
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

        key1, key2 = jax.random.split(key)

        
        queries = jnp.einsum('btc,ncj->bntj', x, params['query_proj'])
        k       = jnp.einsum('btc,ncj->bntj', x, params['key_proj'])
        v       = jnp.einsum('btc,ncj->bntj', x, params['value_proj'])

        if cache is None:
            keys, values = k, v
            q_pos = None                     
            mask  = self.mask
        else:
            assert x.shape[1] == 1, f'decode expects one token, got {x.shape[1]}'
            pos    = cache['pos']
            keys   = cache['k'].at[..., pos, :].set(k[:, :, 0, :])
            values = cache['v'].at[..., pos, :].set(v[:, :, 0, :])
            q_pos  = jnp.array([pos])
            mask   = self.mask[q_pos]         

        
        queries  = self.rope(queries, positions=q_pos)
        keys_rot = self.rope(keys)

        scores = jnp.einsum('bntj,bnsj->bnts', queries, keys_rot)
        scores = scores / jnp.sqrt(self.head_dim)
        scores = jnp.where(mask, -jnp.inf, scores)
        scores = softmax(scores)
        scores = dropout(scores, self.dropout, key1, training)

        attended = jnp.einsum('bnts,bnsv-> bntv', scores, values)
        y = jnp.einsum('bntv,nvk->btk', attended, params['out_proj'])
        y = dropout(y, self.dropout, key2, training)

        if cache is None:
            return y
        return y, {'k' : keys, 'v' : values, 'pos' : pos + 1}
    

class vertical_attention:
    def __init__(
            self,
            embed_dim : int,
            sub_dim   : int,
            dropout   : float
    ) -> None:

        self.embed_dim  = embed_dim
        self.sub_dim    = sub_dim
        self.latent_dim = 2 * sub_dim
        self.dropout    = dropout
        
    def init(self, key : PRNGKey):
        keys      = jax.random.split(key, 5)
        scale     = 1/4
        in_shape  = (self.sub_dim,self.latent_dim)
        out_shape = (self.latent_dim,self.sub_dim)
        
        wq = jax.random.normal(keys[0], in_shape)  * scale
        wk = jax.random.normal(keys[1], in_shape)  * scale
        wv = jax.random.normal(keys[2], in_shape)  * scale
        wo = jax.random.normal(keys[3], out_shape) * scale

        return {
            'query_proj' : wq,
            'key_proj'   : wk,
            'value_proj' : wv,
            'out_proj'   : wo,
        }
    
    def __call__(
            self,
            params   : Params,
            x        : Tensor,
            key      : PRNGKey,
            training : bool
        ) -> Tensor:

        key1,key2 = jax.random.split(key)
        x = x.reshape((-1,63,self.embed_dim//self.sub_dim,self.sub_dim))

        queries = jnp.einsum('btkc,cj->btkj', x, params['query_proj'])
        keys    = jnp.einsum('btkc,cj->btkj', x, params['key_proj'])
        values  = jnp.einsum('btkc,cj->btkj', x, params['value_proj'])

        scores = jnp.einsum('btkj,btsj->btks', queries, keys)
        scores = scores / jnp.sqrt(self.latent_dim)
        scores = jax.nn.tanh(scores)
        scores = dropout(scores,self.dropout,key1,training)
        values = jnp.einsum('btks,btsv-> btkv', scores, values)

        y = jnp.einsum('btkv,vl->btkl', values, params['out_proj'])
        y = dropout(y, self.dropout, key2, training)
        return (y+x).reshape((-1,63,self.embed_dim))
    
   





















class LatentAttention:
    # causal masking
    # TODO: implement decoupled rope
    def __init__(self,n_heads,d_model,d_latent,mask):
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model//n_heads
        self.d_latent = d_latent // n_heads
        self.mask = mask
        
    def init(self,key):
        keys  = jax.random.split(key, 6)
        scale = jnp.sqrt(1/self.d_model)
        
        wdkv =  jax.random.normal(keys[0],(self.n_heads,self.d_model, self.d_latent)) * scale
        wdq  =  jax.random.normal(keys[1],(self.n_heads,self.d_model, self.d_latent)) * scale
        wuk  =  jax.random.normal(keys[2],(self.n_heads,self.d_latent,self.d_head))   * scale
        wuv  =  jax.random.normal(keys[3],(self.n_heads,self.d_latent,self.d_head))   * scale
        wuq  =  jax.random.normal(keys[4],(self.n_heads,self.d_latent,self.d_head))   * scale
        wo   =  jax.random.normal(keys[5],(self.n_heads,self.d_head,  self.d_model))  * scale
        return {
            'kv_down_proj' : wdkv,
            'q_down_proj'  : wdq,
            'query_up_proj': wuq,
            'key_up_proj'  : wuk,
            'value_up_proj': wuv,
            'out_proj'     : wo
        }
    
    def __call__(self,params,x,key=None,training=False):

        latent_q = jnp.einsum('btc,ncj->bntj',x,params['q_down_proj'])
        latent_kv = jnp.einsum('btc,ncj->bntj',x,params['kv_down_proj'])

        queries = jnp.einsum('bntj,njs->bnts',latent_q ,params['query_up_proj'])
        keys    = jnp.einsum('bntj,njs->bnts',latent_kv,params['key_up_proj'])
        values  = jnp.einsum('bntj,njs->bnts',latent_kv,params['value_up_proj'])

        att = jnp.einsum('bntj,bnsj->bnts',queries,keys)
        att_scaled = att / jnp.sqrt(self.d_head)
        att_masked = jnp.where(self.mask, -jnp.inf, att_scaled)
        att_scores = softmax(att_masked)
        att_values = jnp.einsum('bnts,bnsv-> bntv',att_scores,values)
        att_output = jnp.einsum('bntv,nvk->btk', att_values,params['out_proj'])
        return att_output
    

class CrossAttention:
    
     def __init__(self,n_heads,d_model,d_k,d_v,mask):
         self.d_model = d_model
         self.n_heads = n_heads
         self.d_head = d_model//n_heads
         self.d_k = d_k
         self.d_v = d_v
         self.mask = mask
         
     def init(self,key):
         d = self.d_head
         keys = jax.random.split(key, 4)
         scale = jnp.sqrt(1/self.d_model)
         wq = jax.random.normal(keys[0],(self.n_heads,self.d_model,self.d_head))    * scale
         wk = jax.random.normal(keys[1],(self.n_heads,self.d_k,    self.d_head))    * scale
         wv = jax.random.normal(keys[2],(self.n_heads,self.d_v,    self.d_head))    * scale
         wo = jax.random.normal(keys[3],(self.n_heads,d,           self.d_model))   * scale
         return {
             'query_proj': wq,
             'key_proj': wk,
             'value_proj': wv,
             'out_proj': wo
         }
     
     def __call__(self,params,q,k,v):
         queries = jnp.einsum('btc,ncj-> bntj',q,params['query_proj'])
         keys = jnp.einsum('btc,ncj->bntj',k,params['key_proj'])
         values = jnp.einsum('btc,ncj->bntj',v,params['value_proj'])
         att = jnp.einsum('bntj,bnsj->bnts',queries,keys)
         # scale by head dim
         att_scaled = att / jnp.sqrt(self.d_head)
         att_masked = jnp.where(self.mask, -jnp.inf, att_scaled)
         att_scores = softmax(att_masked)
         att_values = jnp.einsum('bnts,bnsv-> bntv',att_scores,values)
         att_output = jnp.einsum('bntv,nvk->btk', att_values,params['out_proj'])
         return att_output+q
    
