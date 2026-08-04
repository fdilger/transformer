import jax
import jax.numpy as jnp
import numpy as np
import random as r

from .tokenization.byte_tokenizer import ByteTokenizer
from .model import TransformerDecoder
from .data.checkpoint import load_checkpoint

def load_tiny_shakespeare_bytes():
    with open('transformer/data/tinyshakespeare/input.txt', 'r', encoding='ascii') as f:
        text = f.read()
        return text.encode('ascii')

class Sampler:
    def __init__(self, temp=1.0, top_k=None, top_p=None):
        self.temp = temp
        self.top_k = top_k
        self.top_p = top_p
        self.key = jax.random.key(r.choice([i for i in range(60)]))
    
    def __call__(self, logits):
        if self.temp == 0:
            return jnp.argmax(logits)
        
        logits = logits / self.temp
        # Stable softmax
        logits = logits - jnp.max(logits, axis=-1, keepdims=True)
        self.key, subkey = jax.random.split(self.key)
        sampled = jax.random.categorical(subkey, logits)
        return sampled

def slide_if_full(cache, window):

    pos = int(next(iter(cache.values()))['att']['pos'])
    if pos < window:
        return cache
    return {
        name : {'att' : {
            'k'   : jnp.roll(block['att']['k'], -1, axis=2),
            'v'   : jnp.roll(block['att']['v'], -1, axis=2),
            'pos' : jnp.int32(window - 1),
        }}
        for name, block in cache.items()
    }


def generate_text(params, model, tokenizer, prompt_text="First", max_length=100, temp=0.8):
    vocab  = tokenizer.vocab_size
    window = model.att_mask.shape[-1]         

    @jax.jit
    def decode_step(params, token, cache):
        # one token in, one row of logits out
        x = jax.nn.one_hot(token, vocab)
        return model(params, x, jax.random.key(22), False, cache=cache)

    prompt_tokens = list(tokenizer.encode(prompt_text.encode('ascii'))[:window])
    cache   = model.init_cache(batch_size=1)
    sampler = Sampler(temp=temp)
    generated_tokens = list(prompt_tokens)

    print(f"Generating with prompt: '{prompt_text}' (temp={temp})")
    print("Generated text:")
    print(prompt_text, end="", flush=True)

    # prefill
    logits = None
    for token in prompt_tokens:
        logits, cache = decode_step(params, jnp.array([[token]], dtype=jnp.int32), cache)
        cache = slide_if_full(cache, window)

    # decode
    for _ in range(max_length):
        next_token = int(sampler(logits[0, -1]))
        generated_tokens.append(next_token)
        print(chr(tokenizer.decode(next_token)), end="", flush=True)

        logits, cache = decode_step(params, jnp.array([[next_token]], dtype=jnp.int32), cache)
        cache = slide_if_full(cache, window)

    print("\n")
    return generated_tokens

if __name__ == "__main__":
    # Load data and tokenizer
    print("Loading data...")
    data = load_tiny_shakespeare_bytes()
    tokenizer = ByteTokenizer(data)
    
    print("Initializing model...")
    seq_len = 128
    n_layers = 7
    d_model = 256
    n_heads = 8
    d_ff = 4 * d_model
    
    model = TransformerDecoder(
        num_layers=n_layers,
        embed_dim=d_model,
        ff_dim=d_ff,
        num_heads=n_heads,
        vocab_size=tokenizer.vocab_size,
        seq_len=seq_len,
        dropout = 0.0,
        mask=jnp.triu(jnp.ones((seq_len-1, seq_len-1)), k=1).astype(bool)
    )
    
    # Load checkpoint
    print("Loading checkpoint...")
    try:
        params = load_checkpoint('tinyshakes_fast_epoch_5')
        print("Loaded fast model checkpoint!")
    except Exception as e:
        print(f"Could not load 'tinyshakes_fast_final': {e}")
        try:
            # Try latest epoch checkpoint
            params = load_checkpoint('tinyshakes_fast_epoch_20')
            print("Loaded epoch 20 checkpoint!")
        except Exception as e2:
            print(f"Could not load epoch checkpoint: {e2}")
            print("Using random initialization...")
            key = jax.random.key(42)
            params = model.init(key)
    
    
    print("\n" + "="*60)
    print("FAST MODEL GENERATION TESTS")
    print("="*60)
    
    # Test 1: Greedy sampling
    print("\n1. Greedy sampling (temp=0):")
    generate_text(params, model, tokenizer, "ROMEO", max_length=500, temp=0)
    
    # Test 2: Low temperature  
    print("\n2. Low temperature (temp=0.3):")
    generate_text(params, model, tokenizer, "To be or not", max_length=500, temp=0.3)
    
    # Test 3: Medium temperature
    print("\n3. Medium temperature (temp=0.8):")
    generate_text(params, model, tokenizer, "What light", max_length=500, temp=0.8)
    
    # Test 4: Higher temperature
    print("\n4. Higher temperature (temp=1.2):")
    generate_text(params, model, tokenizer, "Thou", max_length=500, temp=1.2)