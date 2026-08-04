import sys

import jax
import jax.numpy as jnp
import optax

jax.config.update('jax_platforms', 'METAL')

from .tokenization.byte_tokenizer import ByteTokenizer
from .model import TransformerDecoder
from .utils.utils import count_params
from .data.checkpoint import save_checkpoint

# config
batch_size    = 128
seq_len       = 128            # tokens per sequence; the model sees seq_len-1 inputs
n_layers      = 7
d_model       = 256
n_heads       = 8
d_ff          = 4 * d_model
dropout       = 0.0
learning_rate = 1e-3
weight_decay  = 1e-4
total_epochs  = 30
val_batches   = 3             # batches held out for validation

print(f"Device: {jax.devices()[0]}")
print(f"Model: {n_layers} layers, {d_model}d, {n_heads} heads")
print(f"Training: batch_size={batch_size}, seq_len={seq_len}, lr={learning_rate}")
print("=" * 50)


def load_tiny_shakespeare_bytes():
    with open('transformer/data/tinyshakespeare/input.txt', 'r', encoding='ascii') as f:
        return f.read().encode('ascii')


def batch_data(tokens, batch_size, seq_len):
    num_batches = len(tokens) // (batch_size * seq_len)
    tokens = tokens[:num_batches * batch_size * seq_len]
    return jnp.reshape(tokens, (num_batches, batch_size, seq_len))


# data: keep everything as int32 token ids; one-hot happens per batch inside loss
raw = load_tiny_shakespeare_bytes()
tokenizer = ByteTokenizer(raw)
tokens = tokenizer.encode(raw)
print(f"Data: {len(tokens):,} tokens | Vocab size: {tokenizer.vocab_size}")

batched = batch_data(tokens, batch_size, seq_len)
xs = batched[:, :, :-1]
ys = batched[:, :, 1:]

train_xs, test_xs = xs[:-val_batches], xs[-val_batches:]
train_ys, test_ys = ys[:-val_batches], ys[-val_batches:]
print(f"Train batches: {train_xs.shape[0]} | Val batches: {test_xs.shape[0]}")

# model
model = TransformerDecoder(
    num_layers = n_layers,
    num_heads  = n_heads,
    embed_dim  = d_model,
    ff_dim     = d_ff,
    vocab_size = tokenizer.vocab_size,
    seq_len    = seq_len,
    dropout    = dropout,
    mask       = jnp.triu(jnp.ones((seq_len - 1, seq_len - 1)), k=1).astype(bool),
)

params = model.init(jax.random.key(43))
print(f"Model parameters: {count_params(params):,}")


opt = optax.chain(
    optax.clip_by_global_norm(1.0),
    optax.adamw(learning_rate=learning_rate, weight_decay=weight_decay),
)
opt_state = opt.init(params)


def loss(params, batch, targets, key, training):
    x      = jax.nn.one_hot(batch, tokenizer.vocab_size)
    logits = model(params, x, key, training)
    return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, targets))


@jax.jit
def train_step(params, opt_state, batch, targets, key):
    val, grads = jax.value_and_grad(loss)(params, batch, targets, key, True)
    grad_norm = optax.global_norm(grads)
    updates, opt_state = opt.update(grads, opt_state, params)
    params = optax.apply_updates(params=params, updates=updates)
    return params, opt_state, val, grad_norm


@jax.jit
def eval_loss(params, batch, targets):
    return loss(params, batch, targets, jax.random.key(0), False)


def validate(params):
    total = sum(eval_loss(params, b, t) for b, t in zip(test_xs, test_ys))
    return total / len(test_xs)


# training loop
print("\nStarting training...")
key = jax.random.key(42)
step_count = 0
val_loss = float('nan')

for epoch in range(total_epochs):
    key, shuffle_key = jax.random.split(key)
    perm = jax.random.permutation(shuffle_key, train_xs.shape[0])

    for batch, targets in zip(train_xs[perm], train_ys[perm]):
        step_count += 1
        key, step_key = jax.random.split(key)
        params, opt_state, train_loss, grad_norm = train_step(
            params, opt_state, batch, targets, step_key
        )

        if step_count % 25 == 0:
            val_loss = validate(params)
        if step_count % 5 == 0:
            msg = (f"Epoch {epoch + 1}/{total_epochs} | step {step_count} | "
                   f"loss {train_loss:.4f} | val {val_loss:.4f} | grad {grad_norm:.4f}")
            sys.stdout.write('\r' + msg.ljust(90))
            sys.stdout.flush()

    if (epoch + 1) % 5 == 0:
        save_checkpoint(f'tinyshakes_fast_epoch_{epoch + 1}', params)
        print(f"\nSaved checkpoint at epoch {epoch + 1}")

print(f"\n\nTraining completed!")
print(f"Final validation loss: {validate(params):.4f}")

save_checkpoint('tinyshakes_fast_final', params)
print("Final model saved!")
