import jax
import jax.numpy as jnp
from jax import Array as Tensor
from jax._src.typing import Shape
from typing import Any, Callable, TypeVar, Union, Sequence, Dict, Optional
from jax import Array
PRNGKey = Array
ArrayLike = Union[Array, Sequence, jnp.ndarray]

Params = Dict[str, Union[Tensor, Dict[str, Any]]]
Cache = Optional[Dict[str, Tensor]]
