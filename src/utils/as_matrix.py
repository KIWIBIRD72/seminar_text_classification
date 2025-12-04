import numpy as np
from numpy.typing import NDArray
from typing import Any, Sequence

from src.schemas.types import TokenToIdType


def as_matrix(
    sequences: Sequence[Sequence[str]] | Any,
    pad_ix: int,
    unk_ix: int,
    token_to_id: TokenToIdType,
    max_len: int | None = None
) -> NDArray[np.integer]:
    """
    Convert a list of tokens into a matrix with padding
    """
    shape_len = min(max(map(len, sequences)), max_len or float("inf"))
    shape = (len(sequences), shape_len)
    matrix = np.full(shape, pad_ix, dtype=np.int32)  # type: ignore

    for i, seq in enumerate(sequences):
        ids = [token_to_id.get(w, unk_ix) for w in seq[:max_len]]
        matrix[i, :len(ids)] = ids

    return matrix
