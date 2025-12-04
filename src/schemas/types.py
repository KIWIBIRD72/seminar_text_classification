import numpy
from typing import Literal, TypeAlias, TypedDict, Any
from numpy.typing import NDArray


DeviceType: TypeAlias = Literal['cpu', 'cuda', 'mps']
TokenToIdType: TypeAlias = dict[str, int]

UnkIxType: TypeAlias = int
PadIxType: TypeAlias = int


class Batch(TypedDict):
    Title: NDArray[numpy.integer]
    FullDescription: NDArray[numpy.integer]
    Categorical: Any
