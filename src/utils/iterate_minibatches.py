import numpy as np

from src.utils.batch import make_batch
from src.schemas.types import DeviceType
from src.schemas.types import UnkIxType, PadIxType, DeviceType, TokenToIdType
from src.utils.categorical_vectorizer import CategoricalVectorizer


def iterate_minibatches(
    data,
    device: DeviceType,
    token_to_id: TokenToIdType,
    unk_ix: UnkIxType,
    pad_ix: PadIxType,
    categorical_vectorizer: CategoricalVectorizer,
    batch_size=256,
    shuffle=True,
    cycle=False
):
    """
    iterates minibatches of data in random order
    """
    while True:
        indices = np.arange(len(data))
        if shuffle:
            indices = np.random.permutation(indices)

        for start in range(0, len(indices), batch_size):
            batch = make_batch(
                data=data.iloc[indices[start: start + batch_size]],
                device=device,
                token_to_id=token_to_id,
                unk_ix=unk_ix,
                pad_ix=pad_ix,
                categorical_vectorizer=categorical_vectorizer
            )
            yield batch

        if not cycle:
            break
