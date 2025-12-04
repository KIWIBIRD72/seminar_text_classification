import numpy as np
import torch
from pandera.typing import DataFrame

from src.utils.as_matrix import as_matrix
from src.configs.settings import TARGET_COLUMN
from src.schemas.job_schema import JobSchema
from src.schemas.types import UnkIxType, PadIxType, DeviceType, TokenToIdType, Batch
from src.utils.categorical_vectorizer import CategoricalVectorizer


def apply_word_dropout(matrix, keep_prop, replace_with: UnkIxType, pad_ix: PadIxType):
    dropout_mask = np.random.choice(
        2, np.shape(matrix), p=[keep_prop, 1 - keep_prop])
    dropout_mask &= matrix != pad_ix
    return np.choose(dropout_mask, [matrix, np.full_like(matrix, replace_with)])


def to_tensors(batch: Batch, device: DeviceType):
    batch_tensors = dict()
    for key, arr in batch.items():
        if key in ["FullDescription", "Title"]:
            batch_tensors[key] = torch.tensor(
                arr, device=device, dtype=torch.int64)
        else:
            batch_tensors[key] = torch.tensor(arr, device=device)
    return batch_tensors


def make_batch(
    data: DataFrame[JobSchema],
    token_to_id: TokenToIdType,
    device: DeviceType,
    unk_ix: UnkIxType,
    pad_ix: PadIxType,
    categorical_vectorizer: CategoricalVectorizer,
    max_len=None,
    word_dropout=0
):
    """
    Creates a keras-friendly dict from the batch data.
    :param word_dropout: replaces token index with UNK_IX with this probability
    :returns: a dict with {'title' : int64[batch, title_max_len]
    """
    if unk_ix == None or pad_ix == None:
        raise ValueError('UNK_IX or PAD_IX has None index')
    batch: Batch = {
        'Title': as_matrix(data["Title"].values, max_len=max_len, unk_ix=unk_ix, pad_ix=pad_ix, token_to_id=token_to_id),
        'FullDescription': as_matrix(data["FullDescription"].values, max_len=max_len, unk_ix=unk_ix, pad_ix=pad_ix, token_to_id=token_to_id),
        'Categorical': categorical_vectorizer.instance.transform(data[categorical_vectorizer.categorical_columns].apply(dict, axis=1))
    }

    if word_dropout != 0:
        batch["FullDescription"] = apply_word_dropout(
            batch["FullDescription"], 1. - word_dropout, replace_with=unk_ix, pad_ix=pad_ix)

    if TARGET_COLUMN in data.columns:
        batch[TARGET_COLUMN] = data[TARGET_COLUMN].values.astype('float32')

    return to_tensors(batch, device)
