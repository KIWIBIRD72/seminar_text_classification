import torch

from src.utils.iterate_minibatches import iterate_minibatches
from src.schemas.types import DeviceType
from src.configs.settings import TARGET_COLUMN
from src.schemas.types import UnkIxType, PadIxType, DeviceType, TokenToIdType
from src.utils.categorical_vectorizer import CategoricalVectorizer


def print_metrics(
    model,
    data,
    batch_size: int,
    device: DeviceType,
    token_to_id: TokenToIdType,
    unk_ix: UnkIxType,
    pad_ix: PadIxType,
    categorical_vectorizer: CategoricalVectorizer,
    name="",
):
    num_samples = 0.0
    squared_error: torch.Tensor = torch.tensor(0.0, device=device)
    abs_error: torch.Tensor = torch.tensor(0.0, device=device)

    model.eval()
    with torch.no_grad():
        for batch in iterate_minibatches(data=data, batch_size=batch_size, shuffle=False, device=device, token_to_id=token_to_id, unk_ix=unk_ix, pad_ix=pad_ix, categorical_vectorizer=categorical_vectorizer):
            batch_pred = model(batch)
            squared_error += torch.sum(torch.square(batch_pred -
                                                    batch[TARGET_COLUMN]))
            abs_error += torch.sum(torch.abs(batch_pred -
                                             batch[TARGET_COLUMN]))
            num_samples += len(batch_pred)
    mse = squared_error.detach().cpu().numpy() / num_samples
    mae = abs_error.detach().cpu().numpy() / num_samples
    print("%s results:" % (name or ""))
    print("Mean square error: %.5f" % mse)
    print("Mean absolute error: %.5f" % mae)
    return mse, mae
