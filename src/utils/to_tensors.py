import torch

from src.schemas.job_schema import JobSchema
from src.schemas.types import DeviceType


def to_tensors(batch, device: DeviceType):
    res = {}
    for key, val in batch.items():
        if key in [JobSchema.FullDescription, JobSchema.Title]:
            res[key] = torch.tensor(val, device=device, dtype=torch.int64)
        else:
            res[key] = torch.tensor(val, device=device)
    return res
