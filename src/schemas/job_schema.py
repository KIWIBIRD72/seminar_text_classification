import pandera.pandas as pa
from pandera.typing import Series

from src.configs.settings import MISSING_SYMBOL


class JobSchema(pa.DataFrameModel):
    """
    Схема данных для `Train_rev1.csv` файла
    """
    Id: Series[int]
    Title: Series[str] | None = pa.Field(default=MISSING_SYMBOL, coerce=True)
    FullDescription: Series[str] = pa.Field(coerce=True)
    LocationRaw: Series[str] = pa.Field(coerce=True)
    LocationNormalized: Series[str] = pa.Field(coerce=True)
    ContractType: Series[str] | None = pa.Field(
        default=MISSING_SYMBOL, coerce=True)
    ContractTime: Series[str] | None = pa.Field(
        default=MISSING_SYMBOL, coerce=True)
    Company: Series[str] | None = pa.Field(default=MISSING_SYMBOL, coerce=True)
    Category: Series[str] = pa.Field(coerce=True)
    SalaryRaw: Series[str] = pa.Field(coerce=True)
    SalaryNormalized: Series[int] = pa.Field(coerce=True)
    SourceName: Series[str] | None = pa.Field(
        default=MISSING_SYMBOL, coerce=True)
