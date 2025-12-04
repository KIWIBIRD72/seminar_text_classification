import pandera.pandas as pa
from pandera.typing import Series


class SalaryLogSchema(pa.DataFrameModel):
    """
    Схема для обработанных зарплатных данных
    """
    Log1pSalary: Series[float]
