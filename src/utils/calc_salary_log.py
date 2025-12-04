import numpy as np
import pandas as pd
from pandera.typing import DataFrame

from src.schemas.job_schema import JobSchema
from src.schemas.salary_log_schema import SalaryLogSchema


def calc_salary_log1p(data: DataFrame[JobSchema]) -> DataFrame[SalaryLogSchema]:
    """
    Вычисление логарифма для SalaryNormalized
    """
    log_salary = np.log1p(data[JobSchema.SalaryNormalized]).astype(np.float64)
    return SalaryLogSchema.validate(
        pd.DataFrame({SalaryLogSchema.Log1pSalary: log_salary},
                     index=data.index)
    )
