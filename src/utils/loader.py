import pandas as pd
import numpy as np
from pandera.typing import DataFrame

from src.schemas.job_schema import JobSchema
from src.configs.settings import TRAIN_REVIEW_DATA_CSV
from src.schemas.salary_log_schema import SalaryLogSchema


def load_data() -> DataFrame[JobSchema]:
    """
    Чтение и валидация сырых данных из файла Train_rev
    """
    df = pd.read_csv(TRAIN_REVIEW_DATA_CSV)
    return JobSchema.validate(df)


def calc_salary_log1p(data: DataFrame[JobSchema]) -> DataFrame[SalaryLogSchema]:
    """
    Вычисление логарифма зарплат сотрудников (поле: SalaryNormalized)
    """
    log_salary = np.log1p(data[JobSchema.SalaryNormalized]).astype(np.float64)
    return SalaryLogSchema.validate(
        pd.DataFrame({"Log1pSalary": log_salary}, index=data.index)
    )
