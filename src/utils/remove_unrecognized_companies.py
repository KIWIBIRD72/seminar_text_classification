from collections import Counter
from pandera.typing import DataFrame

from src.schemas.job_schema import JobSchema


def remove_unrecognized_companies(data: DataFrame[JobSchema], n_companies=1000):
    """
    Изменение колонки Company мутируя список компаний

    :param n_companies: Сколько повторов должно быть для комапании, чтобы она считалась популярной
    """
    top_companies, top_counts = zip(
        *Counter(data[JobSchema.Company]).most_common(n_companies))
    recognized_companies = set(top_companies)

    data[JobSchema.Company] = data[JobSchema.Company].apply(
        lambda comp: comp if comp in recognized_companies else "Other")
