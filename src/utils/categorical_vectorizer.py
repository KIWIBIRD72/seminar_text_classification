import numpy as np
from sklearn.feature_extraction import DictVectorizer
from pandera.typing import DataFrame

from src.schemas.job_schema import JobSchema


class CategoricalVectorizer:
    def __init__(self, df: DataFrame[JobSchema]):
        self.categorical_vectorizer = DictVectorizer(
            dtype=np.float32, sparse=False)
        self.categorical_columns = [
            "Category", "Company", "LocationNormalized", "ContractType", "ContractTime"]
        self.df = df
        self.categorical_vectorizer.fit(
            self.df[self.categorical_columns].apply(dict, axis=1))

    @property
    def instance(self):
        return self.categorical_vectorizer
