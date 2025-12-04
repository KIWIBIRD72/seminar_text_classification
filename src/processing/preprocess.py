import ssl
import nltk
import pickle
import hashlib
import string
import pandas as pd
from tqdm import tqdm
from collections import Counter
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from typing import ReadOnly
from pandera.typing import DataFrame

from src.configs.settings import TOKENIZED_DATA_CACHE_FILE
from src.schemas.job_schema import JobSchema


class Preprocess:
    fields_to_preprocess: ReadOnly[tuple] = (
        JobSchema.Title, JobSchema.FullDescription)
    separator: ReadOnly[str] = ' '

    def __init__(self, data: DataFrame[JobSchema]):
        self.data = data.copy()
        self.token_counts = Counter()
        self.punctuation = set(string.punctuation)

        self._install_nltk()
        self.stop_words = set(stopwords.words("english"))

    def _install_nltk(self):
        """
        Установка необходимых ассетов для nltk
        """
        try:
            _context = ssl._create_unverified_context
            ssl._create_default_https_context = _context
        except Exception:
            pass

        nltk.download("punkt")
        nltk.download("punkt_tab")
        nltk.download("stopwords")

    def _hash_data(self) -> str:
        """
        Генерация хеша для сырой даты Train_rev
        """
        relevant = self.data[[
            col for col in self.fields_to_preprocess]].astype(str)
        return hashlib.md5(relevant.to_csv(index=False).encode("utf-8")).hexdigest()

    def tokenize_text(self):
        """
        Токенизация текста. Токенизирует текст для указанных в `fields_to_preprocess` колонок.
        На выход получается `DataFrame[JobSchema]` с токенизированным текстом с разделением через
        пробел
        """
        current_hash = self._hash_data()

        if TOKENIZED_DATA_CACHE_FILE.exists():
            with open(TOKENIZED_DATA_CACHE_FILE, "rb") as f:
                cache = pickle.load(f)
            if cache.get("hash") == current_hash:
                print("Loading tokenized data from cache...")
                self.data = cache["data"]
                return self.data

        for col in self.fields_to_preprocess:
            tokens_list = []
            for text in tqdm(self.data[col], desc=f"Tokenizing {col}", unit="row"):
                if pd.isna(text):
                    tokens_list.append([])
                    continue

                tokens = word_tokenize(str(text).lower())
                tokens = [
                    t for t in tokens if t not in self.stop_words and t not in self.punctuation]
                tokens_list.append(tokens)

            self.data[col] = [self.separator.join(tks) for tks in tokens_list]

        with open(TOKENIZED_DATA_CACHE_FILE, "wb") as f:
            pickle.dump({"hash": current_hash, "data": self.data}, f)

        return self.data

    def count_tokens(self):
        """
        Подсчет уникальных токенов к колонках указанных в
        `fields_to_preprocess`
        """
        self.token_counts.clear()
        for col in self.fields_to_preprocess:
            for tokens in self.data[col]:
                tokens = tokens.split(self.separator) if isinstance(
                    tokens, str) else []
                self.token_counts.update(tokens)
        return self.token_counts
