import json
from collections import Counter

from src.configs.settings import REVERSE_INDEXED_DATA_FILE


class Indexing:
    UNK = "UNK"
    PAD = "PAD"

    def get_most_popular_tokens(self, token_counts: Counter, min_repeats=10) -> list[str]:
        """
        Сортировка топ токенов, которые повторятся в текстах
        не менее `min_repeats` раз
        """
        popular = [t for t, c in token_counts.items() if c >= min_repeats]
        print(f"Top tokens length: {len(popular)}")
        return popular

    def to_reverse_index(self, tokens, include_markers=True, dump=False) -> dict[str, int]:
        """
        Составление словаря token_to_id, где каждому токену из списка tokens сопоставляется его индекс

        :param include_markers: Включать ли спец символы `UNK` и `PAD`
        """
        if include_markers:
            tokens = [self.PAD, self.UNK] + tokens

        token_to_id = {token: idx for idx, token in enumerate(tokens)}

        if dump:
            with open(REVERSE_INDEXED_DATA_FILE, "w") as f:
                json.dump(token_to_id, f, indent=2)

        return token_to_id
