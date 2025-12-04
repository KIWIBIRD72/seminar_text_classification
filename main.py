import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from src.utils.loader import load_data
from src.utils.calc_salary_log import calc_salary_log1p
from src.processing.preprocess import Preprocess
from src.schemas.salary_log_schema import SalaryLogSchema
from src.processing.indexing import Indexing
from src.utils.remove_unrecognized_companies import remove_unrecognized_companies
from src.utils.categorical_vectorizer import CategoricalVectorizer
from src.models.salary_predictor import SalaryPredictor
from src.utils.batch import make_batch
from src.configs.settings import TARGET_COLUMN, BATCH_SIZE, EPOCHS
from src.utils.iterate_minibatches import iterate_minibatches
from src.utils.print_metrics import print_metrics

if __name__ == "__main__":
    raw_data = load_data()
    salary_logs = calc_salary_log1p(raw_data)

    # Стадия препроцессинга
    preprocess = Preprocess(data=raw_data)
    preprocess.tokenize_text()
    data = preprocess.data
    # мерж данных
    data[SalaryLogSchema.Log1pSalary] = salary_logs[SalaryLogSchema.Log1pSalary]
    # подсчет уникальных токенов
    token_counts = preprocess.count_tokens()

    # Индексирование
    indexing = Indexing()
    popular_tokens = indexing.get_most_popular_tokens(token_counts)
    token_to_id = indexing.to_reverse_index(popular_tokens)

    UNK_IX, PAD_IX = map(token_to_id.get, [indexing.UNK, indexing.PAD])
    if UNK_IX == None or PAD_IX == None:
        raise ValueError('UNK_IX or PAD_IX has None index')

    remove_unrecognized_companies(data)

    categorical_vectorizer = CategoricalVectorizer(df=data)

    data_train, data_val = train_test_split(
        data, test_size=0.2, random_state=42)
    data_train.index = range(len(data_train))
    data_val.index = range(len(data_val))
    print("Train size = ", len(data_train))
    print("Validation size = ", len(data_val))

    model = SalaryPredictor(n_tokens=len(token_counts), n_cat_features=len(
        categorical_vectorizer.instance.vocabulary_))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}")
    model = model.to(device)

    batch = make_batch(
        data=data_train[:100],
        device=device,
        token_to_id=token_to_id,
        unk_ix=UNK_IX,
        pad_ix=PAD_IX,
        categorical_vectorizer=categorical_vectorizer
    )

    criterion = nn.MSELoss()
    dummy_pred = model(batch)
    dummy_loss = criterion(dummy_pred, batch[TARGET_COLUMN])

    criterion = nn.MSELoss(reduction='sum')
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)

    for epoch in range(EPOCHS):
        print(f"epoch: {epoch}")
        model.train()
        for i, batch in tqdm(enumerate(
            iterate_minibatches(
                data=data_train,
                batch_size=BATCH_SIZE,
                device=device,
                unk_ix=UNK_IX,
                pad_ix=PAD_IX,
                categorical_vectorizer=categorical_vectorizer,
                token_to_id=token_to_id
            )),
            total=len(data_train) // BATCH_SIZE
        ):
            pred = model(batch)
            loss = criterion(pred, batch[TARGET_COLUMN])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        print_metrics(model=model,
                      data=data_val,
                      device=device,
                      batch_size=BATCH_SIZE,
                      unk_ix=UNK_IX,
                      pad_ix=PAD_IX,
                      categorical_vectorizer=categorical_vectorizer,
                      token_to_id=token_to_id)

        if device == "mps":
            torch.mps.empty_cache()
