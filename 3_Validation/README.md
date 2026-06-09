# Validation

## 1. Идея проекта

В этом проекте фокус не на новой модели, а на том, как организовать корректную оценку качества.

Я сделал отдельный feature engineering, сшил train и test в один общий датасет с единой структурой признаков, а затем сам реализовал разные схемы split-а и cross-validation.

Основной вопрос проекта: как меняется оценка модели в зависимости от того, как именно мы делим данные.

## 2. Общий датасет и feature engineering

Сначала train и test приводятся к общей схеме колонок.

`interest_level` удаляется, потому что есть только в train. После этого данные объединяются в один датафрейм.

Для `features` создаются бинарные признаки по самым частым amenities:

```text
has_Elevator
has_Dishwasher
has_Doorman
...
```

Так получается единая матрица признаков, поверх которой дальше проверяются разные стратегии разбиения.

## 3. Собственные split-ы

В ноутбуке реализован свой класс для разбиения данных:

- случайный train/test split;
- train/validation/test split;
- split по одной дате;
- split на train/validation/test по двум датам.

Дата `created` используется для проверки временных разбиений.

## 4. Собственные K-Fold генераторы

Дальше реализованы генераторы индексов для cross-validation:

- обычный K-Fold;
- Group split;
- Stratified split;
- Date split.

Все генераторы возвращают пары индексов `(train_idx, test_idx)`, поэтому их можно подставлять в один общий training loop.

## 5. Сравнение со sklearn

Свои split-ы сравниваются с реализациями из `sklearn`:

- `KFold`;
- `GroupKFold`;
- `StratifiedKFold`;
- `TimeSeriesSplit`.

Сравнение идет на одной модели и одной метрике, чтобы отличалась только схема разбиения.

## 6. Feature selection

После validation-блоков проверяется отбор признаков.

В проекте используются:

- Lasso coefficients;
- простой score через корреляцию и долю непустых значений;
- permutation importance;
- SHAP values.

После выбора top-признаков модель переобучается только на них, а качество сравнивается с полной моделью.

## 7. Hyperparameter search

Для ElasticNet реализованы два собственных поиска:

- Grid Search;
- Random Search.

Затем отдельно проверяется Optuna, где objective считает средний MAE через cross-validation loop.

Notebook: [main.ipynb](main.ipynb)
