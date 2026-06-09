# Machine Learning From Scratch

Портфолио учебных ML-проектов: от базового EDA и линейных моделей до собственных реализаций деревьев, бустинга, снижения размерности и кластеризации.

Главная цель репозитория - показать не только умение запускать готовые библиотеки, но и понимание внутренней логики алгоритмов: метрик, split-ов, регуляризации, feature engineering, validation, оптимизации и реализации моделей с нуля.

## Как устроен репозиторий

Каждый проект лежит в отдельной папке и читается независимо.

- `README.md` внутри проекта - теория, контекст и краткая логика эксперимента.
- `main.ipynb` - основной ноутбук с кодом, результатами и выводами.
- `modules/` или `scripts/` - собственные реализации алгоритмов и вспомогательный код.
- `data/` создается локально после `gdown`-загрузки.



## Как запустить

Инструкция для macOS.

### 1. Создать окружение

```bash
python3 -m venv MLFS.venv
source MLFS.venv/bin/activate
```

### 2. Установить зависимости

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Запустить ноутбук

Лучше запускать каждый проект из его папки, потому что данные и локальные модули подключаются через относительные пути.

### 4. Загрузить данные

В начале ноутбуков есть `gdown`-ячейки. Их нужно выполнить перед основным кодом.

Для больших наборов файлов, например картинок в ML6, данные загружаются архивом и затем распаковываются в `data/`.

## Проекты

| # | Проект | Что внутри |
|---|--------|------------|
| 1 | [Introduction](1_Introduction/) | EDA, базовая статистика, первые ML-задачи и общая карта Classic ML |
| 2 | [Supervised Learning](2_Supervised_Learning/) | Линейная регрессия, аналитическое решение, градиентный спуск, L1/L2/ElasticNet, нормализация |
| 3 | [Validation](3_Validation/) | Собственные split-ы, K-Fold, Group/Stratified/Date split, feature selection, Grid/Random Search, Optuna |
| 4 | [Classification](4_Classification/) | Бинарная классификация, time split, метрики, свои Logistic Regression/KNN/Naive Bayes, feature generation, tuning |
| 5 | [Decision Trees](5_Decision_Trees/) | Собственные Decision Tree, Random Forest, Extra Trees, GBDT, сравнение с CatBoost/XGBoost/LightGBM |
| 6 | [Dimensionality Reduction](6_Dimensionality_Reduction/) | PCA, SVD, Randomized SVD, t-SNE, UMAP, LLE, sparse features, сжатие изображений, SVD для видео |
| 7 | [Clustering](7_Clustering/) | Собственные K-Means и DBSCAN, sklearn clustering, silhouette, GMM, cluster labels как признаки |

## Краткая выжимка

### 1. Introduction

Первый проект задает базовый контекст: какие задачи решает Classic ML, где используются классификация, регрессия, кластеризация, ранжирование, аномалии и снижение размерности.

### 2. Supervised Learning

Фокус на линейных моделях: как устроена линейная регрессия, чем отличаются аналитическое решение и градиентный спуск, зачем нужны регуляризация и нормализация. Отдельно разобраны Lasso, Ridge и ElasticNet.

### 3. Validation

Проект про корректную оценку качества. Реализованы разные split-стратегии и cross-validation генераторы, затем они сравниваются со sklearn. Дополнительно проверяются feature selection и подбор гиперпараметров.

### 4. Classification

Полный classification pipeline на задаче `IsBadBuy`: time-based split, preprocessing, метрики классификации, собственные реализации базовых моделей, feature generation, feature selection и Optuna tuning.

### 5. Decision Trees

Самый насыщенный проект по собственным моделям. Реализованы дерево классификации, дерево регрессии, Random Forest, Extra Trees и GBDT. Модели сравниваются с библиотечными бустингами и проверяются на validation/test.

### 6. Dimensionality Reduction

Проект показывает снижение размерности на разных типах данных: sparse user-item матрица, MNIST, изображения, видео и лица. SVD используется не только как теория, но и как практический инструмент для сжатия, выделения фона и работы в latent-пространстве.

### 7. Clustering

Проект про группировку объектов недвижимости. Реализованы K-Means и DBSCAN, проведено сравнение с sklearn-алгоритмами, рассчитан silhouette score и проверено, помогают ли cluster labels как признаки для модели цены.

## Что показывает репозиторий

- понимание базовой математики ML-алгоритмов;
- умение реализовывать модели и метрики с нуля;
- аккуратную работу с validation и split-стратегиями;
- сравнение custom-реализаций с промышленными библиотеками;
- работу с табличными, sparse, image и video data;
- умение превращать учебные задания в читаемые portfolio-проекты.
