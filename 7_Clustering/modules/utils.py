from modules.imports import *
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline

def test_clustering(df, features, n_clusters=30, eps=0.01, min_samples=10):
    """Compare clustering algorithms on selected numeric features.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset with clustering features and `price` target.
    features : list[str]
        Columns used for clustering.
    n_clusters : int, default=30
        Number of clusters for KMeans and GaussianMixture.
    eps : float, default=0.01
        DBSCAN neighborhood radius after MinMax scaling.
    min_samples : int, default=10
        Minimum number of DBSCAN neighbors required for a core point.

    Returns
    -------
    pandas.DataFrame
        Table with model name, silhouette score, runtime and Lasso coefficient
        of the generated cluster label.
    """

    X = df[features].to_numpy()
    X = MinMaxScaler().fit_transform(X)

    result = pd.DataFrame(columns=["model", "silhouette_score", "time_sec", "labels_imp"])

    models = [
        ("KMeans", KMeans(n_clusters=n_clusters, random_state=42)),
        ("DBSCAN", DBSCAN(eps=eps, min_samples=min_samples)),
        # ("Agglomerative", AgglomerativeClustering(n_clusters=n_clusters)),
        ("GaussianMixture", GaussianMixture(n_components=n_clusters, random_state=42))
    ]

    for name, model in models:
        start = time.perf_counter()

        labels = model.fit_predict(X)

        end = time.perf_counter()

        score = SC(X, labels) if len(np.unique(labels)) > 1 else np.nan

        df_tmp = df.copy()
        df_tmp["labels"] = labels
        X_lasso = df_tmp.drop(columns='price').select_dtypes(include="number")
        y_lasso = df_tmp['price']

        lasso = Pipeline([("scaler", MinMaxScaler()),
                          ("model", Lasso(alpha=0.01, max_iter=10000))
                          ])

        lasso.fit(X_lasso, y_lasso)

        coef = pd.Series(lasso.named_steps["model"].coef_, index=X_lasso.columns)

        cluster_importance = coef["labels"]

        result.loc[len(result)] = [name, score, end - start, cluster_importance]

    return result
