from modules.imports import np

class my_KMeans:
    """K-Means clustering implemented from scratch.

    Parameters
    ----------
    n_clusters : int, default=5
        Number of clusters and centroids to learn.
    n_iters : int, default=200
        Number of centroid update iterations.

    Attributes
    ----------
    labels : ndarray
        Matrix with original feature values and assigned cluster id.
    centroids : ndarray
        Learned cluster centers.
    distortion : float
        Sum of squared distances from points to assigned centroids.
    """

    def __init__(self, n_clusters : int = 5, n_iters : int = 200):
        self.n_clusters = n_clusters
        self.n_iters = n_iters
        self.rng = np.random.default_rng(42)
        self.centroids = None

    def fit(self, df, features):
        """Fit centroids on selected dataframe columns.

        Parameters
        ----------
        df : pandas.DataFrame
            Source dataframe with clustering features.
        features : list[str]
            Columns used for distance calculation.
        """

        self.X = df[features].to_numpy()
        self.features = features
        rng = self.rng
        X = self.X
        x_len = len(X)
        idxs = np.arange(x_len)

        c_idx = rng.choice(idxs, self.n_clusters)
        self.centroids = X[c_idx]

        for n in range(self.n_iters):
            self.create_clusters()
        
        self.distortion = np.sum((X - self.centroids[self.labels[:, 2].astype(int)]) ** 2)

    def create_clusters(self):
        """Assign points to nearest centroids and update centroid positions."""

        X = self.X
        centroids = self.centroids
        dist = np.sum(np.square(X[:, None, :] - centroids[None, :, :]), axis = 2)
        clusters =  np.argmin(dist, axis = 1)

        self.labels = np.column_stack([X, clusters])
        self.centroids = np.array([X[clusters == k].mean(axis=0) for k in range(len(centroids))])


    def predict(self, df):
        """Assign clusters to new rows using learned centroids."""

        X_new = df[self.features].to_numpy()
        dist = np.sum(np.square(X_new[:, None, :] - self.centroids[None, :, :]), axis=2)

        return np.argmin(dist, axis=1)
    

class my_DBscan:
    """DBSCAN clustering implemented from scratch.

    Parameters
    ----------
    eps : float, default=0.01
        Neighborhood radius. Points within this distance are treated as
        neighbors.
    min_samples : int, default=5
        Minimum number of neighbors required to start or expand a dense region.

    Attributes
    ----------
    clusters : ndarray
        Cluster ids for fitted rows. Noise points are marked as -1.
    labels : ndarray
        Matrix with original feature values and assigned cluster id.
    """

    def __init__(self, eps=0.01, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, df, features):
        """Find dense regions on selected dataframe columns."""

        self.X = df[features].to_numpy()
        X = self.X
        n = len(X)
        self.features = features

        clusters = np.zeros(n, dtype=int)
        cluster_id = 0

        for i in range(n):
            
            if clusters[i] != 0:
                continue

            neigh = self.get_neighbors(i)

            if len(neigh) < self.min_samples:
                clusters[i] = -1
                continue

            cluster_id += 1
            clusters[i] = cluster_id

            queue = list(neigh)

            while queue:
                j = queue.pop()

                if clusters[j] > 0:
                    continue

                clusters[j] = cluster_id

                neigh_j = self.get_neighbors(j)

                if len(neigh_j) >= self.min_samples:
                    queue.extend(neigh_j)

        self.clusters = clusters
        self.labels = np.column_stack([X, clusters])

    def get_neighbors(self, i):
        """Return indexes of fitted points inside `eps` radius from point `i`."""

        X = self.X
        dist = np.sum((X - X[i]) ** 2, axis=1)
        return np.where(dist <= self.eps ** 2)[0]

    def predict(self, df):
        """Assign new rows to an existing DBSCAN cluster or mark them as noise."""

        X_new = df[self.features].to_numpy()
        preds = []

        for x in X_new:
            dist = np.sum((self.X - x) ** 2, axis=1)
            neigh = np.where(dist <= self.eps ** 2)[0]
            neigh = neigh[self.clusters[neigh] != -1]

            preds.append(-1 if len(neigh) == 0 else self.clusters[neigh[0]])

        return np.array(preds)
        

    def test_clustering(df, features, n_clusters=30, eps=0.01, min_samples=10):
        X = df[features].to_numpy()
        X = MinMaxScaler().fit_transform(X)

        result = pd.DataFrame(columns=["model", "silhouette_score", "time_sec"])

        models = [
            ("KMeans", KMeans(n_clusters=n_clusters, random_state=42)),
            ("DBSCAN", DBSCAN(eps=eps, min_samples=min_samples)),
            ("Agglomerative", AgglomerativeClustering(n_clusters=n_clusters)),
            ("GaussianMixture", GaussianMixture(n_components=n_clusters, random_state=42))
        ]

        for name, model in models:
            start = time.perf_counter()

            labels = model.fit_predict(X)

            end = time.perf_counter()

            mask = labels != -1

            if len(np.unique(labels[mask])) > 1:
                score = SC(X[mask], labels[mask])
            else:
                score = np.nan

            result.loc[len(result)] = [name, score, end - start]

        return result
