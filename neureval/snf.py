"""
@author: Federica Colombo
         Psychiatry and Clinical Psychobiology Unit, Division of Neuroscience,
         IRCCS San Raffaele Scientific Institute, Milan, Italy

Similarity network fusion (SNF; Wang et al., 2014, Nature Methods, doi:10.1038/nmeth.2810)
followed by spectral clustering, as a clustering method for NeuReval.

NeuReval concatenates the modalities into one matrix (in the order of the `modalities`
dictionary) before clustering. SNFClustering splits that matrix back into one view per
modality with `view_sizes`, builds a similarity network for each view, fuses the networks
and clusters the fused network with spectral clustering.

SNF is transductive: it builds the network only for the subjects it receives and has no
`predict`. In NeuReval this is not needed, because the validation set is clustered on its own
and the classifier (e.g. an elastic-net logistic regression) carries the labels from the
training to the validation set.

SNFClassifier assigns new subjects with the same similarity that defined the clusters: it rebuilds
the fused network on the training and new subjects together and gives each new subject the cluster of
its nearest training subjects in that network (as the prediction function of SNFtool does with label
propagation). It needs the training data at prediction time. Use it as the classifier of NeuReval with
SNFClustering, with the same view_sizes, K, mu and t.

Use a preprocessing that keeps the columns (e.g. StandardScaler, or None): a preprocessing that
changes the columns (e.g. UMAP, PCA) breaks the correspondence between columns and views.
"""

from collections import OrderedDict
import hashlib

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin, ClusterMixin
from sklearn.cluster import SpectralClustering


def view_sizes_from_modalities(modalities):
    """
    Number of columns of each modality, in the order in which NeuReval concatenates them.

    :param modalities: dictionary with one dataset (array or DataFrame) per modality,
        the same dictionary given to NeuReval.
    :type modalities: dictionary
    :return: number of columns of each modality.
    :rtype: tuple of int
    """
    sizes = []
    for mod in modalities:
        X = np.asarray(modalities[mod])
        sizes.append(1 if X.ndim == 1 else X.shape[1])
    return tuple(sizes)


def _zscore_columns(X):
    """Standardize each column (mean 0, standard deviation 1); constant columns become 0."""
    sd = X.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd


def affinity_matrix(X, K=20, mu=0.5, metric='euclidean', normalize=True):
    """
    Similarity network of one view (Wang et al., 2014), as in SNFtool and snfpy.

    The similarity between subjects i and j is a Gaussian kernel of their distance d(i, j), with
    a width that adapts to the local density: sigma(i, j) = mu * (mean_i + mean_j + d(i, j)) / 3,
    where mean_i is the mean distance of subject i from its K nearest neighbours.

    :param X: data of one view, subjects by features.
    :type X: ndarray, (n_samples, n_features)
    :param K: number of nearest neighbours used for the kernel width.
    :type K: int
    :param mu: scaling of the kernel width (usually 0.3-0.8).
    :type mu: float
    :param metric: distance metric, any metric accepted by scipy.spatial.distance.cdist.
    :type metric: str
    :param normalize: standardize each column before computing distances. Default True.
    :type normalize: bool
    :return: symmetric similarity matrix.
    :rtype: ndarray, (n_samples, n_samples)
    """
    X = np.asarray(X, dtype=float)
    X = X.reshape(-1, 1) if X.ndim == 1 else X
    if normalize:
        X = _zscore_columns(X)
    dist = cdist(X, X, metric=metric)
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0)
    # Mean distance of each subject from its K nearest neighbours (column 0 is the subject itself)
    knn_mean = np.sort(dist, axis=1)[:, 1:K + 1].mean(axis=1)
    sigma = mu * (knn_mean[:, None] + knn_mean[None, :] + dist) / 3
    sigma = np.maximum(sigma, np.finfo(float).eps)
    W = norm.pdf(dist, loc=0, scale=sigma)
    return (W + W.T) / 2


def _knn_kernel(W, K):
    """Keep, for each subject, only its K most similar subjects, and normalize each row to sum 1."""
    n = W.shape[0]
    S = np.zeros_like(W)
    idx = np.argsort(-W, axis=1)[:, :K]
    rows = np.arange(n)[:, None]
    S[rows, idx] = W[rows, idx]
    return S / S.sum(axis=1, keepdims=True)


def snf(affinities, K=20, t=20):
    """
    Fuse the similarity networks of several views (Wang et al., 2014), as in SNFtool and snfpy.

    At each iteration, the network of each view is updated with the average network of the other
    views, propagated only through each subject's K nearest neighbours in that view. Links that are
    supported by several views are reinforced; links supported by one view only fade.

    :param affinities: similarity networks of the views, as returned by :func:`affinity_matrix`.
    :type affinities: list of ndarray, (n_samples, n_samples)
    :param K: number of nearest neighbours of the local kernel.
    :type K: int
    :param t: number of iterations.
    :type t: int
    :return: fused network.
    :rtype: ndarray, (n_samples, n_samples)
    """
    n_views = len(affinities)
    n = affinities[0].shape[0]
    # Full kernel of each view: rows normalized to sum 1, then made symmetric
    P = []
    for W in affinities:
        W = W / W.sum(axis=1, keepdims=True)
        P.append((W + W.T) / 2)
    if n_views > 1:
        # Local kernel of each view: only the K nearest neighbours
        S = [_knn_kernel(W, K) for W in P]
        for _ in range(t):
            P_sum = np.sum(P, axis=0)
            new_P = []
            for v in range(n_views):
                others = (P_sum - P[v]) / (n_views - 1)
                Pv = S[v] @ others @ S[v].T + np.eye(n)
                new_P.append((Pv + Pv.T) / 2)
            P = new_P
    fused = np.sum(P, axis=0) / n_views
    fused = fused / fused.sum(axis=1, keepdims=True)
    return (fused + fused.T + np.eye(n)) / 2


def mean_fusion(affinities):
    """
    Fuse the similarity networks of several views by their average, without the iterative
    diffusion of SNF: each view weighs the same, and structure present in one view only is not
    weakened by the other views. Each network is normalized as in :func:`snf` before averaging.

    :param affinities: similarity networks of the views, as returned by :func:`affinity_matrix`.
    :type affinities: list of ndarray, (n_samples, n_samples)
    :return: fused network.
    :rtype: ndarray, (n_samples, n_samples)
    """
    n = affinities[0].shape[0]
    P = []
    for W in affinities:
        W = W / W.sum(axis=1, keepdims=True)
        P.append((W + W.T) / 2)
    fused = np.mean(P, axis=0)
    fused = fused / fused.sum(axis=1, keepdims=True)
    return (fused + fused.T + np.eye(n)) / 2


def _as_2d(X):
    X = np.asarray(X, dtype=float)
    X = X.reshape(-1, 1) if X.ndim == 1 else X
    if np.isnan(X).any():
        raise ValueError("SNF does not handle missing values yet: impute them, or remove "
                         "the subjects with missing data, before running NeuReval.")
    return X


def _split_views(X, view_sizes):
    """Split the concatenated matrix into one matrix per view."""
    sizes = (X.shape[1],) if view_sizes is None else tuple(int(s) for s in view_sizes)
    if sum(sizes) != X.shape[1]:
        raise ValueError(f"view_sizes {sizes} sum to {sum(sizes)} columns, but X has {X.shape[1]}. "
                         "Use a preprocessing that keeps the columns (e.g. StandardScaler or None), "
                         "and view_sizes in the same order as the modalities.")
    bounds = np.cumsum((0,) + sizes)
    return [X[:, bounds[i]:bounds[i + 1]] for i in range(len(sizes))]


def fused_network(X, view_sizes=None, K=20, mu=0.5, t=20, metric='euclidean', normalize=True, fusion='snf'):
    """
    Fused network of the subjects in X (views given by view_sizes): affinity_matrix for each view,
    then snf (fusion='snf') or the average of the networks (fusion='mean'). K is reduced to
    n_samples - 1 if larger.

    :return: fused network and the networks of the single views.
    :rtype: ndarray (n_samples, n_samples), list of ndarray
    """
    K = int(min(K, X.shape[0] - 1))
    affinities = [affinity_matrix(V, K=K, mu=mu, metric=metric, normalize=normalize)
                  for V in _split_views(X, view_sizes)]
    if fusion == 'snf':
        return snf(affinities, K=K, t=t), affinities
    if fusion == 'mean':
        return mean_fusion(affinities), affinities
    raise ValueError(f"fusion must be 'snf' or 'mean', not {fusion!r}.")


# Fused networks computed by SNFClassifier, kept for reuse: NeuReval refits the classifier with
# random labels on the same subjects (normalized stability), which needs the same network again.
_FUSED_CACHE = OrderedDict()
_FUSED_CACHE_SIZE = 8


def _cached_fused_network(X, params):
    key = (X.shape, hashlib.sha1(np.ascontiguousarray(X).tobytes()).hexdigest(), params)
    if key in _FUSED_CACHE:
        _FUSED_CACHE.move_to_end(key)
        return _FUSED_CACHE[key]
    view_sizes, K, mu, t, metric, normalize, fusion = params
    fused, _ = fused_network(X, view_sizes, K, mu, t, metric, normalize, fusion)
    _FUSED_CACHE[key] = fused
    if len(_FUSED_CACHE) > _FUSED_CACHE_SIZE:
        _FUSED_CACHE.popitem(last=False)
    return fused


class SNFClustering(BaseEstimator, ClusterMixin):
    """
    Similarity network fusion followed by spectral clustering, as a clustering method for NeuReval.

    X is the concatenation of the views (modalities), in the order given by `view_sizes`.
    NeuReval sets the number of clusters through `n_clusters`.

    :param n_clusters: number of clusters.
    :type n_clusters: int
    :param view_sizes: number of columns of each view, in order (see
        :func:`view_sizes_from_modalities`). Default None: all columns form one view.
    :type view_sizes: tuple of int
    :param K: number of nearest neighbours (usually 10-30). Reduced to n_samples - 1 if larger.
    :type K: int
    :param mu: scaling of the kernel width (usually 0.3-0.8).
    :type mu: float
    :param t: number of fusion iterations. Default 20.
    :type t: int
    :param metric: distance metric within each view. Default 'euclidean'.
    :type metric: str
    :param normalize: standardize each column before computing distances. Default True.
    :type normalize: bool
    :param random_state: seed of the k-means step of spectral clustering.
    :type random_state: int
    :param fusion: 'snf' (default): similarity network fusion; 'mean': average of the networks of
        the views, without diffusion (structure present in one view only is not weakened).
    :type fusion: str

    Attributes after fit: `labels_` (cluster of each subject), `fused_network_` (fused similarity
    network, e.g. for diffusion map embedding), `affinity_matrices_` (network of each view before
    fusion), `K_` (number of neighbours actually used).
    """

    def __init__(self, n_clusters=2, view_sizes=None, K=20, mu=0.5, t=20, metric='euclidean',
                 normalize=True, random_state=None, fusion='snf'):
        self.n_clusters = n_clusters
        self.view_sizes = view_sizes
        self.K = K
        self.mu = mu
        self.t = t
        self.metric = metric
        self.normalize = normalize
        self.random_state = random_state
        self.fusion = fusion

    def fit(self, X, y=None):
        X = _as_2d(X)
        n = X.shape[0]
        if n <= self.n_clusters:
            raise ValueError(f"{n} subjects are not enough for {self.n_clusters} clusters.")
        self.K_ = int(min(self.K, n - 1))
        self.fused_network_, self.affinity_matrices_ = fused_network(
            X, self.view_sizes, self.K_, self.mu, self.t, self.metric, self.normalize, self.fusion)
        spectral = SpectralClustering(n_clusters=self.n_clusters, affinity='precomputed',
                                      random_state=self.random_state)
        self.labels_ = spectral.fit_predict(self.fused_network_)
        return self

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


class SNFClassifier(BaseEstimator, ClassifierMixin):
    """
    Assign subjects to clusters with the fused network of SNF, as a classifier for NeuReval.

    `fit` stores the training subjects and their labels. `predict_proba` rebuilds the fused network
    on the training and new subjects together (same view_sizes, K, mu, t as SNFClustering) and gives
    each new subject the share of similarity of its `n_neighbors` most similar training subjects that
    belongs to each cluster. When the subjects to predict are the training subjects themselves, each is
    compared with the other training subjects only (leave one out), so that the training error is not
    trivially zero.

    The training data are needed at prediction time: the model cannot be applied without them.

    :param view_sizes: number of columns of each view, in order. Default None: one view.
    :type view_sizes: tuple of int
    :param K: number of nearest neighbours of the networks, as in SNFClustering.
    :type K: int
    :param mu: scaling of the kernel width, as in SNFClustering.
    :type mu: float
    :param t: number of fusion iterations. Default 20.
    :type t: int
    :param metric: distance metric within each view. Default 'euclidean'.
    :type metric: str
    :param normalize: standardize each column before computing distances. Default True.
    :type normalize: bool
    :param n_neighbors: number of training subjects that vote. Default None: K.
    :type n_neighbors: int
    :param fusion: 'snf' or 'mean', as in SNFClustering.
    :type fusion: str
    """

    def __init__(self, view_sizes=None, K=20, mu=0.5, t=20, metric='euclidean', normalize=True,
                 n_neighbors=None, fusion='snf'):
        self.view_sizes = view_sizes
        self.K = K
        self.mu = mu
        self.t = t
        self.metric = metric
        self.normalize = normalize
        self.n_neighbors = n_neighbors
        self.fusion = fusion

    def fit(self, X, y):
        self.X_ = _as_2d(X)
        _split_views(self.X_, self.view_sizes)                 # check the views now
        self.y_ = np.asarray(y)
        if len(self.y_) != self.X_.shape[0]:
            raise ValueError("X and y have different numbers of subjects.")
        self.classes_ = np.unique(self.y_)
        return self

    def _params(self):
        sizes = None if self.view_sizes is None else tuple(int(s) for s in self.view_sizes)
        return sizes, int(self.K), float(self.mu), int(self.t), self.metric, bool(self.normalize), self.fusion

    def predict_proba(self, X):
        X = _as_2d(X)
        n_train = self.X_.shape[0]
        if X.shape == self.X_.shape and np.array_equal(X, self.X_):
            # The training subjects themselves: leave one out
            sim = _cached_fused_network(self.X_, self._params()).copy()
            np.fill_diagonal(sim, 0)
        else:
            fused = _cached_fused_network(np.vstack([self.X_, X]), self._params())
            sim = fused[n_train:, :n_train]
        k = int(min(self.K if self.n_neighbors is None else self.n_neighbors, n_train - 1))
        # Keep the k most similar training subjects of each subject
        idx = np.argsort(-sim, axis=1)[:, :k]
        rows = np.arange(sim.shape[0])[:, None]
        votes = np.zeros_like(sim)
        votes[rows, idx] = sim[rows, idx]
        proba = np.column_stack([votes[:, self.y_ == c].sum(axis=1) for c in self.classes_])
        total = proba.sum(axis=1, keepdims=True)
        uniform = np.full_like(proba, 1 / len(self.classes_))
        return np.where(total > 0, proba / np.where(total > 0, total, 1), uniform)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]