"""
@author: Federica Colombo
         Psychiatry and Clinical Psychobiology Unit, Division of Neuroscience,
         IRCCS San Raffaele Scientific Institute, Milan, Italy

Group-based trajectory model for counts (e.g. infection episodes in age windows), in which each
subject has its own level.

Model: the number of events of subject i in window w is Poisson with mean
    level_i x shape_gw x exposure_iw
where g is the group of the subject, level_i its overall rate (how many events), shape_g the
trajectory of group g over the windows (when the events happen) and exposure_iw the observed time
of the window. Conditioning on the total number of events of each subject removes level_i exactly:
given the total, the events are distributed across the observed windows with probabilities
proportional to shape_gw x exposure_iw (multinomial). The groups therefore describe the timing of
the events, not their number. Effects that multiply the level (e.g. sex, birth cohort) cancel too.

The model is estimated by maximum likelihood with the EM algorithm, from several random starts. By default
the starts are selected with a short EM ("small EM", Biernacki, Celeux & Govaert 2003, Computational
Statistics & Data Analysis 41, 561-575): every start runs a few iterations, and only the start (or the
n_best starts) with the highest likelihood is run to convergence.

- ConditionalPoissonMixture: the model, with counts and observed time as two tables.
- CountTrajectoryMixture and CountTrajectoryClassifier: the same model as clustering method and as
  classifier for NeuReval, with counts and observed time side by side in one table.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, ClusterMixin


def _logsumexp_rows(a):
    """log(sum(exp(a))) of each row, computed stably. Plain numpy: much faster than scipy.special.logsumexp
    on the small arrays of each EM iteration, where scipy's input checks take most of the time."""
    m = a.max(axis=1, keepdims=True)
    m[~np.isfinite(m)] = 0.0
    with np.errstate(divide='ignore'):            # a row of -inf gives -inf, as in scipy
        return np.log(np.exp(a - m).sum(axis=1)) + m[:, 0]


class ConditionalPoissonMixture:
    """
    Mixture of trajectories for counts, with the level of each subject removed by conditioning.

    :param n_components: number of groups.
    :type n_components: int
    :param n_init: number of random starts; the solution with the highest likelihood is kept. Default 10.
    :type n_init: int
    :param max_iter: maximum number of EM iterations for each start. Default 500.
    :type max_iter: int
    :param tol: the EM stops when the mean log-likelihood changes less than this. Default 1e-6.
    :type tol: float
    :param random_state: seed of the random starts. Default None.
    :type random_state: int
    :param init_iter: iterations of the short EM run from each random start ("small EM"): only the n_best
        starts with the highest likelihood after init_iter iterations are run to convergence. None: every
        start is run to convergence (slower). Default 50.
    :type init_iter: int or None
    :param n_best: number of starts run to convergence after the short EM. Default 1 (on simulated data,
        3 gave no better solutions).
    :type n_best: int

    Attributes after fit: weights_ (proportion of each group), shapes_ (relative rate of each group
    in each window, mean 1 over the windows: 2 = twice the subject's average), loglik_ (log-likelihood
    of the best solution, conditional on the subject totals) and n_iter_ (EM iterations).

    Subjects without events carry no information on the timing: their membership probabilities are
    the group proportions. Exclude them before fitting (e.g. as a reference group).
    """

    def __init__(self, n_components=2, n_init=10, max_iter=500, tol=1e-6, random_state=None, init_iter=50,
                 n_best=1):
        self.n_components = n_components
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.init_iter = init_iter
        self.n_best = n_best

    def fit(self, counts, exposure):
        """
        Estimate the groups.

        :param counts: number of events of each subject (rows) in each window (columns); NaN = window
            not observed.
        :type counts: array-like, (n_subjects, n_windows)
        :param exposure: observed time of each window (e.g. years), same shape; NaN or 0 = not observed.
        :type exposure: array-like, (n_subjects, n_windows)
        :return: self
        """
        y, e = self._check(counts, exposure)
        rng = np.random.default_rng(self.random_state)
        short = self.init_iter is not None and self.n_init > max(1, self.n_best)
        starts = []
        for _ in range(self.n_init):
            # random start: random membership probabilities, then shapes and weights from them
            resp = rng.dirichlet(np.ones(self.n_components), size=len(y))
            weights, shapes = self._m_step(y, e, resp, None)
            # small EM: a few iterations from each start; otherwise each start runs to convergence
            weights, shapes, n_iter, converged = self._em(y, e, weights, shapes,
                                                           self.init_iter if short else self.max_iter)
            starts.append((self._loglik(y, e, weights, shapes), weights, shapes, n_iter, converged))
        if short:
            # the n_best starts with the highest likelihood are run to convergence
            starts = sorted(starts, key=lambda start: start[0], reverse=True)[:self.n_best]
            for i, (loglik, weights, shapes, n_iter, converged) in enumerate(starts):
                if not converged:
                    weights, shapes, more, _ = self._em(y, e, weights, shapes, self.max_iter - n_iter)
                    starts[i] = (self._loglik(y, e, weights, shapes), weights, shapes, n_iter + more, True)
        loglik, weights, shapes, n_iter, _ = max(starts, key=lambda start: start[0])
        self.loglik_, self.weights_, self.shapes_, self.n_iter_ = loglik, weights, shapes, n_iter
        return self

    def _em(self, y, e, weights, shapes, n_steps):
        """Up to n_steps EM iterations; returns weights, shapes, iterations done and whether it converged."""
        previous = -np.inf
        n_iter = 0
        for n_iter in range(1, n_steps + 1):
            resp, mean_loglik = self._e_step(y, e, weights, shapes)
            weights, shapes = self._m_step(y, e, resp, shapes)
            if abs(mean_loglik - previous) < self.tol:
                return weights, shapes, n_iter, True
            previous = mean_loglik
        return weights, shapes, n_iter, False

    def predict_proba(self, counts, exposure):
        """Probability that each subject belongs to each group, (n_subjects, n_components)."""
        y, e = self._check(counts, exposure)
        resp, _ = self._e_step(y, e, self.weights_, self.shapes_)
        return resp

    def predict(self, counts, exposure):
        """Most likely group of each subject."""
        return self.predict_proba(counts, exposure).argmax(axis=1)

    def fit_predict(self, counts, exposure):
        """Estimate the groups and return the most likely group of each subject."""
        return self.fit(counts, exposure).predict(counts, exposure)

    def bic(self, counts, exposure):
        """Bayesian information criterion (lower is better), to choose the number of groups."""
        y, e = self._check(counts, exposure)
        n_params = (self.n_components - 1) + self.n_components * (y.shape[1] - 1)
        n_subjects = np.sum(y.sum(axis=1) > 0)      # subjects without events carry no information
        return -2 * self._loglik(y, e, self.weights_, self.shapes_) + n_params * np.log(n_subjects)

    # ------------------------------------------------------------------
    def _loglik_groups(self, y, e, shapes):
        """Log-likelihood of each subject in each group, given its total (up to a constant)."""
        n = y.sum(axis=1)
        return y @ np.log(shapes).T - n[:, None] * np.log(e @ shapes.T)

    def _e_step(self, y, e, weights, shapes):
        log_joint = self._loglik_groups(y, e, shapes) + np.log(weights)
        log_total = _logsumexp_rows(log_joint)
        return np.exp(log_joint - log_total[:, None]), log_total.mean()

    def _loglik(self, y, e, weights, shapes):
        return _logsumexp_rows(self._loglik_groups(y, e, shapes) + np.log(weights)).sum()

    def _m_step(self, y, e, resp, shapes):
        weights = resp.sum(axis=0) + 1e-12
        weights = weights / weights.sum()
        if shapes is None:
            shapes = np.ones((self.n_components, y.shape[1]))
        n = y.sum(axis=1)
        level = n[:, None] / (e @ shapes.T)          # best level of each subject in each group
        expected_events = resp.T @ y                  # events of each group in each window
        expected_time = (resp * level).T @ e          # level x observed time, for each group and window
        shapes = np.maximum(expected_events / np.maximum(expected_time, 1e-300), 1e-10)
        return weights, shapes / shapes.mean(axis=1, keepdims=True)

    @staticmethod
    def _check(counts, exposure):
        y = np.array(counts, dtype=float)
        e = np.array(exposure, dtype=float)
        if y.ndim != 2 or y.shape != e.shape:
            raise ValueError("counts and exposure must be tables of the same shape (subjects x windows).")
        observed = ~np.isnan(y) & ~np.isnan(e) & (np.nan_to_num(e) > 0)
        if np.any(y[observed] < 0) or np.any(e[observed] < 0):
            raise ValueError("counts and exposure cannot be negative.")
        y = np.where(observed, y, 0.0)
        e = np.where(observed, e, 0.0)
        if np.any(e.sum(axis=1) == 0):
            raise ValueError("Some subjects have no observed window.")
        return y, e


# ----------------------------------------------------------------------
# The same model as clustering method and classifier for NeuReval
# ----------------------------------------------------------------------
def _split_counts_exposure(X):
    """X = counts of each window followed by the observed time of each window (2 x n_windows columns)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] % 2 != 0:
        raise ValueError("X must contain the counts of each window followed by the observed time of each "
                         "window (an even number of columns).")
    n_windows = X.shape[1] // 2
    return X[:, :n_windows], X[:, n_windows:]


class CountTrajectoryMixture(BaseEstimator, ClusterMixin):
    """
    ConditionalPoissonMixture as a clustering method for NeuReval.

    X contains, for each subject, the counts of each window followed by the observed time of each
    window (2 x n_windows columns; unobserved windows: count 0 and time 0). In NeuReval, give
    covariates None for this modality: no confound correction is needed, as confounders that multiply
    the level (e.g. sex, birth cohort) cancel out. Use CountTrajectoryClassifier as classifier.
    Parameters as in ConditionalPoissonMixture.
    """

    def __init__(self, n_components=2, n_init=10, max_iter=500, tol=1e-6, random_state=None, init_iter=50,
                 n_best=1):
        self.n_components = n_components
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.init_iter = init_iter
        self.n_best = n_best

    def fit(self, X, y=None):
        counts, exposure = _split_counts_exposure(X)
        self.model_ = ConditionalPoissonMixture(self.n_components, self.n_init, self.max_iter, self.tol,
                                                self.random_state, self.init_iter, self.n_best).fit(counts, exposure)
        self.shapes_, self.weights_ = self.model_.shapes_, self.model_.weights_
        self.labels_ = self.model_.predict(counts, exposure)
        return self

    def predict(self, X):
        return self.model_.predict(*_split_counts_exposure(X))

    def predict_proba(self, X):
        return self.model_.predict_proba(*_split_counts_exposure(X))

    def bic(self, X):
        return self.model_.bic(*_split_counts_exposure(X))


class CountTrajectoryClassifier(BaseEstimator, ClassifierMixin):
    """
    Classifier for count trajectories, to use with CountTrajectoryMixture in NeuReval (same model, same
    input X). It learns the shape of each class from labelled subjects and assigns new subjects to the
    class whose shape best explains the timing of their events, whatever their number.

    :param max_iter: maximum number of iterations to estimate the shapes. Default 200.
    :type max_iter: int
    :param tol: the estimation stops when the shapes change less than this. Default 1e-8.
    :type tol: float
    """

    def __init__(self, max_iter=200, tol=1e-8):
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        counts, exposure = _split_counts_exposure(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        resp = (y[:, None] == self.classes_[None, :]).astype(float)    # known groups: probabilities 0/1
        self.model_ = ConditionalPoissonMixture(n_components=len(self.classes_))
        counts, exposure = self.model_._check(counts, exposure)
        weights, shapes = self.model_._m_step(counts, exposure, resp, None)
        for _ in range(self.max_iter):
            _, new_shapes = self.model_._m_step(counts, exposure, resp, shapes)
            converged = np.max(np.abs(new_shapes - shapes)) < self.tol
            shapes = new_shapes
            if converged:
                break
        self.model_.weights_, self.model_.shapes_ = weights, shapes
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(*_split_counts_exposure(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]