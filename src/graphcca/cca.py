"""Canonical correlation analysis of two views of the same nodes: Bayesian and classical."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import digamma, gammaln, multigammaln

PRIOR_SHAPE = PRIOR_RATE = 1e-5
NOISE_PRIOR_SCALE = 1e-3  # of the weak Wishart prior on a view's noise precision


@dataclass(frozen=True)
class BayesianCCA:
    """A fitted model. ``view_m = mean_m + A_m z + noise`` with ``z ~ N(0, I)``."""

    latent: np.ndarray  # (num_samples, latent_dim) posterior mean of z
    loadings: list  # posterior mean of each A_m, (view_dim, latent_dim)
    loading_moments: list  # posterior mean of each A_m' A_m
    noise_precisions: list  # posterior mean of each tau_m
    means: list  # column means removed from each view before fitting
    scales: list  # factor applied to each view before fitting
    bounds: list  # variational lower bound after every iteration
    converged: bool

    def infer(self, view_index, data):
        """Latent mean for new samples that have only one of the two views."""
        tau = self.noise_precisions[view_index]
        moment = self.loading_moments[view_index]
        cov = np.linalg.inv(np.eye(len(moment)) + tau * moment)
        data = np.asarray(data, dtype=np.float64) - self.means[view_index]
        data = data * self.scales[view_index]
        return tau * data @ self.loadings[view_index] @ cov

    def loading_strength(self):
        """``(2, latent_dim)`` mean squared loading of each latent dimension in each view."""
        return np.stack(
            [np.diag(g) / len(a) for g, a in zip(self.loading_moments, self.loadings, strict=True)]
        )


def fit_bayesian_cca(
    first,
    second,
    latent_dim,
    tolerance=1e-6,
    max_iterations=2000,
    warmup=100,
    start="svd",
    centre=True,
):
    """Fit by mean-field variational Bayes.

    Each view has its own noise precision ``tau_m`` and an automatic relevance determination
    prior ``alpha_m`` on the columns of ``A_m``. The column means are removed (``centre``),
    which is the posterior mean of a mean term under a flat prior, and both views are rescaled
    to unit root-mean-square.

    Variational Bayes only finds a local optimum, and relevance determination can switch
    dimensions off before the loadings have formed. So the latent variables start from the
    principal components of the two views together (``start="svd"``), and ``alpha_m`` is held
    at a weak value for the first ``warmup`` iterations. Both raise the lower bound reached.
    ``start="random"`` with ``warmup=0`` is the plain fit.

    Iteration stops when the lower bound changes by less than ``tolerance`` relative to its
    size. ``bounds`` starts once the warm-up is over.
    """
    views = [np.asarray(v, dtype=np.float64) for v in (first, second)]
    means = [v.mean(axis=0) if centre else np.zeros(v.shape[1]) for v in views]
    views = [(v - m).T for v, m in zip(views, means, strict=True)]
    num_samples = views[0].shape[1]
    scales = [np.sqrt(v.size) / np.linalg.norm(v) for v in views]
    views = [v * s for v, s in zip(views, scales, strict=True)]
    squared_norms = [np.sum(v**2) for v in views]

    alphas = [np.full(latent_dim, 1e-3 if warmup else 1.0) for _ in views]
    taus = [0.1 for _ in views]
    identity = np.eye(latent_dim)
    # A random start: a constant one would keep every latent column identical.
    z_mean = np.random.default_rng(0).standard_normal((latent_dim, num_samples))
    if start == "svd":
        _, _, directions = np.linalg.svd(np.vstack(views), full_matrices=False)
        k = min(latent_dim, len(directions))
        z_mean[:k] = directions[:k] * np.sqrt(num_samples)
    z_cov = identity
    bounds, converged = [], False

    for iteration in range(warmup + max_iterations):
        learn_alpha = iteration >= warmup
        second_moment = z_mean @ z_mean.T + num_samples * z_cov

        loadings, moments, loading_covs = [], [], []
        for view, alpha, tau in zip(views, alphas, taus, strict=True):
            cov = np.linalg.inv(np.diag(alpha) + tau * second_moment)
            mean = tau * view @ z_mean.T @ cov
            loadings.append(mean)
            loading_covs.append(cov)
            moments.append(mean.T @ mean + view.shape[0] * cov)

        z_cov = np.linalg.inv(identity + sum(t * g for t, g in zip(taus, moments, strict=True)))
        z_mean = z_cov @ sum(t * a.T @ v for t, a, v in zip(taus, loadings, views, strict=True))
        second_moment = z_mean @ z_mean.T + num_samples * z_cov

        bound = -0.5 * np.trace(second_moment) + 0.5 * num_samples * (
            np.linalg.slogdet(z_cov)[1] + latent_dim
        )
        for m, view in enumerate(views):
            dim = view.shape[0]
            alpha_shape = PRIOR_SHAPE + dim / 2
            alpha_rate = PRIOR_RATE + np.diag(moments[m]) / 2
            if learn_alpha:
                alphas[m] = alpha_shape / alpha_rate

            residual = (
                squared_norms[m]
                + np.sum(moments[m] * second_moment)
                - 2 * np.sum(loadings[m] * (view @ z_mean.T))
            )
            tau_shape = PRIOR_SHAPE + view.size / 2
            tau_rate = PRIOR_RATE + residual / 2
            taus[m] = tau_shape / tau_rate
            log_tau = digamma(tau_shape) - np.log(tau_rate)
            log_alpha = digamma(alpha_shape) - np.log(alpha_rate)

            bound += 0.5 * view.size * (log_tau - np.log(2 * np.pi)) - 0.5 * taus[m] * residual
            bound += 0.5 * dim * np.sum(log_alpha) - 0.5 * alphas[m] @ np.diag(moments[m])
            bound += 0.5 * dim * (np.linalg.slogdet(loading_covs[m])[1] + latent_dim)
            bound += _gamma_terms(tau_shape, tau_rate)
            bound += np.sum(_gamma_terms(alpha_shape, alpha_rate))

        if not learn_alpha:
            continue
        bounds.append(float(bound))
        if len(bounds) > 1 and abs(bounds[-1] - bounds[-2]) < tolerance * abs(bounds[-1]):
            converged = True
            break

    if not converged:
        warnings.warn(f"CCA did not converge in {max_iterations} iterations", stacklevel=2)
    return BayesianCCA(z_mean.T, loadings, moments, taus, means, scales, bounds, converged)


def bayesian_cca(first, second, latent_dim, **options):
    """The ``(num_samples, latent_dim)`` latent mean of :func:`fit_bayesian_cca`."""
    return fit_bayesian_cca(first, second, latent_dim, **options).latent


@dataclass(frozen=True)
class SharedCCA:
    """Bayesian CCA with a full noise covariance per view, in canonical coordinates.

    Whatever is private to a view is noise here, so the latent variables hold only what the two
    views share. ``directions[m]`` turns view ``m`` into its canonical variates, each with unit
    variance under the fitted model, ordered by ``correlations``.
    """

    correlations: np.ndarray  # (latent_dim,), largest first
    directions: list  # (view_dim, latent_dim) per view
    means: list
    scales: list
    bounds: list
    converged: bool

    def embed(self, first=None, second=None, weight="agreement"):
        """Coordinates of nodes that have both views, or only one of them.

        With ``weight="agreement"`` the direction with correlation ``r`` is scaled by
        ``sqrt(r / (1 - r**2))``: the weight its product gets in the likelihood ratio of a
        Gaussian pair with correlation ``r``, taking the correlation between the views in place
        of the unknown correlation between linked nodes. ``"flat"`` leaves all directions equal.
        """
        if weight not in ("agreement", "flat"):
            raise ValueError(f"Unknown weight: {weight}")
        variates = [
            (np.asarray(data, dtype=np.float64) - mean) * scale @ direction
            for data, mean, scale, direction in zip(
                (first, second), self.means, self.scales, self.directions, strict=True
            )
            if data is not None
        ]
        r = self.correlations
        combined = variates[0]
        if len(variates) == 2:
            combined = (variates[0] + variates[1]) / np.sqrt(2 * (1 + r))
        if weight == "agreement":
            combined = combined * np.sqrt(r / (1 - r**2))
        return combined


def fit_shared_cca(first, second, latent_dim, tolerance=1e-7, max_iterations=2000, warmup=20):
    """Fit ``x_m = mean_m + A_m z + noise_m``, ``noise_m ~ N(0, P_m^-1)``, variationally.

    ``A_m`` has the same column-wise relevance prior as in :func:`fit_bayesian_cca`, and
    ``P_m`` a weak Wishart prior. The start is the maximum-likelihood solution, ordinary CCA,
    because the updates converge slowly from anywhere else.
    """
    views = [np.asarray(v, dtype=np.float64) for v in (first, second)]
    if latent_dim > min(v.shape[1] for v in views):
        raise ValueError("The views share at most as many dimensions as the narrower one has")
    means = [v.mean(axis=0) for v in views]
    views = [(v - m).T for v, m in zip(views, means, strict=True)]
    num_samples = views[0].shape[1]
    scales = [np.sqrt(v.size) / np.linalg.norm(v) for v in views]
    views = [v * s for v, s in zip(views, scales, strict=True)]
    dims = [len(v) for v in views]
    scatters = [v @ v.T for v in views]

    covariances = [
        c / num_samples + NOISE_PRIOR_SCALE / num_samples * np.eye(len(c)) for c in scatters
    ]
    correlations, directions = _canonical(*covariances, views[0] @ views[1].T / num_samples)
    correlations = np.clip(correlations[:latent_dim], 0, 0.999)
    loadings = [
        c @ w[:, :latent_dim] * np.sqrt(correlations)
        for c, w in zip(covariances, directions, strict=True)
    ]
    precisions = [np.linalg.inv(c - a @ a.T) for c, a in zip(covariances, loadings, strict=True)]
    identity = np.eye(latent_dim)
    z_cov = np.linalg.inv(
        identity + sum(a.T @ p @ a for a, p in zip(loadings, precisions, strict=True))
    )
    z_mean = z_cov @ sum(a.T @ p @ v for a, p, v in zip(loadings, precisions, views, strict=True))
    alphas = [np.full(latent_dim, 1e-3) for _ in views]
    bounds, converged = [], False

    for iteration in range(warmup + max_iterations):
        second_moment = z_mean @ z_mean.T + num_samples * z_cov
        posteriors = [
            _loading_posterior(p, v @ z_mean.T, second_moment, alpha)
            for p, v, alpha in zip(precisions, views, alphas, strict=True)
        ]
        loadings = [q.mean for q in posteriors]
        z_cov = np.linalg.inv(
            identity + sum(q.gram(p) for q, p in zip(posteriors, precisions, strict=True))
        )
        z_mean = z_cov @ sum(
            a.T @ p @ v for a, p, v in zip(loadings, precisions, views, strict=True)
        )
        second_moment = z_mean @ z_mean.T + num_samples * z_cov

        bound = -0.5 * np.trace(second_moment) + 0.5 * num_samples * (
            np.linalg.slogdet(z_cov)[1] + latent_dim
        )
        for m, (view, q, dim) in enumerate(zip(views, posteriors, dims, strict=True)):
            column_norms = q.column_norms()
            alpha_shape = PRIOR_SHAPE + dim / 2
            alpha_rate = PRIOR_RATE + column_norms / 2
            if iteration >= warmup:
                alphas[m] = alpha_shape / alpha_rate
            log_alpha = digamma(alpha_shape) - np.log(alpha_rate)

            cross = q.mean @ (z_mean @ view.T)
            residual = scatters[m] - cross - cross.T + q.outer(second_moment)
            inverse_scale = residual + NOISE_PRIOR_SCALE * np.eye(dim)
            dof = dim + num_samples
            precisions[m] = dof * np.linalg.inv((inverse_scale + inverse_scale.T) / 2)

            # The data, noise prior and noise posterior terms, taken together.
            bound += -0.5 * num_samples * dim * np.log(np.pi)
            bound += 0.5 * dim * dim * np.log(NOISE_PRIOR_SCALE)
            bound += -0.5 * dof * np.linalg.slogdet(inverse_scale)[1]
            bound += multigammaln(dof / 2, dim) - multigammaln(dim / 2, dim)
            bound += 0.5 * dim * np.sum(log_alpha) - 0.5 * alphas[m] @ column_norms
            bound += 0.5 * (q.log_det() + latent_dim * dim)
            bound += np.sum(_gamma_terms(alpha_shape, alpha_rate))

        if iteration < warmup:
            continue
        bounds.append(float(bound))
        if len(bounds) > 1 and abs(bounds[-1] - bounds[-2]) < tolerance * abs(bounds[-1]):
            converged = True
            break

    if not converged:
        warnings.warn(f"CCA did not converge in {max_iterations} iterations", stacklevel=2)

    # The covariances the fitted model implies, and their canonical decomposition.
    within = [a @ a.T + np.linalg.inv(p) for a, p in zip(loadings, precisions, strict=True)]
    correlations, directions = _canonical(*within, loadings[0] @ loadings[1].T)
    return SharedCCA(
        np.clip(correlations[:latent_dim], 0, 0.999),
        [w[:, :latent_dim] for w in directions],
        means,
        scales,
        bounds,
        converged,
    )


@dataclass(frozen=True)
class _LoadingPosterior:
    """``q(A)`` when the noise is correlated: rows and columns of ``A`` are coupled.

    In the eigenbases of the noise precision (``rows``) and of the scaled second moment of ``z``
    (``columns``) the coefficients are independent with variances ``variance``.
    """

    mean: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    row_values: np.ndarray
    variance: np.ndarray
    alpha: np.ndarray  # the relevance precisions this posterior was computed with

    def _column_covariance(self, weights):
        basis = self.columns / np.sqrt(self.alpha)[:, None]
        return basis * (weights @ self.variance) @ basis.T

    def gram(self, precision):
        """``E[A' P A]``."""
        return self.mean.T @ precision @ self.mean + self._column_covariance(self.row_values)

    def column_norms(self):
        """``diag E[A' A]``."""
        covariance = self._column_covariance(np.ones(len(self.row_values)))
        return np.sum(self.mean**2, axis=0) + np.diag(covariance)

    def outer(self, second_moment):
        """``E[A S A']``."""
        basis = self.columns / np.sqrt(self.alpha)[:, None]
        spread = np.einsum("ij,ik,kj->j", basis, second_moment, basis)
        return (
            self.mean @ second_moment @ self.mean.T
            + (self.rows * (self.variance @ spread)) @ self.rows.T
        )

    def log_det(self):
        return np.sum(np.log(self.variance)) - len(self.row_values) * np.sum(np.log(self.alpha))


def _loading_posterior(precision, data_latent, second_moment, alpha):
    """Solve ``P A S + A diag(alpha) = P X Z'`` for the mean of ``q(A)``."""
    shrink = 1 / np.sqrt(alpha)
    row_values, rows = np.linalg.eigh(precision)
    column_values, columns = np.linalg.eigh(second_moment * np.outer(shrink, shrink))
    variance = 1 / (1 + np.outer(row_values, column_values))
    target = rows.T @ (precision @ data_latent * shrink) @ columns
    mean = rows @ (target * variance) @ columns.T * shrink
    return _LoadingPosterior(mean, rows, columns, row_values, variance, alpha.copy())


def _canonical(first, second, between):
    """Canonical correlations and directions from two covariances and their cross-covariance."""
    roots = []
    for covariance in (first, second):
        values, vectors = np.linalg.eigh(covariance)
        roots.append(vectors / np.sqrt(np.maximum(values, 1e-12)))
    u, correlations, vt = np.linalg.svd(roots[0].T @ between @ roots[1], full_matrices=False)
    return correlations, [roots[0] @ u, roots[1] @ vt.T]


def classical_cca(first, second, latent_dim, ridge=1e-6):
    """Sum of the two sets of canonical variates of ordinary CCA."""
    whitened = []
    for view in (first, second):
        view = np.asarray(view, dtype=np.float64)
        view = view - view.mean(axis=0)
        left, values, _ = np.linalg.svd(view, full_matrices=False)
        whitened.append(left * (values / np.sqrt(values**2 + ridge)))
    u, _, vt = np.linalg.svd(whitened[0].T @ whitened[1])
    return whitened[0] @ u[:, :latent_dim] + whitened[1] @ vt[:latent_dim].T


def _gamma_terms(shape, rate):
    """``E[log p(x)] - E[log q(x)]`` for ``q = Gamma(shape, rate)`` and the shared prior."""
    mean = shape / rate
    log_mean = digamma(shape) - np.log(rate)
    prior = (
        PRIOR_SHAPE * np.log(PRIOR_RATE)
        - gammaln(PRIOR_SHAPE)
        + (PRIOR_SHAPE - 1) * log_mean
        - PRIOR_RATE * mean
    )
    posterior = shape * np.log(rate) - gammaln(shape) + (shape - 1) * log_mean - rate * mean
    return prior - posterior
