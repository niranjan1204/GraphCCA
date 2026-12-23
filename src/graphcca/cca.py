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

    def embed(self, first=None, second=None, weight="agreement", confidence=None):
        """Coordinates of nodes that have both views, or only one of them.

        ``confidence`` (one value in ``[0, 1]`` per node) says how far each node's second view
        is trusted: its noise is divided by it. At 1 the views count as fitted, at 0 the node is
        placed by its first view alone.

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
            c = 1.0 if confidence is None else np.asarray(confidence, dtype=np.float64)[:, None]
            combined = (variates[0] + c * variates[1]) / np.sqrt((1 + c) * (1 + c * r))
        if weight == "agreement":
            combined = combined * np.sqrt(r / (1 - r**2))
        return combined


def fit_shared_cca(
    first, second, latent_dim, tolerance=1e-7, max_iterations=2000, warmup=20, confidence=None
):
    """Fit ``x_m = mean_m + A_m z + noise_m``, ``noise_m ~ N(0, P_m^-1)``, variationally.

    ``confidence`` gives each node's second view the noise precision ``c P_2``, so nodes whose
    second view is poorly estimated pull the fit less and lean on their first view.

    ``A_m`` has the same column-wise relevance prior as in :func:`fit_bayesian_cca`, and
    ``P_m`` a weak Wishart prior. The start is the maximum-likelihood solution, ordinary CCA,
    because the updates converge slowly from anywhere else.
    """
    views = [np.asarray(v, dtype=np.float64) for v in (first, second)]
    if latent_dim > min(v.shape[1] for v in views):
        raise ValueError("The views share at most as many dimensions as the narrower one has")
    num_samples = len(views[0])
    trust = np.ones(num_samples) if confidence is None else np.asarray(confidence, dtype=float)
    if trust.shape != (num_samples,) or trust.min() < 0 or trust.max() > 1 or not trust.any():
        raise ValueError("confidence must give one value in [0, 1] per node, not all zero")
    # Per view, the weight of each node; a node with weight 0 has no observation in that view.
    weights = [np.ones(num_samples), trust]
    counts = [int(np.count_nonzero(w)) for w in weights]
    means = [w @ v / w.sum() for v, w in zip(views, weights, strict=True)]
    views = [(v - m).T for v, m in zip(views, means, strict=True)]
    scales = [
        np.sqrt(len(v) * w.sum() / np.sum(v**2 * w)) for v, w in zip(views, weights, strict=True)
    ]
    views = [v * s for v, s in zip(views, scales, strict=True)]
    dims = [len(v) for v in views]
    weighted = [v * w for v, w in zip(views, weights, strict=True)]
    scatters = [a @ v.T for a, v in zip(weighted, views, strict=True)]

    covariances = [
        c / n + NOISE_PRIOR_SCALE / n * np.eye(len(c))
        for c, n in zip(scatters, counts, strict=True)
    ]
    between = views[0] @ weighted[1].T / counts[1]
    correlations, directions = _canonical(*covariances, between)
    correlations = np.clip(correlations[:latent_dim], 0, 0.999)
    loadings = [
        c @ w[:, :latent_dim] * np.sqrt(correlations)
        for c, w in zip(covariances, directions, strict=True)
    ]
    precisions = [np.linalg.inv(c - a @ a.T) for c, a in zip(covariances, loadings, strict=True)]
    z_mean, spread, weighted_spread, _ = _latent_posterior(
        [a.T @ p @ a for a, p in zip(loadings, precisions, strict=True)],
        [a.T @ p @ v for a, p, v in zip(loadings, precisions, views, strict=True)],
        trust,
    )
    alphas = [np.full(latent_dim, 1e-3) for _ in views]
    bounds, converged = [], False

    for iteration in range(warmup + max_iterations):
        second_moments = [
            (z_mean * w) @ z_mean.T + s
            for w, s in zip(weights, (spread, weighted_spread), strict=True)
        ]
        posteriors = [
            _loading_posterior(p, v @ z_mean.T, s, alpha)
            for p, v, s, alpha in zip(precisions, weighted, second_moments, alphas, strict=True)
        ]
        loadings = [q.mean for q in posteriors]
        z_mean, spread, weighted_spread, log_det = _latent_posterior(
            [q.gram(p) for q, p in zip(posteriors, precisions, strict=True)],
            [a.T @ p @ v for a, p, v in zip(loadings, precisions, views, strict=True)],
            trust,
        )
        second_moments = [
            (z_mean * w) @ z_mean.T + s
            for w, s in zip(weights, (spread, weighted_spread), strict=True)
        ]

        bound = -0.5 * np.trace(second_moments[0]) + 0.5 * (log_det + num_samples * latent_dim)
        for m, (q, dim) in enumerate(zip(posteriors, dims, strict=True)):
            column_norms = q.column_norms()
            alpha_shape = PRIOR_SHAPE + dim / 2
            alpha_rate = PRIOR_RATE + column_norms / 2
            if iteration >= warmup:
                alphas[m] = alpha_shape / alpha_rate
            log_alpha = digamma(alpha_shape) - np.log(alpha_rate)

            cross = q.mean @ (z_mean @ weighted[m].T)
            residual = scatters[m] - cross - cross.T + q.outer(second_moments[m])
            inverse_scale = residual + NOISE_PRIOR_SCALE * np.eye(dim)
            dof = dim + counts[m]
            precisions[m] = dof * np.linalg.inv((inverse_scale + inverse_scale.T) / 2)

            # The data, noise prior and noise posterior terms, taken together.
            bound += -0.5 * counts[m] * dim * np.log(np.pi)
            bound += 0.5 * dim * np.sum(np.log(weights[m][weights[m] > 0]))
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


def _latent_posterior(grams, projections, trust):
    """``q(z_n)`` for every node, when the second view of node ``n`` counts ``trust[n]`` times.

    ``q(z_n)`` has covariance ``(I + G_1 + c_n G_2)^-1``. One change of basis diagonalises it for
    every ``c_n`` at once. Returns the means, the sum of the covariances, their sum weighted by
    ``trust`` and the sum of their log-determinants.
    """
    base = np.linalg.cholesky(np.eye(len(grams[0])) + grams[0])
    whiten = np.linalg.inv(base)
    values, vectors = np.linalg.eigh(whiten @ grams[1] @ whiten.T)
    basis = whiten.T @ vectors
    shrink = 1 / (1 + np.outer(values, trust))
    means = basis @ (shrink * (basis.T @ (projections[0] + projections[1] * trust)))
    spread = (basis * shrink.sum(axis=1)) @ basis.T
    weighted_spread = (basis * (shrink @ trust)) @ basis.T
    log_det = -2 * len(trust) * np.sum(np.log(np.diag(base))) + np.sum(np.log(shrink))
    return means, spread, weighted_spread, log_det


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
