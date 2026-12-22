"""Canonical correlation analysis of two views of the same nodes: Bayesian and classical."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import digamma, gammaln

PRIOR_SHAPE = PRIOR_RATE = 1e-5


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
