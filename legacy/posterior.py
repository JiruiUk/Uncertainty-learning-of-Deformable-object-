"""Material--persistent-discrepancy joint posterior and material-only MI.

The Gaussian bias is analytically marginalized, never added to target bands.
All covariance blocks and material/bias cross-covariance remain recoverable.
Representation/hyperparameter mixture weights update with each observation.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp, ndtr, ndtri
from scipy.stats import qmc

@dataclass
class Component:
    H: np.ndarray
    b: np.ndarray
    K: np.ndarray
    R: np.ndarray
    weight: float
    name: str
    material_covariance: np.ndarray | None = None
    history_variance: float = 0.0
    history_phi: float = 0.0
    history_mean: float = 0.0
    history_mean_variance: float = 0.0

def lognormal(residual, covariance):
    factor = cho_factor(covariance, lower=True, check_finite=False)
    solved = cho_solve(factor, residual.T, check_finite=False).T
    return -0.5 * (residual.shape[-1] * np.log(2 * np.pi) + 2 * np.log(np.diag(factor[0])).sum() + (residual * solved).sum(-1))

def mixture_entropy(mean, var, weights):
    """Scalar Gaussian-mixture entropy, deterministic Gauss-Hermite quadrature."""
    from numpy.polynomial.hermite import hermgauss
    (z, w) = hermgauss(32)
    result = np.zeros(mean.shape[1])
    for (i, weight) in enumerate(weights):
        y = mean[i, :, None] + np.sqrt(2 * var[i, :, None]) * z
        density = logsumexp(np.log(weights)[:, None, None] - 0.5 * (np.log(2 * np.pi * var[:, :, None]) + (y[None] - mean[:, :, None]) ** 2 / var[:, :, None]), axis=0)
        result -= weight * (density @ w) / np.sqrt(np.pi)
    return result

class MaterialPosterior:

    def __init__(self, mean, covariance, components):
        self.prior_mean = np.asarray(mean)
        self.prior_covariance = np.asarray(covariance)
        self.components = components
        self.prior_chol = np.linalg.cholesky(covariance)
        self.condition([], [])

    def material_prior(self, c):
        return self.prior_covariance if c.material_covariance is None else c.material_covariance

    def noise_blocks(self, c):
        A = self.actions
        n = len(A)
        t = np.arange(n)
        v = c.history_variance
        phi = c.history_phi
        dynamic = v * (phi ** np.abs(t[:, None] - t[None]) - phi ** (t[:, None] + t[None]))
        next_dynamic = v * (phi ** (n - t) - phi ** (n + t))
        f = 1 - phi ** t
        fn = 1 - phi ** n
        dynamic += c.history_mean_variance * np.outer(f, f)
        next_dynamic += c.history_mean_variance * fn * f
        return (c.K[np.ix_(A, A)] + np.diag(c.R[A]) + dynamic, c.K[:, A] + next_dynamic[None, :], c.K.diagonal() + c.R + v * (1 - phi ** (2 * n)) + c.history_mean_variance * fn ** 2)

    def offsets(self, c):
        return (c.b[self.actions] + c.history_mean * (1 - c.history_phi ** np.arange(len(self.actions))), c.b + c.history_mean * (1 - c.history_phi ** len(self.actions)))

    def condition(self, actions, values):
        self.actions = np.asarray(actions, int)
        self.values = np.asarray(values, float)
        A = self.actions
        n = len(A)
        self.parts = []
        logweights = []
        for c in self.components:
            prior = self.material_prior(c)
            Q = c.H @ prior
            (noise, cross_noise, predictive_noise) = self.noise_blocks(c)
            (past_offset, next_offset) = self.offsets(c)
            residual = self.values - past_offset
            cross = Q @ c.H[A].T + cross_noise
            predictive_var = np.einsum('ij,ij->i', Q, c.H) + predictive_noise
            if n:
                S = Q[A] @ c.H[A].T + noise
                factor = cho_factor(S, lower=True)
                alpha = cho_solve(factor, residual)
                gain = cho_solve(factor, Q[A]).T
                mu = self.prior_mean + gain @ residual
                C = prior - gain @ Q[A]
                predicted = next_offset + cross @ alpha
                pv = predictive_var - np.einsum('ij,ji->i', cross, cho_solve(factor, cross.T))
                nf = cho_factor(noise, lower=True)
                B = cho_solve(nf, cross_noise.T).T
                conditional = predictive_noise - np.einsum('ij,ji->i', B, cross_noise.T)
                ll = float(lognormal(residual[None], S)[0])
            else:
                gain = np.empty((len(self.prior_mean), 0))
                mu = self.prior_mean.copy()
                C = prior.copy()
                predicted = next_offset.copy()
                pv = predictive_var
                B = np.empty((len(c.b), 0))
                conditional = predictive_noise
                ll = 0.0
            logweights.append(np.log(c.weight) + ll)
            self.parts.append(dict(mean=mu, covariance=(C + C.T) / 2, gain=gain, predictive_mean=predicted, predictive_var=pv, conditional_var=conditional, B=B))
        self.weights = np.exp(logweights - logsumexp(logweights))
        self.mean = sum((w * p['mean'] for (w, p) in zip(self.weights, self.parts)))
        self.covariance = sum((w * (p['covariance'] + np.outer(p['mean'] - self.mean, p['mean'] - self.mean)) for (w, p) in zip(self.weights, self.parts)))
        return self

    def intervals(self, alpha=0.1):
        means = np.array([p['mean'] for p in self.parts])
        sigma = np.sqrt(np.maximum([p['covariance'].diagonal() for p in self.parts], 1e-16))
        answers = []
        for probability in (alpha / 2, 1 - alpha / 2):
            low = np.min(means - 10 * sigma, axis=0)
            high = np.max(means + 10 * sigma, axis=0)
            for _ in range(48):
                middle = (low + high) / 2
                cdf = (self.weights[:, None] * ndtr((middle - means) / sigma)).sum(0)
                low = np.where(cdf < probability, middle, low)
                high = np.where(cdf >= probability, middle, high)
            answers.append((low + high) / 2)
        return answers

    def bias_posterior(self):
        result = []
        A = self.actions
        for c in self.components:
            Q = c.H @ self.material_prior(c)
            S = Q[A] @ c.H[A].T + self.noise_blocks(c)[0]
            if len(A):
                f = cho_factor(S, lower=True)
                mu = c.b + c.K[:, A] @ cho_solve(f, self.values - self.offsets(c)[0])
                C = c.K - c.K[:, A] @ cho_solve(f, c.K[A])
                cross = -Q[A].T @ cho_solve(f, c.K[A])
            else:
                mu = c.b.copy()
                C = c.K.copy()
                cross = np.zeros((len(self.mean), len(c.b)))
            result.append(dict(mean=mu, covariance=C, cross_covariance=cross))
        return result

    def information(self, samples=512, seed=5021):
        """I(material; next scalar observation | entire acquired history).

        Exact for a single component. Mixtures use coupled Sobol samples and
        an exact scalar-mixture entropy control variate at the material mean.
        Cost scales linearly with ensemble size. The integral concerns only
        material uncertainty.
        """
        means = np.array([p['predictive_mean'] for p in self.parts])
        vars = np.array([p['predictive_var'] for p in self.parts])
        cv = np.array([p['conditional_var'] for p in self.parts])
        if len(self.components) == 1:
            return 0.5 * np.log(vars[0] / cv[0])
        entropy = mixture_entropy(means, vars, self.weights)
        dim = len(self.mean)
        n = len(self.actions)
        A = self.actions
        M = len(self.components)
        u = qmc.Sobol(dim + 2 + n, scramble=True, seed=seed).random_base2(int(np.ceil(np.log2(samples))))[:samples]
        choice = np.searchsorted(np.cumsum(self.weights), u[:, 0]).clip(max=M - 1)
        z = ndtri(u[:, 1:].clip(1e-10, 1 - 1e-10))
        theta = np.empty((samples, dim))
        for (m, c) in enumerate(self.components):
            ids = np.flatnonzero(choice == m)
            if not len(ids):
                continue
            t = z[ids, :dim] @ np.linalg.cholesky(self.material_prior(c)).T
            if n:
                noise = self.noise_blocks(c)[0]
                eps = z[ids, dim:dim + n] @ np.linalg.cholesky(noise).T
                t += (self.values - self.offsets(c)[0] - t @ c.H[A].T - eps) @ self.parts[m]['gain'].T
            theta[ids] = t
        theta = np.r_[theta, (self.mean - self.prior_mean)[None]]
        conditional_means = []
        lm = []
        prior_density = {}
        linear_predictions = {}
        for (c, p) in zip(self.components, self.parts):
            key = id(self.material_prior(c))
            if key not in prior_density:
                prior_density[key] = lognormal(theta, self.material_prior(c))
            hkey = id(c.H)
            if hkey not in linear_predictions:
                linear_predictions[hkey] = theta @ c.H.T
            h = linear_predictions[hkey].copy()
            if n:
                residual = self.values - self.offsets(c)[0] - h[:, A]
                h += residual @ p['B'].T
                lm.append(np.log(c.weight) + lognormal(residual, self.noise_blocks(c)[0]) + prior_density[key])
            else:
                lm.append(np.log(c.weight) + prior_density[key])
            conditional_means.append(h + self.offsets(c)[1])
        cm = np.array(conditional_means)
        lm = np.array(lm)
        lm -= logsumexp(lm, axis=0)
        anchor_mean = cm[:, -1]
        anchor_logweights = lm[:, -1]
        anchor_weights = np.exp(anchor_logweights)
        normal_entropy = 0.5 * np.log(2 * np.pi * np.e * cv)
        anchor_information = mixture_entropy(anchor_mean, cv, anchor_weights) - (anchor_weights[:, None] * normal_entropy).sum(0)
        anchor_choice = np.searchsorted(np.cumsum(anchor_weights), u[:, 0]).clip(max=M - 1)
        selected = cm[choice, np.arange(samples)]
        vsel = cv[choice]
        avsel = cv[anchor_choice]
        observation = selected + np.sqrt(vsel) * z[:, -1, None]
        anchor_observation = anchor_mean[anchor_choice] + np.sqrt(avsel) * z[:, -1, None]
        ld = np.full_like(observation, -np.inf)
        ald = np.full_like(observation, -np.inf)
        for j in range(M):
            scale = np.log(2 * np.pi * cv[j])
            ld = np.logaddexp(ld, lm[j, :samples, None] - 0.5 * (scale + (observation - cm[j, :samples]) ** 2 / cv[j]))
            ald = np.logaddexp(ald, anchor_logweights[j] - 0.5 * (scale + (anchor_observation - anchor_mean[j]) ** 2 / cv[j]))
        correction = (-0.5 * np.log(vsel / avsel) + ald - ld).mean(0)
        conditional_entropy = (self.weights[:, None] * normal_entropy).sum(0) + anchor_information + correction
        return entropy - conditional_entropy
