from probabilisticnn.filtering.ParticleFilter import ParticleFilter
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
import statsmodels.api as sm


class LogChi2:
    """Distribution of log(eps^2), eps ~ N(0, 1); ~10x faster than scipy's loggamma."""

    _log_norm = -0.5 * np.log(2 * np.pi)

    def logpdf(self, v):
        v = np.asarray(v)
        return (self._log_norm + 0.5 * v - 0.5 * np.exp(v)).sum(axis=-1)

    def rvs(self, size):
        return np.log(np.random.chisquare(1, size=size))


class MCMCSV:
    """Classic SV model estimated by Gibbs sampling of the path h and of (mu, phi, Q)."""

    def __init__(
        self,
        returns,
        # defaultni nebo startovaci parametry (pripadne pro "douceni" modelu)
        mu=None,
        phi=None,
        Q=None,
        N_particles = 5000,
        N_iter = 100,
        burn_in = 20,
        seed = None,
    ):
        returns = np.asarray(returns, dtype=float)
        self.returns_ = returns[~np.isnan(returns)]

        # y_t = log(r_t^2)
        self.y_ = np.log(self.returns_**2 + 1e-12).reshape(-1, 1)

        # starting values if not given
        self.mu = np.log(self.returns_.var()) if mu is None else mu
        self.phi = 0.95 if phi is None else phi
        self.Q = 0.05 if Q is None else Q

        self.N_particles = N_particles
        self.N_iter = N_iter
        self.burn_in = burn_in
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            np.random.seed(seed)

    def get_h_trajectory(self):
        """One path h ~ p(h | mu, phi, Q, y): particle filter and backward simulation."""
        pf = make_sv_filter(self.mu, self.phi, self.Q, self.N_particles)
        return np.asarray(pf.smooth(self.y_, n_trajectories=1)).reshape(-1)

    def get_parameter_sample(self, h_trajectory):
        b0 = a0 = 0.001
        x, y = h_trajectory[:-1], h_trajectory[1:]
        res = sm.OLS(y, sm.add_constant(x)).fit()

        while True:
            Q = 1 / self.rng.gamma(a0 + res.df_resid / 2, 1 / (b0 + res.ssr / 2))
            c, phi = self.rng.multivariate_normal(res.params, Q * res.normalized_cov_params)
            if abs(phi) < 1:
                break

        mu = c / (1 - phi)
        return (mu, phi, Q)

    def gibbs_sampling_loop(self, verbose=True):
        T = len(self.y_)
        self.samples_ = {
            "mu": np.empty(self.N_iter),
            "phi": np.empty(self.N_iter),
            "Q": np.empty(self.N_iter),
        }
        self.h_samples_ = np.empty((self.N_iter, T))

        for i in range(self.N_iter):

            # 1. h_{1:T} ~ p(h_{1:T} | theta, y_{1:T})  (particle filter + FFBS)
            h = self.get_h_trajectory()

            # 2. theta ~ p(theta | h_{1:T})
            self.mu, self.phi, self.Q = self.get_parameter_sample(h)

            self.h_samples_[i] = h
            self.samples_["mu"][i] = self.mu
            self.samples_["phi"][i] = self.phi
            self.samples_["Q"][i] = self.Q

            if verbose and ((i + 1) % 10 == 0 or i == 0):
                print(f"iter {i + 1}/{self.N_iter}: mu={self.mu:.3f}, phi={self.phi:.4f}, Q={self.Q:.4f}")

        return self.samples_

    def fit(self, verbose=True):
        self.gibbs_sampling_loop(verbose=verbose)

        keep = slice(self.burn_in, None)
        self.mu_hat_ = self.samples_["mu"][keep].mean()
        self.phi_hat_ = self.samples_["phi"][keep].mean()
        self.Q_hat_ = self.samples_["Q"][keep].mean()
        # sigma_t = E[exp(h_t / 2) | y]
        self.sigma_hat_ = np.exp(self.h_samples_[keep] / 2).mean(axis=0)
        return self

    def predict(self, returns=None, n_particles=1000):
        """One-step-ahead forecasts at the posterior mean parameters; see particle_forecast."""
        keep = slice(self.burn_in, None)
        h_T = self.rng.choice(self.h_samples_[keep, -1], size=n_particles)
        return particle_forecast(self.mu_hat_, self.phi_hat_, self.Q_hat_, h_T, returns)


def make_sv_filter(mu, phi, Q, n_particles):
    """Particle filter for the SV model on y_t = log(r_t^2)."""
    return ParticleFilter(
        x_noise=multivariate_normal,
        x_noise_params={"cov": np.asarray([[Q]])},
        y_noise=LogChi2(),
        y_noise_params={},
        x0=np.array([mu]),
        f=lambda h, t, dt: (1 - phi) * mu + phi * h,
        h=lambda h, t, dt: h,
        N_particles=n_particles,
    )


def particle_forecast(mu, phi, Q, h_T, returns=None):
    """One-step-ahead particle filter forecasts for the days after the training sample.

    h_T holds one starting state per particle. sigma_mean[k] is made before seeing returns[k]; its
    last element is for the day after them. log_pred[k] is log p(r_k | past).
    """
    returns = np.zeros(0) if returns is None else np.asarray(returns, dtype=float)
    y = np.log(returns**2 + 1e-12).reshape(-1, 1)  # same transform as in training
    K = len(y)

    h_T = np.asarray(h_T, dtype=float)
    pf = make_sv_filter(mu, phi, Q, len(h_T))
    pf._init_filter()
    pf.particles_ = h_T.reshape(-1, 1).copy()

    sigma_mean = np.empty(K + 1)
    log_pred = np.empty(K)

    for k in range(K + 1):
        # predict: h_{t+1} | y_{1:t}
        pf.filter_prediction()
        h, w = pf.particles_[:, 0], pf.w_
        sigma_mean[k] = w @ np.exp(h / 2)

        if k < K:
            log_dens = -0.5 * (np.log(2 * np.pi) + h + returns[k] ** 2 * np.exp(-h))
            log_pred[k] = logsumexp(log_dens, b=w)
            # update: weight by p(y_{t+1} | h_{t+1}) and resample
            pf.filter_update(y[k])

    return {"sigma_mean": sigma_mean, "log_pred": log_pred}
