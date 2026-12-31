import math

import numpy as np
import torch
from torch import nn

from deep_kalman_filter.mcmc_sv import particle_forecast

LOG_2PI = math.log(2 * math.pi)


class SVTransition(nn.Module):
    """AR(1) transition with learnable mu, phi and Q."""

    def __init__(self, mu, phi, Q):
        super().__init__()
        self.mu = nn.Parameter(torch.tensor(float(mu)))
        self.phi_raw = nn.Parameter(torch.tensor(math.atanh(phi)))  # keeps |phi| < 1
        self.log_Q = nn.Parameter(torch.tensor(math.log(Q)))

    @property
    def phi(self):
        return torch.tanh(self.phi_raw)

    @property
    def Q(self):
        return torch.exp(self.log_Q)

    def initial(self, batch_size):
        """Mean and variance of h_1: the stationary distribution."""
        mean = self.mu.expand(batch_size)
        var = (self.Q / (1 - self.phi**2)).expand(batch_size)
        return mean, var

    def forward(self, h_prev):
        """Mean and variance of h_t | h_{t-1}."""
        return self.mu + self.phi * (h_prev - self.mu), self.Q.expand_as(h_prev)


def emission_log_prob(r, h):
    """log N(r; 0, exp(h))."""
    return -0.5 * (LOG_2PI + h + r**2 * torch.exp(-h))


def gaussian_kl(q_mean, q_var, p_mean, p_var):
    """KL(N(q_mean, q_var) || N(p_mean, p_var)), elementwise."""
    return 0.5 * (torch.log(p_var / q_var) + (q_var + (q_mean - p_mean) ** 2) / p_var - 1)


class InferenceNetwork(nn.Module):
    """q(h_t | h_{t-1}, r_{t:T}): a backward GRU and an MLP that corrects the prior p(h_t | h_{t-1})."""

    def __init__(self, n_features=1, hidden_size=4, combiner_size=4):
        super().__init__()
        self.rnn = nn.GRU(n_features, hidden_size, batch_first=True)
        self.combiner = nn.Sequential(
            nn.Linear(hidden_size + 1, combiner_size),
            nn.Tanh(),
            nn.Linear(combiner_size, 2),
        )
        nn.init.zeros_(self.combiner[-1].weight)
        nn.init.zeros_(self.combiner[-1].bias)

    def summarize(self, x):
        """(B, T, n_features) -> (B, T, hidden_size), where g[:, t] summarizes x[:, t:]."""
        g, _ = self.rnn(torch.flip(x, dims=[1]))
        return torch.flip(g, dims=[1])

    def step(self, g_t, h_prev_centered, prior_mean, prior_var):
        """Mean and variance of q(h_t | h_{t-1}, r_{t:T})."""
        out = self.combiner(torch.cat([g_t, h_prev_centered[:, None]], dim=-1))
        mean = prior_mean + out[:, 0]
        var = prior_var * torch.exp(out[:, 1].clamp(-10.0, 5.0))
        return mean, var


class INSV:
    """Classic SV model estimated with an inference network, on the ELBO."""

    def __init__(
        self,
        returns,
        mu=None,
        phi=None,
        Q=None,
        hidden_size=4,
        window=512,
        batch_size=16,
        n_steps=2000,
        lr=3e-3,
        lr_theta=2e-2,
        kl_warmup=200,
        n_posterior_samples=100,
        seed=None,
    ):
        returns = np.asarray(returns, dtype=float)
        self.returns_ = returns[~np.isnan(returns)]

        mu = np.log(self.returns_.var()) if mu is None else mu
        phi = 0.95 if phi is None else phi
        Q = 0.05 if Q is None else Q

        self.window = min(window, len(self.returns_))
        self.batch_size = batch_size
        self.n_steps = n_steps
        self.lr = lr
        self.lr_theta = lr_theta
        self.kl_warmup = kl_warmup
        self.n_posterior_samples = n_posterior_samples

        self.rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)  # ParticleFilter in predict draws from the global numpy RNG

        # standardization of the encoder input, fixed on the training returns
        log_r2 = np.log(self.returns_**2 + 1e-8)
        self._log_r2_loc, self._log_r2_scale = float(log_r2.mean()), float(log_r2.std())

        self.transition = SVTransition(mu, phi, Q)
        self.inference = InferenceNetwork(n_features=1, hidden_size=hidden_size, combiner_size=hidden_size)

    def _features(self, r):
        """Encoder input: standardized log(r_t^2)."""
        return ((torch.log(r**2 + 1e-8) - self._log_r2_loc) / self._log_r2_scale)[..., None]

    def sample_paths(self, r):
        """Paths h ~ q(. | r), and the sums over time of log p(r_t | h_t) and KL."""
        B, T = r.shape
        g = self.inference.summarize(self._features(r))

        paths = []
        log_lik = torch.zeros(B)
        kl = torch.zeros(B)
        h_prev = None
        for t in range(T):
            if t == 0:
                prior_mean, prior_var = self.transition.initial(B)
                h_prev_centered = torch.zeros(B)
            else:
                prior_mean, prior_var = self.transition(h_prev)
                h_prev_centered = h_prev - self.transition.mu
            q_mean, q_var = self.inference.step(g[:, t], h_prev_centered, prior_mean, prior_var)
            h = q_mean + torch.sqrt(q_var) * torch.randn(B)  # reparameterization

            log_lik = log_lik + emission_log_prob(r[:, t], h)
            kl = kl + gaussian_kl(q_mean, q_var, prior_mean, prior_var)
            paths.append(h)
            h_prev = h
        return torch.stack(paths, dim=1), log_lik, kl

    def _random_windows(self):
        starts = self.rng.integers(0, len(self.returns_) - self.window + 1, size=self.batch_size)
        windows = np.stack([self.returns_[s:s + self.window] for s in starts])
        return torch.tensor(windows, dtype=torch.float32)

    def fit(self, verbose=True):
        """Maximize the ELBO over random windows, then sample paths over the whole series."""
        params = list(self.transition.parameters()) + list(self.inference.parameters())
        optimizer = torch.optim.Adam([
            {"params": self.inference.parameters(), "lr": self.lr},
            {"params": self.transition.parameters(), "lr": self.lr_theta},
        ])

        self.history_ = {"elbo": np.empty(self.n_steps), "mu": np.empty(self.n_steps),
                         "phi": np.empty(self.n_steps), "Q": np.empty(self.n_steps)}
        for step in range(self.n_steps):
            r = self._random_windows()
            _, log_lik, kl = self.sample_paths(r)
            beta = min(1.0, (step + 1) / self.kl_warmup) if self.kl_warmup else 1.0
            # per-day averages, so the learning rate does not depend on the window length
            loss = -(log_lik - beta * kl).mean() / self.window

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 10.0)
            optimizer.step()

            elbo = ((log_lik - kl).mean() / self.window).item()
            self.history_["elbo"][step] = elbo
            self.history_["mu"][step] = self.transition.mu.item()
            self.history_["phi"][step] = self.transition.phi.item()
            self.history_["Q"][step] = self.transition.Q.item()
            if verbose and ((step + 1) % 100 == 0 or step == 0):
                print(f"step {step + 1}/{self.n_steps}: ELBO/day={elbo:.4f}, mu={self.history_['mu'][step]:.3f}, "
                      f"phi={self.history_['phi'][step]:.4f}, Q={self.history_['Q'][step]:.4f}")

        self.mu_hat_ = self.transition.mu.item()
        self.phi_hat_ = self.transition.phi.item()
        self.Q_hat_ = self.transition.Q.item()

        # paths over the whole training series from q (smoothing distribution)
        with torch.no_grad():
            r = torch.tensor(self.returns_, dtype=torch.float32).expand(self.n_posterior_samples, -1)
            paths, log_lik, kl = self.sample_paths(r)
        self.h_samples_ = paths.numpy().astype(float)
        self.elbo_ = ((log_lik - kl).mean() / len(self.returns_)).item()  # per day, whole series
        self.sigma_hat_ = np.exp(self.h_samples_ / 2).mean(axis=0)
        return self

    def predict(self, returns=None, n_particles=1000):
        """One-step-ahead forecasts for the days right after the training sample; see particle_forecast."""
        h_T = self.rng.choice(self.h_samples_[:, -1], size=n_particles)
        return particle_forecast(self.mu_hat_, self.phi_hat_, self.Q_hat_, h_T, returns)
