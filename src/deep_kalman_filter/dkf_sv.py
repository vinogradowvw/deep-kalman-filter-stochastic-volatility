import copy
import math

import numpy as np
import torch
from torch import nn

from deep_kalman_filter.in_sv import InferenceNetwork, emission_log_prob, gaussian_kl


EMISSIONS = ("gaussian", "skewt")


def skewt_log_prob(z, nu, lam):
    """Log density of Hansen's (1994) skewed Student t with mean 0 and variance 1."""
    log_c = torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(math.pi * (nu - 2))
    a = 4 * lam * torch.exp(log_c) * (nu - 2) / (nu - 1)
    b = torch.sqrt(1 + 3 * lam**2 - a**2)
    s = torch.where(z < -a / b, 1 - lam, 1 + lam)
    return torch.log(b) + log_c - (nu + 1) / 2 * torch.log1p(((b * z + a) / s) ** 2 / (nu - 2))


class SVEmission(nn.Module):
    """p(r_t | h_t): N(0, exp(h_t)) or a skew-t with the same variance."""

    def __init__(self, kind="gaussian", nu=8.0, lam=0.0):
        super().__init__()
        if kind not in EMISSIONS:
            raise ValueError(f"emission must be one of {EMISSIONS}, not {kind!r}")
        self.kind = kind
        if kind == "skewt":
            self.log_nu_m2 = nn.Parameter(torch.tensor(math.log(nu - 2)))  # nu = 2 + exp(.)
            self.lam_raw = nn.Parameter(torch.tensor(math.atanh(lam)))     # lam = tanh(.)

    @property
    def nu(self):
        return None if self.kind == "gaussian" else 2 + torch.exp(self.log_nu_m2)

    @property
    def lam(self):
        return None if self.kind == "gaussian" else torch.tanh(self.lam_raw)

    def log_prob(self, r, h):
        if self.kind == "gaussian":
            return emission_log_prob(r, h)
        return -h / 2 + skewt_log_prob(r * torch.exp(-h / 2), self.nu, self.lam)


class NeuralSVTransition(nn.Module):
    """h_t ~ N(c + a_t, exp(b_t)) with (a_t, b_t) = MLP(h_{t-1} - c, u_{t-1})."""

    def __init__(self, center, var0, n_inputs, hidden_size=16, noise_var0=0.05):
        super().__init__()
        self.register_buffer("center", torch.tensor(float(center)))
        self.log_var0 = nn.Parameter(torch.tensor(math.log(var0)))
        self.net = nn.Sequential(nn.Linear(1 + n_inputs, hidden_size), nn.GELU(),
                                 nn.Linear(hidden_size, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self._log_noise0 = math.log(noise_var0)
        with torch.no_grad():
            self.net[-1].bias[1] = self._log_noise0  # starting noise variance

    def initial(self, batch_size):
        """Mean and variance of h_1."""
        return self.center.expand(batch_size), torch.exp(self.log_var0).expand(batch_size)

    def initial_state(self, batch_size):
        """Memory before day 1: empty for the MLP transition."""
        return torch.zeros(batch_size, 0)

    def _moments(self, out):
        mean = self.center + out[:, 0]
        # the log-variance is kept within e^-10 .. e^5 of the starting value, for stability
        var = torch.exp(out[:, 1].clamp(self._log_noise0 - 10.0, self._log_noise0 + 5.0))
        return mean, var

    def forward(self, h_prev, u_prev, state):
        """Mean and variance of h_t, and the new memory."""
        out = self.net(torch.cat([(h_prev - self.center)[:, None], u_prev], dim=-1))
        return (*self._moments(out), state)


class GRUSVTransition(NeuralSVTransition):
    """Adds the memory s_t = GRU(s_{t-1}, h_{t-1} - c) to the input of the MLP.

    The GRU does not see the inputs u: with them it became a filter of past returns and overfit.
    """

    def __init__(self, center, var0, n_inputs, hidden_size=16, gru_hidden_size=8, noise_var0=0.05):
        super().__init__(center, var0, n_inputs + gru_hidden_size, hidden_size, noise_var0)
        self.gru = nn.GRUCell(1, gru_hidden_size)
        self.gru_hidden_size = gru_hidden_size

    def initial_state(self, batch_size):
        return torch.zeros(batch_size, self.gru_hidden_size)

    def forward(self, h_prev, u_prev, state):
        x = (h_prev - self.center)[:, None]
        state = self.gru(x, state)
        out = self.net(torch.cat([x, u_prev, state], dim=-1))
        return (*self._moments(out), state)


class DKFSV:
    """SV model with a neural, input-driven transition, trained on the ELBO.

    returns (T,) and inputs (T, n_inputs) cover the same days. h_t uses the inputs of day t - 1,
    so the fitted paths cover returns[1:].
    """

    def __init__(
        self,
        returns,
        inputs,
        emission="gaussian",
        transition_hidden_size=16,
        hidden_size=4,
        window=512,
        batch_size=16,
        n_steps=2000,
        lr=3e-3,
        lr_theta=2e-2,
        kl_warmup=200,
        n_posterior_samples=100,
        seed=None,
        val_returns=None,
        val_inputs=None,
        eval_every=50,
        n_eval_samples=16,
        early_stopping=True,
        patience=500,
        burn_in=0,
    ):
        self.early_stopping = early_stopping
        self.patience = patience
        returns = np.asarray(returns, dtype=float)
        inputs = np.asarray(inputs, dtype=float)
        if inputs.ndim != 2 or len(inputs) != len(returns):
            raise ValueError("inputs must have shape (len(returns), n_inputs)")
        if np.isnan(returns).any() or np.isnan(inputs).any():
            raise ValueError("returns and inputs must not contain NaN; drop the first rows")
        self.returns_, self.inputs_ = returns, inputs

        self.window = min(window, len(returns) - 1)
        self.burn_in = burn_in
        if burn_in >= self.window:
            raise ValueError("burn_in must be shorter than the window")
        self.batch_size = batch_size
        self.n_steps = n_steps
        self.lr = lr
        self.lr_theta = lr_theta
        self.kl_warmup = kl_warmup
        self.n_posterior_samples = n_posterior_samples
        self.eval_every = eval_every
        self.n_eval_samples = n_eval_samples

        self.rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        # standardization, fixed on the training data
        log_r2 = np.log(returns**2 + 1e-8)
        self._log_r2_loc, self._log_r2_scale = float(log_r2.mean()), float(log_r2.std())
        self._u_loc, self._u_scale = inputs.mean(axis=0), inputs.std(axis=0)

        # held-out days: the first one uses the inputs of the last training day
        self._val = None
        if val_returns is not None:
            val_returns = np.asarray(val_returns, dtype=float)
            val_inputs = np.asarray(val_inputs, dtype=float)
            if len(val_inputs) != len(val_returns):
                raise ValueError("val_returns and val_inputs must cover the same days")
            self._val = (torch.tensor(val_returns, dtype=torch.float32),
                         self._standardize_inputs(np.vstack([inputs[-1:], val_inputs[:-1]])))

        n_inputs = inputs.shape[1]
        self.h_center_ = float(np.log(returns.var()))
        self.transition = self._make_transition(n_inputs, transition_hidden_size)
        self.emission = SVEmission(emission)
        self.inference = InferenceNetwork(n_features=1 + n_inputs, hidden_size=hidden_size,
                                          combiner_size=hidden_size)

    def _make_transition(self, n_inputs, hidden_size):
        return NeuralSVTransition(self.h_center_, 0.05 / (1 - 0.95**2), n_inputs, hidden_size)

    def _standardize_inputs(self, inputs):
        return torch.tensor((np.asarray(inputs, dtype=float) - self._u_loc) / self._u_scale, dtype=torch.float32)

    def _features(self, r, u_prev):
        """Encoder input: standardized log(r_t^2) and u_{t-1}."""
        log_r2 = (torch.log(r**2 + 1e-8) - self._log_r2_loc) / self._log_r2_scale
        return torch.cat([log_r2[..., None], u_prev], dim=-1)

    def sample_paths(self, r, u_prev, start=0):
        """Paths h ~ q(. | r, u), and the sums of log p(r_t | h_t) and KL over days start..T-1.

        u_prev[:, t] holds the inputs of the day before r[:, t].
        """
        B, T = r.shape
        g = self.inference.summarize(self._features(r, u_prev))
        noise = torch.randn(T, B)  # the same numbers as one torch.randn(B) per step

        prior_mean, prior_var = self.transition.initial(B)
        q_mean, q_var = self.inference.step(g[:, 0], torch.zeros(B), prior_mean, prior_var)
        h = q_mean + torch.sqrt(q_var) * noise[0]
        state = self.transition.initial_state(B)
        steps = [(h, q_mean, q_var, prior_mean, prior_var)]
        for t in range(1, T):
            prior_mean, prior_var, state = self.transition(h, u_prev[:, t], state)
            q_mean, q_var = self.inference.step(g[:, t], h - self.transition.center, prior_mean, prior_var)
            h = q_mean + torch.sqrt(q_var) * noise[t]
            steps.append((h, q_mean, q_var, prior_mean, prior_var))
        self._final_state = state.detach()
        paths, q_mean, q_var, prior_mean, prior_var = (torch.stack(x, dim=1) for x in zip(*steps))
        log_lik = self.emission.log_prob(r[:, start:], paths[:, start:]).sum(dim=1)
        kl = gaussian_kl(q_mean, q_var, prior_mean, prior_var)[:, start:].sum(dim=1)
        self._state_noise_std = torch.sqrt(prior_var[:, max(start, 1):].detach()).mean().item()  # for diagnostics
        return paths, log_lik, kl

    def _training_series(self):
        """Returns of days 1..T-1 and the inputs of the day before each."""
        r = torch.tensor(self.returns_[1:], dtype=torch.float32)
        u_prev = self._standardize_inputs(self.inputs_[:-1])
        return r, u_prev

    @torch.no_grad()
    def elbo_per_day(self, r, u_prev, n_samples=4):
        """ELBO per day of one series, averaged over n_samples paths."""
        _, log_lik, kl = self.sample_paths(r.expand(n_samples, -1), u_prev.expand(n_samples, -1, -1))
        return ((log_lik - kl).mean() / len(r)).item()

    def _modules(self):
        return {"transition": self.transition, "inference": self.inference, "emission": self.emission}

    def fit(self, verbose=True):
        r_all, u_all = self._training_series()
        optimizer = torch.optim.Adam([
            {"params": self.inference.parameters(), "lr": self.lr},
            {"params": [p for n, p in self.transition.named_parameters() if n != "log_var0"], "lr": self.lr},
            # the variance of h_1, and nu, lam (skew-t emission)
            {"params": [self.transition.log_var0, *self.emission.parameters()], "lr": self.lr_theta},
        ])
        params = [p for group in optimizer.param_groups for p in group["params"]]

        keys = ("elbo", "state_noise_std") + (("nu", "lam") if self.emission.kind == "skewt" else ())
        self.history_ = {k: np.empty(self.n_steps) for k in keys}
        evals = {"eval_step": [], "train_elbo": [], "val_elbo": []}
        stop_early = self.early_stopping and self._val is not None
        best_val, best_step, best_state = -np.inf, None, None
        for step in range(self.n_steps):
            starts = self.rng.integers(0, len(r_all) - self.window + 1, size=self.batch_size)
            idx = torch.as_tensor(starts[:, None] + np.arange(self.window))
            _, log_lik, kl = self.sample_paths(r_all[idx], u_all[idx], start=self.burn_in)
            beta = min(1.0, (step + 1) / self.kl_warmup) if self.kl_warmup else 1.0
            days = self.window - self.burn_in
            loss = -(log_lik - beta * kl).mean() / days

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 10.0)
            optimizer.step()

            elbo = ((log_lik - kl).mean() / days).item()
            self.history_["elbo"][step] = elbo
            self.history_["state_noise_std"][step] = self._state_noise_std
            if "nu" in self.history_:
                self.history_["nu"][step] = self.emission.nu.item()
                self.history_["lam"][step] = self.emission.lam.item()
            if verbose and ((step + 1) % 100 == 0 or step == 0):
                nu = (f", nu={self.history_['nu'][step]:.2f}, lam={self.history_['lam'][step]:.3f}"
                      if "nu" in self.history_ else "")
                print(f"step {step + 1}/{self.n_steps}: ELBO/day={elbo:.4f}, "
                      f"state noise std={self._state_noise_std:.4f}{nu}")
            if self._val is not None and ((step + 1) % self.eval_every == 0 or step == 0):
                evals["eval_step"].append(step + 1)
                evals["train_elbo"].append(self.elbo_per_day(r_all, u_all, self.n_eval_samples))
                evals["val_elbo"].append(self.elbo_per_day(*self._val, self.n_eval_samples))
                if verbose:
                    print(f"  eval at step {step + 1}: train ELBO/day={evals['train_elbo'][-1]:.4f}, "
                          f"val ELBO/day={evals['val_elbo'][-1]:.4f}", flush=True)
                if stop_early and step + 1 >= self.kl_warmup:
                    if evals["val_elbo"][-1] > best_val:
                        best_val, best_step = evals["val_elbo"][-1], step + 1
                        best_state = {k: copy.deepcopy(m.state_dict()) for k, m in self._modules().items()}
                    elif step + 1 - best_step >= self.patience:
                        if verbose:
                            print(f"stopping at step {step + 1}: no better validation ELBO since step {best_step}")
                        break
        self.n_steps_run_ = step + 1
        self.history_ = {k: v[:self.n_steps_run_] for k, v in self.history_.items()}
        self.history_.update({k: np.array(v) for k, v in evals.items()})
        self.best_step_ = best_step
        if best_state is not None:
            for k, m in self._modules().items():
                m.load_state_dict(best_state[k])
            if verbose:
                print(f"restored the parameters of step {best_step} (val ELBO/day={best_val:.4f})")

        self.nu_hat_ = None if self.emission.nu is None else self.emission.nu.item()
        self.lam_hat_ = None if self.emission.lam is None else self.emission.lam.item()

        with torch.no_grad():
            S = self.n_posterior_samples
            paths, log_lik, kl = self.sample_paths(r_all.expand(S, -1), u_all.expand(S, -1, -1))
        self.h_samples_ = paths.numpy().astype(float)
        self.state_samples_ = self._final_state.numpy()  # memory of the transition after the last day
        self.elbo_ = ((log_lik - kl).mean() / len(r_all)).item()
        self.state_noise_std_ = self._state_noise_std
        self.sigma_hat_ = np.exp(self.h_samples_ / 2).mean(axis=0)
        return self

    @torch.no_grad()
    def transition_moments(self, h_prev, inputs):
        """Mean and std of h_t | h_{t-1}, u_{t-1} for unstandardized inputs."""
        h_prev = torch.as_tensor(np.broadcast_to(h_prev, (len(inputs),)).copy(), dtype=torch.float32)
        mean, var, _ = self.transition(h_prev, self._standardize_inputs(inputs),
                                       self.transition.initial_state(len(inputs)))
        return mean.numpy(), np.sqrt(var.numpy())

    @torch.no_grad()
    def predict(self, returns=None, inputs=None, n_particles=2000):
        """One-step-ahead particle filter forecasts for the days right after the training sample.

        sigma_mean[k] is made before seeing returns[k]; its last element is for the day after them.
        log_pred[k] is log p(r_k | past).
        """
        returns = np.zeros(0) if returns is None else np.asarray(returns, dtype=float)
        inputs = np.zeros((0, self.inputs_.shape[1])) if inputs is None else np.asarray(inputs, dtype=float)
        if len(inputs) != len(returns):
            raise ValueError("returns and inputs must cover the same days")
        K = len(returns)
        r = torch.tensor(returns, dtype=torch.float32)
        u_seq = self._standardize_inputs(np.vstack([self.inputs_[-1:], inputs]))  # (K + 1, n_inputs)

        idx = self.rng.integers(0, self.h_samples_.shape[0], size=n_particles)
        h = torch.tensor(self.h_samples_[idx, -1], dtype=torch.float32)
        state = torch.tensor(self.state_samples_[idx], dtype=torch.float32)

        sigma_mean = np.empty(K + 1)
        log_pred = np.empty(K)
        for k in range(K + 1):
            # predict: h_{t+1} | r_{1:t}, u_{1:t}
            mean, var, state = self.transition(h, u_seq[k].expand(n_particles, -1), state)
            h = mean + torch.sqrt(var) * torch.randn(n_particles)
            sigma_mean[k] = torch.exp(h / 2).mean().item()

            if k < K:
                # update: weight by p(r_{t+1} | h_{t+1}), systematic resampling
                log_w = self.emission.log_prob(r[k], h)
                log_pred[k] = (torch.logsumexp(log_w, dim=0) - math.log(n_particles)).item()
                w = torch.softmax(log_w, dim=0)
                cdf = torch.cumsum(w, dim=0)
                cdf[-1] = 1.0
                u = (torch.rand(1) + torch.arange(n_particles)) / n_particles
                keep = torch.searchsorted(cdf, u)
                h, state = h[keep], state[keep]

        return {"sigma_mean": sigma_mean, "log_pred": log_pred}


class GRUSV(DKFSV):
    """DKF-SV with a GRU memory; the first burn_in days of a window only warm it up."""

    def __init__(self, returns, inputs, gru_hidden_size=8, burn_in=50, **kwargs):
        self.gru_hidden_size = gru_hidden_size
        super().__init__(returns, inputs, burn_in=burn_in, **kwargs)

    def _make_transition(self, n_inputs, hidden_size):
        return GRUSVTransition(self.h_center_, 0.05 / (1 - 0.95**2), n_inputs, hidden_size,
                               self.gru_hidden_size)
