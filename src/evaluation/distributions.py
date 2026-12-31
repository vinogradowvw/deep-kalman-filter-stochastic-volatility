import numpy as np
from scipy import stats
from scipy.special import gammaln


class SkewT:
    """Hansen's (1994) skewed Student t with mean 0 and variance 1; the same density as skewt_log_prob."""

    def __init__(self, nu, lam):
        if not nu > 2 or not -1 < lam < 1:
            raise ValueError("need nu > 2 and -1 < lam < 1")
        self.nu, self.lam = float(nu), float(lam)
        log_c = gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
        self._c = np.exp(log_c)
        self._a = 4 * lam * self._c * (nu - 2) / (nu - 1)
        self._b = np.sqrt(1 + 3 * lam**2 - self._a**2)
        self._k = np.sqrt(nu / (nu - 2))  # (b z + a) / s * k is Student t with nu dof
        self.label = f"skew-t (ν={nu:.1f}, λ={lam:.2f})"

    def _scale(self, z):
        return np.where(np.asarray(z) < -self._a / self._b, 1 - self.lam, 1 + self.lam)

    def pdf(self, z):
        z = np.asarray(z, dtype=float)
        s = self._scale(z)
        return self._b * self._c * (1 + ((self._b * z + self._a) / s) ** 2 / (self.nu - 2)) ** (-(self.nu + 1) / 2)

    def cdf(self, z):
        z = np.asarray(z, dtype=float)
        s = self._scale(z)
        t = stats.t.cdf((self._b * z + self._a) / s * self._k, self.nu)
        return np.where(s == 1 - self.lam, (1 - self.lam) * t, (1 - self.lam) / 2 + (1 + self.lam) * (t - 0.5))

    def ppf(self, p):
        p = np.asarray(p, dtype=float)
        left = p < (1 - self.lam) / 2
        s = np.where(left, 1 - self.lam, 1 + self.lam)
        t_p = np.where(left, p / (1 - self.lam), 0.5 + (p - (1 - self.lam) / 2) / (1 + self.lam))
        return (s * stats.t.ppf(t_p, self.nu) / self._k - self._a) / self._b


def label_of(dist):
    """Name of a distribution for legends."""
    if hasattr(dist, "label"):
        return dist.label
    if getattr(getattr(dist, "dist", None), "name", None) == "norm":
        return "N(0, 1)"
    return str(dist)
