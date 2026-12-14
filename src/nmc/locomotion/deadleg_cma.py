"""I3: minimal CMA-ES (Hansen 2016 tutorial, "The CMA Evolution Strategy: A Tutorial", arXiv:1604.00772) for
maximisation, with a diagonal ("separable", Ros & Hansen 2008, PPSN X) option for high-dimensional residual
policies. Picklable, so the optimisers can checkpoint every generation (resume after a laptop sleep)."""
from __future__ import annotations

import math

import numpy as np


class CMAES:
    def __init__(self, x0, sigma0: float, popsize: int | None = None, seed: int = 0, diagonal: bool = False):
        self.x = np.asarray(x0, np.float64).copy()
        n = self.n = self.x.size
        self.sigma = float(sigma0)
        self.lam = int(popsize or 4 + int(3 * math.log(n)))
        self.mu = self.lam // 2
        w = math.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        self.diagonal = diagonal
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        if diagonal:                      # sep-CMA-ES learning-rate boost (Ros & Hansen 2008)
            f = (n + 2) / 3.0
            self.c1 = min(1.0, self.c1 * f)
            self.cmu = min(1 - self.c1, self.cmu * f)
        self.damps = 1 + 2 * max(0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chiN = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        if diagonal:
            self.D2 = np.ones(n)          # diagonal covariance
        else:
            self.C = np.eye(n)
            self.B = np.eye(n)
            self.D = np.ones(n)
            self.eigen_gen = 0
        self.rng = np.random.default_rng(seed)
        self.gen = 0
        self.best_f = -np.inf
        self.best_x = self.x.copy()
        self._z = None

    def ask(self) -> np.ndarray:
        z = self.rng.standard_normal((self.lam, self.n))
        self._z = z
        if self.diagonal:
            y = z * np.sqrt(self.D2)[None, :]
        else:
            y = (z * self.D[None, :]) @ self.B.T
        self._y = y
        return self.x[None, :] + self.sigma * y

    def tell(self, X: np.ndarray, f: np.ndarray):
        """X: (lam, n) the asked points, f: (lam,) fitness to MAXIMISE."""
        f = np.asarray(f, np.float64)
        order = np.argsort(-f)
        if f[order[0]] > self.best_f:
            self.best_f = float(f[order[0]])
            self.best_x = X[order[0]].copy()
        y = self._y[order[: self.mu]]
        z = self._z[order[: self.mu]]
        yw = self.w @ y
        zw = self.w @ z
        self.x = self.x + self.sigma * yw
        n = self.n
        # step-size path (C^-1/2 y = B z)
        if self.diagonal:
            cinv_yw = zw
        else:
            cinv_yw = self.B @ zw
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * cinv_yw
        hsig = (np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * (self.gen + 1))) / self.chiN
                < 1.4 + 2 / (n + 1))
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        dh = (1 - hsig) * self.cc * (2 - self.cc)
        if self.diagonal:
            self.D2 = ((1 - self.c1 - self.cmu) * self.D2 + self.c1 * (self.pc ** 2 + dh * self.D2)
                       + self.cmu * (self.w @ (y ** 2)))
            self.D2 = np.maximum(self.D2, 1e-20)
        else:
            self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc) + dh * self.C)
                      + self.cmu * (y.T * self.w) @ y)
            self.C = np.triu(self.C) + np.triu(self.C, 1).T
            ev, self.B = np.linalg.eigh(self.C)
            self.D = np.sqrt(np.maximum(ev, 1e-20))
        self.sigma *= math.exp(min(1.0, (self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chiN - 1)))
        self.gen += 1
