"""Seeded full-covariance (mu/mu_w, lambda) CMA-ES with rank-mu update."""
import numpy as np


class CMAES:
    def __init__(self, mean, population=10, sigma=0.7, seed=0):
        self.mean = np.array(mean, dtype=float)
        self.n = len(mean)
        self.population = population
        self.mu = population // 2
        w = np.log(self.mu + .5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / np.sum(self.w ** 2)
        n, m = self.n, self.mueff
        self.cc = (4 + m/n) / (n + 4 + 2*m/n)
        self.cs = (m + 2) / (n + m + 5)
        self.c1 = 2 / ((n + 1.3)**2 + m)
        self.cmu = min(1-self.c1, 2*(m-2+1/m)/((n+2)**2+m))
        self.damps = 1 + 2*max(0, np.sqrt((m-1)/(n+1))-1) + self.cs
        self.chi = np.sqrt(n)*(1-1/(4*n)+1/(21*n*n))
        self.C = np.eye(n)
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.sigma = sigma
        self.generation = 0
        self.rng = np.random.default_rng(seed)

    def ask(self):
        eigenvalues, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(eigenvalues, 1e-20))
        return self.mean + self.sigma * ((self.rng.normal(size=(self.population, self.n))*self.D) @ self.B.T)

    def tell(self, samples, losses):
        if not np.isfinite(losses).all():
            raise ValueError("Nonfinite CMA-ES losses")
        selected = samples[np.argsort(losses, kind="stable")[:self.mu]]
        y = (selected-self.mean)/self.sigma
        yw = self.w @ y
        self.mean = self.w @ selected
        inverse = (self.B / self.D) @ self.B.T
        self.ps = (1-self.cs)*self.ps + np.sqrt(self.cs*(2-self.cs)*self.mueff)*(inverse @ yw)
        self.generation += 1
        h = float(np.linalg.norm(self.ps)/np.sqrt(1-(1-self.cs)**(2*self.generation))/self.chi < 1.4+2/(self.n+1))
        self.pc = (1-self.cc)*self.pc + h*np.sqrt(self.cc*(2-self.cc)*self.mueff)*yw
        self.C = ((1-self.c1-self.cmu)*self.C
                  + self.c1*(np.outer(self.pc,self.pc)+(1-h)*self.cc*(2-self.cc)*self.C)
                  + self.cmu*(y.T*self.w) @ y)
        self.C = (self.C+self.C.T)/2
        self.sigma *= np.exp(self.cs/self.damps*(np.linalg.norm(self.ps)/self.chi-1))
