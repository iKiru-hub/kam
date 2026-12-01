import torch
from torch import nn
import torch.nn.functional as F

from .parameters import network_parameters
from .utils import sparsemoid, sparse_topk, binary_topk


class MTL(nn.Module):
    def __init__(self, net_params=None):
        super().__init__()
        self.params = network_parameters | (net_params or {})
        for name, value in self.params.items():
            setattr(self, name, value)

        if not 1 <= self.ca3_ecin_size <= self.ecin_size:
            raise ValueError('CA3 fan-in must be between 1 and ecin_size')
        if not 0 <= self.ca1_ca3_lmbda <= 1:
            raise ValueError('ca1_ca3_lmbda must be in [0, 1]')
        if not (1 <= self.ca3_k < self.ca3_size and 1 <= self.ca1_k < self.ca1_size):
            raise ValueError('Need 1 <= K < N for CA3 and CA1')
        if self.ca1_activation not in ('smooth', 'topk'):
            raise ValueError('ca1_activation must be smooth or topk')
        if self.ca1_biological not in ('binary', 'legacy'):
            raise ValueError('ca1_biological must be binary or legacy')
        if self.ca3_activation not in ('binary', 'smooth'):
            raise ValueError('ca3_activation must be binary or smooth')

        # weights are post_pre, as in W^(post <- pre)
        w = torch.zeros(self.ca3_size, self.ecin_size)
        for i in range(self.ca3_size):
            j = torch.randperm(self.ecin_size)[:self.ca3_ecin_size]
            w[i, j] = 1 / self.ca3_size
        self.register_buffer('ca3_ecin', w)
        self.register_buffer('ca1_ca3', torch.zeros(self.ca1_size, self.ca3_size))

        self.ca1_ecin = nn.Parameter(torch.empty(self.ca1_size, self.ecin_size))
        self.ecout_ca1 = nn.Parameter(torch.empty(self.ecin_size, self.ca1_size))
        nn.init.uniform_(self.ca1_ecin, -self.ecin_size**-.5, self.ecin_size**-.5)
        nn.init.uniform_(self.ecout_ca1, -self.ca1_size**-.5, self.ca1_size**-.5)
        if self.params.get('learn_temperature', False):
            self.log_is_beta = nn.Parameter(torch.tensor(self.is_beta).log())
            self.log_ecout_beta = nn.Parameter(torch.tensor(self.ecout_beta).log())
        self.reset_memory(self.ca1_ca3_p)
        self.requires_grad_(False)

    def temperature(self, name):
        log_beta = getattr(self, 'log_' + name, None)
        return log_beta.exp() if log_beta is not None else getattr(self, name)

    def encode(self, x):
        """Differentiable CA1 code used by the autoencoder."""
        return self.activate_ca1(F.linear(x, self.ca1_ecin), self.temperature('is_beta'))

    def instruct(self, x):
        """CA1 code delivered to BTSP in biological mode."""
        return self.biological_ca1(F.linear(x, self.ca1_ecin), self.temperature('is_beta'))

    def biological_ca1(self, x, beta):
        if self.ca1_biological == 'binary':
            return binary_topk(x, self.ca1_k)
        return self.activate_ca1(x, beta)  # Reproduce the earlier smooth runs.

    def activate_ca1(self, x, beta):
        activation = sparse_topk if self.ca1_activation == 'topk' else sparsemoid
        return activation(x, self.ca1_k, beta)

    def decode(self, x):
        return torch.sigmoid(self.temperature('ecout_beta') * F.linear(x, self.ecout_ca1))

    def key(self, x):
        return self.activate_ca3(self.project_ca3(x))

    def project_ca3(self, x):
        # Equal sampled weights become exact counts, so roundoff cannot decide ties.
        w = self.ca3_ecin * self.ca3_size if self.ca3_activation == 'binary' else self.ca3_ecin
        return F.linear(x, w)

    def activate_ca3(self, x):
        if self.ca3_activation == 'binary':
            return binary_topk(x, self.ca3_k)
        return sparsemoid(x, self.ca3_k, self.ca3_beta)

    def pretrain(self, x, epochs=200, batch_size=64, lr=1e-3):
        """Train the autoencoder, then freeze it. Returns epoch MSE."""
        if self.ca1_ca3.any():
            raise ValueError('Reset associative memory before changing its encoder/decoder')
        x = x.detach().reshape(-1, self.ecin_size).to(self.ca1_ecin)
        self.requires_grad_(True)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        losses = []
        try:
            for _ in range(epochs):
                total = 0.
                for indices in torch.randperm(len(x), device=x.device).split(batch_size):
                    batch = x[indices]
                    loss = F.mse_loss(self(batch, mode='autoencoder'), batch)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * len(batch)
                losses.append(total / len(x))
        finally:
            self.requires_grad_(False)
        return losses

    @torch.no_grad()
    def store(self, x, alpha=None, R=1., IS=None):
        """BTSP; optional imposed IS replaces the encoder's instruction."""
        x = x.reshape(-1, self.ecin_size).to(self.ca1_ecin)
        rates = torch.as_tensor(self.ca1_ca3_lmbda if alpha is None else alpha,
                                device=x.device, dtype=x.dtype).flatten()
        if rates.numel() == 1:
            rates = rates.expand(len(x))
        if rates.numel() != len(x) or not (torch.isfinite(rates) & (rates >= 0) & (rates <= 1)).all():
            raise ValueError('alpha must be in [0, 1], scalar or one value per pattern')
        R = torch.as_tensor(R, device=x.device, dtype=x.dtype).flatten()
        if R.numel() not in (1, len(x)) or not (torch.isfinite(R) & (R >= 0)).all():
            raise ValueError('R must be nonnegative, scalar or one value per pattern')
        rates = rates * R
        if not (rates <= 1).all():
            raise ValueError('Need alpha * R <= 1 for bounded BTSP weights')
        if IS is not None:
            IS = torch.as_tensor(IS, device=x.device, dtype=x.dtype)
            if IS.ndim < 1 or IS.shape[-1] != self.ca1_size:
                raise ValueError('IS must have ca1_size entries per pattern')
            IS = IS.reshape(-1, self.ca1_size)
            if IS.shape[0] not in (1, len(x)) or not (torch.isfinite(IS) & (IS >= 0) & (IS <= 1)).all():
                raise ValueError('IS must be in [0, 1], one vector or one per pattern')
            IS = IS.expand(len(x), -1)
        for i, (pattern, rate) in enumerate(zip(x, rates)):
            ca3 = self.key(pattern)
            instruction = self.instruct(pattern) if IS is None else IS[i]
            self.ca1_ca3.add_(rate * instruction[:, None]
                             * (ca3[None, :] - self.ca1_ca3))

    def forward(self, x, mode='recall', return_logits=False):
        # Neither path writes associative weights. Use store() for that.
        self.ecin = x.to(self.ca1_ecin)
        if mode == 'autoencoder':
            self.ca3_hat = self.ca3 = None
            self.ca1_hat = F.linear(self.ecin, self.ca1_ecin)
            self.ca1 = self.activate_ca1(self.ca1_hat, self.temperature('is_beta'))
        elif mode == 'recall':
            self.ca3_hat = self.project_ca3(self.ecin)
            self.ca3 = self.activate_ca3(self.ca3_hat)
            self.ca1_hat = F.linear(self.ca3, self.ca1_ca3)
            self.ca1 = self.biological_ca1(self.ca1_hat, self.ca1_beta)
        else:
            raise ValueError('mode must be autoencoder or recall')
        self.ecout_hat = F.linear(self.ca1, self.ecout_ca1)
        logits = self.temperature('ecout_beta') * self.ecout_hat
        self.ecout = torch.sigmoid(logits)
        return logits if return_logits else self.ecout

    @torch.no_grad()
    def reset_memory(self, p=0., seed=None):
        """Bernoulli initial weights, not a mask. None uses nominal coactivity."""
        p = (self.ca3_k / self.ca3_size) * (self.ca1_k / self.ca1_size) if p is None else p
        if not 0 <= p <= 1:
            raise ValueError('Initial connection probability must be in [0, 1]')
        self.ca1_ca3_p = self.params['ca1_ca3_p'] = float(p)
        if p == 0:
            self.ca1_ca3.zero_()
        else:
            g = None if seed is None else torch.Generator(device=self.ca1_ca3.device).manual_seed(seed)
            self.ca1_ca3.bernoulli_(p, generator=g)
