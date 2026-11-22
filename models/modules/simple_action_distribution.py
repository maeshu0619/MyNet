"""Exact joint Gaussian likelihood for coherent three-operation exploration.

Amount means/stds belong to Add/Prune/Adjust individually. A fixed positive
correlation lets them explore small or large budgets together. The full-rank
covariance is diag(std) R diag(std), with R_ii=1 and R_ij=rho. Where coordinates
remain independent Normal latents. The 3x3 triangular solve below is analytic;
no dense GPU factorization or incorrect sum of marginal Amount scores is used.
"""
import math
import torch
from torch.distributions import Normal


class JointActionDistribution:
    def __init__(self, mean, std, correlation=0.):
        if not 0. <= float(correlation) <= .99:
            raise ValueError('Amount correlation must be in [0, .99]')
        self.mean, self.stddev = mean, std
        self.rho = float(correlation)
        self.l11 = math.sqrt(1.-self.rho**2)
        self.l21 = (self.rho-self.rho**2)/self.l11
        self.l22 = math.sqrt(1.-self.rho**2-self.l21**2)

    def sample(self):
        # Same independent underlying draw as the factorized control. Only
        # Amount's correlation changes; no extra random Where draw is added.
        with torch.no_grad():
            base = Normal(self.mean, self.stddev).sample()
            if self.rho==0.:
                return base
            z = (base[:, :3]-self.mean[:, :3])/self.stddev[:, :3]
            coupled = torch.stack((z[:,0], self.rho*z[:,0]+self.l11*z[:,1],
                self.rho*z[:,0]+self.l21*z[:,1]+self.l22*z[:,2]), dim=1)
            return torch.cat((self.mean[:, :3]+self.stddev[:, :3]*coupled, base[:, 3:]), dim=1)

    def log_prob(self, action, where_mask=None):
        x = (action[:, :3]-self.mean[:, :3])/self.stddev[:, :3]
        z0 = x[:,0]
        z1 = (x[:,1]-self.rho*z0)/self.l11
        z2 = (x[:,2]-self.rho*z0-self.l21*z1)/self.l22
        amount = -.5*(z0.square()+z1.square()+z2.square()+3.*math.log(2.*math.pi))
        amount = amount-self.stddev[:, :3].log().sum(1)-math.log(self.l11*self.l22)
        where = Normal(self.mean[:,3:], self.stddev[:,3:]).log_prob(action[:,3:])
        if where_mask is not None:
            where = where*where_mask
        return amount+where.sum(1)
