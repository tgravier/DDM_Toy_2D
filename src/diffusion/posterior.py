import math

import torch
from torch.distributions import (
    Categorical,
    MultivariateNormal,
)

from src.diffusion.schedule import (
    alpha_t,
    sigma_t,
)


class ExactPosterior:
    """
    Exact posterior for the toy Gaussian mixture setup.

    Computes:
        p(x0 | xt)

    analytically.
    """

    def __init__(
        self,
        mu1,
        mu2,
        sigma,
    ):

        self.mu1 = mu1
        self.mu2 = mu2

        self.sigma = sigma

    def posterior_component_params(
        self,
        xt,
        t,
        mu_k,
    ):
        """
        Posterior Gaussian parameters for one component.
        """

        alpha = alpha_t(t)
        sigma_t_value = sigma_t(t)

        prior_var = self.sigma ** 2
        noise_var = sigma_t_value ** 2

        posterior_var = 1.0 / (
            (1.0 / prior_var)
            +
            (alpha ** 2 / noise_var)
        )

        posterior_mean = posterior_var * (
            (mu_k / prior_var)
            +
            (alpha * xt / noise_var)
        )

        return posterior_mean, posterior_var

    def component_log_probs(
        self,
        xt,
        t,
    ):
        """
        Compute log p(xt | component_k)
        """

        alpha = alpha_t(t)
        sigma_t_value = sigma_t(t)

        marginal_var = (
            alpha ** 2 * self.sigma ** 2
            +
            sigma_t_value ** 2
        )

        cov = marginal_var * torch.eye(2)

        dist1 = MultivariateNormal(
            alpha * self.mu1,
            cov,
        )

        dist2 = MultivariateNormal(
            alpha * self.mu2,
            cov,
        )

        logp1 = dist1.log_prob(xt)
        logp2 = dist2.log_prob(xt)

        return torch.stack([logp1, logp2])

    def posterior_weights(
        self,
        xt,
        t,
    ):
        """
        Mixture weights p(k | xt)
        """

        log_probs = self.component_log_probs(
            xt,
            t,
        )

        weights = torch.softmax(
            log_probs,
            dim=0,
        )

        return weights

    def sample(
        self,
        xt,
        t,
        n_samples,
    ):
        """
        Sample from exact posterior p(x0 | xt)
        """

        weights = self.posterior_weights(
            xt,
            t,
        )

        categorical = Categorical(weights)

        component_ids = categorical.sample(
            (n_samples,)
        )

        samples = []

        for k in component_ids:

            mu_k = (
                self.mu1
                if k == 0
                else self.mu2
            )

            mean, var = self.posterior_component_params(
                xt,
                t,
                mu_k,
            )

            cov = var * torch.eye(2)

            dist = MultivariateNormal(
                mean,
                cov,
            )

            x0 = dist.sample()

            samples.append(x0)

        return torch.stack(samples)

import torch


def compute_posterior_mean(
    x0,
    xt,
    s,
    t,
    epsilon=1.0,
):

    alpha_s = 1.0 - s
    alpha_t = 1.0 - t

    sigma_s = s
    sigma_t = t

    r11 = (
        (alpha_t / alpha_s)
        * (sigma_s**2 / sigma_t**2)
    )

    r12 = (
        (alpha_t / alpha_s)
        * (sigma_s**2 / sigma_t**2) ** 2
    )

    r22 = (
        (alpha_t / alpha_s) ** 2
        * (sigma_s**2 / sigma_t**2) ** 2
    )

    mu = (
        (
            epsilon**2 * r12
            + (1 - epsilon**2) * r11
        )
        * xt
        +
        alpha_s
        * (
            1
            - epsilon**2 * r22
            - (1 - epsilon**2) * r11
        )
        * x0
    )

    return mu


def compute_posterior_std(
    s,
    t,
    epsilon=1.0,
):

    alpha_s = 1.0 - s
    alpha_t = 1.0 - t

    sigma_s = s
    sigma_t = t

    r11 = (
        (alpha_t / alpha_s)
        * (sigma_s**2 / sigma_t**2)
    )

    variance = (
        sigma_s**2
        * (
            1
            - (
                epsilon**2 * r11
                + (1 - epsilon**2)
            ) ** 2
        )
    )

    variance = max(
        variance,
        1e-8,
    )

    return variance**0.5