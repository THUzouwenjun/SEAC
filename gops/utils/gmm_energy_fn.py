import torch

class GMM:
    def __init__(self, mu1, sigma1, weight1, mu2, sigma2, weight2):
        """
        Initializes the sampler with the parameters of the two normal distributions.
        
        Args:
            mu1: A tensor of shape [action_dim], the mean of the first distribution.
            mu2: A tensor of shape [action_dim], the mean of the second distribution.
            sigma: A float, the standard deviation of both distributions.
        """
        self.set_parameters(mu1, sigma1, weight1, mu2, sigma2, weight2)
    
    def set_parameters(
            self, 
            mu1: torch.Tensor,
            sigma1: float,
            weight1: float,
            mu2: torch.Tensor,
            sigma2: float,
            weight2: float
            ):
        """
        Sets the parameters of the two normal distributions.
        
        Args:
            mu1: A tensor of shape [action_dim], the mean of the first distribution.
            mu2: A tensor of shape [action_dim], the mean of the second distribution.
            sigma: A float, the standard deviation of both distributions.
        """
        assert mu1.shape == mu2.shape, "The shape of mu1 and mu2 should be the same."
        assert len(mu1.shape) == 1, "The shape of mu1 and mu2 should be [action_dim]."
        assert sigma1 > 0 and sigma2 > 0, "The standard deviation should be positive."
        assert weight1 >= 0 and weight2 >= 0, "The weight should be non-negative."
        self.mu1 = mu1
        self.mu2 = mu2
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        total_weight = weight1 + weight2
        self.weight1 = weight1 / total_weight
        self.weight2 = weight2 / total_weight

    def energy_function(self, state, action):
        """
        Calculates the energy for a given state and action, considering a weighted sum of two normal distributions.
        
        Args:
            state: A tensor of shape [batch_size, 1], representing the weight coefficient for the two distributions.
            action: A tensor of shape [batch_size, action_dim], where action_dim is 2 in this case.
        
        Returns:
            A tensor of shape [batch_size, 1] representing the energy of each state-action pair.
        """
        prob_density1 = torch.exp(-0.5 * torch.sum(((action - self.mu1) / self.sigma1) ** 2, dim=1, keepdim=True))
        prob_density2 = torch.exp(-0.5 * torch.sum(((action - self.mu2) / self.sigma2) ** 2, dim=1, keepdim=True))
        
        weighted_prob_density = self.weight1 * prob_density1 + self.weight2 * prob_density2
        
        energy = -torch.log(weighted_prob_density)
        
        return energy

    def sample(self, num_samples):
        """
        Samples from a weighted sum of two normal distributions based on the given state weights.
        
        Args:
            state: A float, representing the weight coefficient for the two distributions.
            num_samples: An integer, the number of samples to generate.
        
        Returns:
            A tensor of shape [num_samples, action_dim], representing the sampled actions.
        """
        num_samples_1 = int(self.weight1 * num_samples)
        num_samples_2 = num_samples - num_samples_1
        
        samples1 = torch.randn(num_samples_1, 2) * self.sigma1 + self.mu1
        samples2 = torch.randn(num_samples_2, 2) * self.sigma2 + self.mu2
        
        samples = torch.cat([samples1, samples2], dim=0)
        
        return samples
