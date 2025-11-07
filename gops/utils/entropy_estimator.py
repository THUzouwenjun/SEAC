import torch
import numpy as np
from sklearn.mixture import GaussianMixture

EPSILON = 1e-8  # A small constant to prevent numerical issues (e.g., log(0), division by zero).

class EntropyEstimator:
    """
    A class for estimating the entropy of given samples using a Gaussian Mixture Model (GMM).
    The GMM implementation is based on sklearn.mixture.GaussianMixture.
    """
    def __init__(self, n_components=5, covariance_type='diag'):
        """
        Initializes the EntropyEstimator.

        Args:
            n_components (int): The number of components in the Gaussian Mixture Model.
            covariance_type (str): The type of covariance for the GMM ('full', 'tied', 'diag', 'spherical').
        """
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.gmm_estimator = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            random_state=0,  # Ensures deterministic fitting behavior of the estimator.
            n_init=10        # Number of initializations to perform, a common practice.
        )

    def estimate(self, tensor):
        """
        Estimates the entropy of given samples using a Gaussian Mixture Model (GMM from sklearn).

        Args:
            tensor (torch.Tensor or np.ndarray): The input samples, expected shape [n_samples, n_features].
                                                 If the input is a torch.Tensor, it will be converted to a NumPy array for use with sklearn's GMM.

        Returns:
            float: The estimated entropy.
        """
        if not isinstance(tensor, (torch.Tensor, np.ndarray)):
            raise TypeError(f"Input must be a PyTorch Tensor or a NumPy array, but got {type(tensor)}")

        if isinstance(tensor, torch.Tensor):
            samples_numpy = tensor.detach().cpu().numpy()
        else:
            samples_numpy = tensor

        if samples_numpy.ndim != 2:
            raise ValueError(f"Input samples should be 2-dimensional (n_samples, n_features), but got {samples_numpy.ndim} dimensions")
        if samples_numpy.shape[0] == 0:
            raise ValueError("Input samples cannot be empty (n_samples > 0)")
        if samples_numpy.shape[1] == 0:
            raise ValueError("The number of features in the input samples cannot be zero (n_features > 0)")

        if samples_numpy.shape[0] < self.n_components:
            print(f"Warning (EntropyEstimator): The number of samples ({samples_numpy.shape[0]}) is less than the number of GMM components ({self.n_components}). "
                  "GMM fitting may perform poorly or fail.")

        try:
            # Fit the data using the sklearn GMM.
            self.gmm_estimator.fit(samples_numpy)
        except ValueError as e:
            print(f"Error during GMM fitting (EntropyEstimator): {e}")
            print(f"Number of samples: {samples_numpy.shape[0]}, Number of GMM components: {self.n_components}")
            return np.nan  # Return NaN to indicate an error.

        # Compute the log-probability density for each sample point using the sklearn GMM.
        log_prob = self.gmm_estimator.score_samples(samples_numpy)
        # Entropy is the negative of the mean log-probability.
        sample_entropy = -np.mean(log_prob)

        return sample_entropy