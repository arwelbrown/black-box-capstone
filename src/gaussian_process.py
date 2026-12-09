import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

import config


def fit_gp(X, y, seed: int, length_scale=1.0, noise_level=1e-5, nu=2.5):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    dimension = X.shape[1]

    kernel = ConstantKernel(1.0, constant_value_bounds="fixed") * Matern(
        length_scale=np.full(dimension, length_scale),
        length_scale_bounds="fixed",
        nu=nu,
    ) + WhiteKernel(noise_level=noise_level, noise_level_bounds="fixed")

    model = GaussianProcessRegressor(
        kernel=kernel, normalize_y=True, optimizer=None, random_state=seed
    )

    model.fit(X_scaled, y)

    return model, scaler


def expected_improvement(X_candidates, model, scaler, y_best, xi=config.EI_XI):
    X_scaled = scaler.transform(X_candidates)

    mean, std = model.predict(X_scaled, return_std=True)

    std = np.maximum(std, 1e-12)

    improvement = y_best - mean - xi

    z = improvement / std

    ei = improvement * norm.cdf(z) + std * norm.pdf(z)

    return np.maximum(ei, 0.0)


def predict_with_uncertainty(X_points, model, scaler):
    """GP posterior mean and standard deviation (in the minimisation frame)."""
    mean, std = model.predict(scaler.transform(X_points), return_std=True)

    return mean, std
