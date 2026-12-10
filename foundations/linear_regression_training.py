import numpy as np
from numpy.typing import NDArray
import pdb


class Solution:
    def get_derivative(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64], N: int, X: NDArray[np.float64], desired_weight: int) -> float:
        # note that N is just len(X)
        return -2 * np.dot(ground_truth - model_prediction, X[:, desired_weight]) / N

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.squeeze(np.matmul(X, weights))

    learning_rate = 0.01

    def train_model(
        self, 
        X: NDArray[np.float64], 
        Y: NDArray[np.float64], 
        num_iterations: int, 
        initial_weights: NDArray[np.float64]
    ) -> NDArray[np.float64]:

        # you will need to call get_derivative() for each weight
        # and update each one separately based on the learning rate!
        # return np.round(your_answer, 5)
        weights = initial_weights
        for _ in range(num_iterations):
            weight_update = np.zeros_like(weights)
            model_predictions = self.get_model_prediction(X, weights)            
            for weight_idx in range(len(weights)):
                weight_update[weight_idx] = self.get_derivative(model_predictions, Y, len(X), X, weight_idx)
            weights -= self.learning_rate * weight_update
        return np.round(weights, 5)