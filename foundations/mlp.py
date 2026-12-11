import numpy as np
from numpy.typing import NDArray
from typing import List


class Solution:
    def forward(self, x: NDArray[np.float64], weights: List[NDArray[np.float64]], biases: List[NDArray[np.float64]]) -> NDArray[np.float64]:
        # x: 1D input array
        # weights: list of 2D weight matrices
        # biases: list of 1D bias vectors
        # Apply ReLU after each hidden layer, no activation on output layer
        # return np.round(your_answer, 5)
        for i in range(len(weights)):
            w_i, b_i = np.array(weights[i]), np.array(biases[i])
            z_i = np.dot(w_i.T, x) + b_i
            if i <len(weights)-1:
                a_i = np.maximum(z_i, 0)
            else:
                a_i = z_i
            x = a_i
        return np.round(x, 5)
