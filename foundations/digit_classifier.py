import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        # Define the architecture here
        self.linear_layer_1 = nn.Linear(28*28, 512)
        self.relu_layer = nn.ReLU()
        self.dropout_layer = nn.Dropout(p=0.2)
        self.linear_layer_2 = nn.Linear(512, 10)
        self.sigmoid_layer = nn.Sigmoid()
    
    def forward(self, images: TensorType[float]) -> TensorType[float]:
        torch.manual_seed(0)
        # Return the model's prediction to 4 decimal places
        x = self.linear_layer_1(images)
        x = self.relu_layer(x)
        x = self.dropout_layer(x)
        x = self.linear_layer_2(x)
        x = self.sigmoid_layer(x)

        return torch.round(x, decimals=4)
