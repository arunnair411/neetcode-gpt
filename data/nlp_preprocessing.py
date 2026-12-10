import torch
import torch.nn as nn
from torchtyping import TensorType

# torch.tensor(python_list) returns a Python list as a tensor
class Solution:
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:

        words = set()
        combined = positive + negative
        for sentence in combined:
            for word in sentence.split():
                words.add(word)
        
        word_list = sorted(list(words))

        words_to_int = {word: idx+1 for (idx, word) in enumerate(word_list)}

        def encode(sentence):
            return torch.tensor([words_to_int[word] for word in sentence.split()])

        output = []
        for sentence in combined:
            output.append(encode(sentence))
        
        return torch.nn.utils.rnn.pad_sequence(output, batch_first = True)

