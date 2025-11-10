import torch
from torch.utils.data import Dataset

class NextTokenDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=20):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.samples = []

        for line in texts:
            #print('line: ', line)
            tokens = tokenizer.encode(line)
            for i in range(2, len(tokens)):
                context = tokens[0:i]
                target = tokens[i]
                
                self.samples.append((context, target))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x), torch.tensor(y)
