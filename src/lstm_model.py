import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=128, num_layers=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.lstm(x, hidden)
        out = self.fc(out)
        return out, hidden

    def generate(self, start_tokens, max_len=20, tokenizer=None, device='cpu'):
        self.eval()
        generated = start_tokens[:]
        input_seq = torch.tensor(start_tokens, dtype=torch.long, device=device).unsqueeze(0)
        hidden = None
        with torch.no_grad():
            for _ in range(max_len):
                out, hidden = self.forward(input_seq, hidden)
                next_token = torch.argmax(out[0, -1, :]).item()
                generated.append(next_token)
                input_seq = torch.tensor([next_token], dtype=torch.long, device=device).unsqueeze(0)

                if len(generated) >= max_len or next_token == 102:
                    break
        return generated