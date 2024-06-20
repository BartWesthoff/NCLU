from torch import nn
import torch
class LSTM(nn.Module):

    def __init__(self, predict_steps, input_size, hidden_size, num_layers):
        super(LSTM, self).__init__()

        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers)
        self.output_unit = nn.Linear(hidden_size, predict_steps)

    def forward(self, x: torch.Tensor):
        x = x.transpose(0, 1)  # Transpose to (seq_len, batch_size, input_size)
        output, _ = self.lstm(x)
        output = output[-1]  # Take the output from the last time step
        output = self.output_unit(output)
        return output
    
    def predict(self, x:torch.tensor):
        self.eval()
        with torch.no_grad():
            output = self.forward(x)
        return output