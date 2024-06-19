import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler       
import matplotlib.pyplot as plt
import torch                                        
import torch.optim as optim
import torch.utils.data as data_util
from model import LSTM # model.py

# set a random seed for reproducibility
random_seed = 42
np.random.seed(random_seed)
torch.manual_seed(random_seed)
torch.cuda.manual_seed(random_seed)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def preprocess_dataframe(df):
    return df.groupby(['product', 'Date']).agg({'number_sold': 'mean'}).reset_index()

def sliding_windows(data, seq_length, predict_steps):
    x = []
    y = []

    for i in range(len(data) - seq_length - predict_steps + 1):
        _x = data[i:(i + seq_length)]
        _y = data[(i + seq_length):(i + seq_length + predict_steps)]
        x.append(_x)
        y.append(_y)

    return x,y

def create_points(values, seq_length=20, predict_steps=5, split=0.7,sc=None):
    values = values.reshape(-1, 1)
    if sc is None:
        sc = MinMaxScaler()
        values = sc.fit_transform(values)
    else:
        values = sc.transform(values)
    x, y = sliding_windows(values, seq_length, predict_steps)
    # Split into training and testing sets
    train_size = int(len(y) * split)
    # Convert to PyTorch tensors
    trainX = torch.Tensor(np.array(x[:train_size]))
    trainY = torch.Tensor(np.array(y[:train_size]))

    valX = torch.Tensor(np.array(x[train_size:]))
    valY = torch.Tensor(np.array(y[train_size:]))
    if torch.cuda.is_available():
        trainX = trainX.cuda()
        trainY = trainY.cuda()
        valX = valX.cuda()
        valY = valY.cuda()
    # reshape trainX,trainY,valX,valY
    return trainX, trainY, valX, valY, sc

class MAPELoss(torch.nn.Module):
    def __init__(self):
        super(MAPELoss, self).__init__()

    def forward(self, pred, target):
        # flatten the tensor
        pred = pred.view(-1)
        target = target.view(-1)


        epsilon = 1e-10  # To prevent division by zero
        ape = torch.abs((target - pred) / (target + epsilon))
        return torch.mean(ape) * 100

def train_model(trainX, trainY, valX, valY):
    num_epochs = 200
    learning_rate = 0.001
    input_size = 1
    hidden_size = 70
    num_layers = 1
    predict_steps = 5
    loss_fn = MAPELoss()
    batch_size = 16
    step_size = 500
    gamma = 0.5

    model = LSTM(predict_steps, input_size, hidden_size, num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_loader = data_util.DataLoader(data_util.TensorDataset(trainX, trainY), shuffle=True, batch_size=batch_size)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    val_loader = data_util.DataLoader(data_util.TensorDataset(valX, valY), batch_size=batch_size, shuffle=True)

    for epoch in range(num_epochs):
        model.train()
        total_train_loss = 0
        for batch_X, batch_Y in train_loader:
            outputs = model(batch_X)
            loss = loss_fn(outputs, batch_Y)
        
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
            optimizer.step()
            total_train_loss += loss.item()
    
        scheduler.step()
    
        # Validation loop
        total_val_loss = 0
        with torch.no_grad():
            for batch_X, batch_Y in val_loader:
                outputs = model(batch_X)
                val_loss = loss_fn(outputs, batch_Y)
                total_val_loss += val_loss.item()

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch + 1}/{num_epochs}], '
                f'Train Loss: {total_train_loss / len(train_loader):.4f}, '
                f'Validation Loss: {total_val_loss / len(val_loader):.4f}')
    model.eval()

    torch.save(model, 'model.pth2')
    
def main():
    df = pd.read_csv("train.csv")
    df_grouped = preprocess_dataframe(df)
    product_id = 5
    data = df_grouped[df_grouped['product'] == product_id]['number_sold']
    training_set = data.values
    # set every value in a 1d list
    training_set = training_set.reshape(-1, 1)
    ####

    seq_length = 20
    predict_steps = 5
    trainX, trainY, valX, valY, sc = create_points(training_set, seq_length, predict_steps)
    train_model(trainX, trainY, valX, valY)
    
main()

