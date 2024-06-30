import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error
import torch
from sklearn.preprocessing import MinMaxScaler
from model import LSTM
df = pd.read_csv("test_example.csv")
 # load model.pth state dict
model = torch.load("model.pth")
window_size = 20  # please fill in your own choice: this is the length of history you have to decide
sc = MinMaxScaler()
# split the data set by the combination of `store` and `product``
gb = df.groupby(["store", "product"])
groups = {x: gb.get_group(x) for x in gb.groups}
scores = {}

for key, data in groups.items():
    # By default, we only take the column `number_sold`.
    # Please modify this line if your model takes other columns as input
    X = data['number_sold'].values # convert to numpy array
    N = X.shape[0]  # total number of testing time steps
    X = sc.fit_transform(X.reshape(-1, 1)).reshape(-1)  # normalize the data
    mape_score = []
    start = window_size
    while start + 5 <= N:
        inputs = X[(start - window_size) : start]
        inputs = sc.transform(inputs.reshape(-1, 1)).reshape(-1)
        targets = X[start : (start + 5)]
        targets = sc.inverse_transform(targets.reshape(-1, 1)).reshape(-1)
        inputs = torch.tensor(inputs).float().unsqueeze(0).unsqueeze(-1)
        inputs = inputs.to("cuda")
        predictions = model(inputs)
        predictions = predictions.squeeze().cpu().detach().numpy()
        predictions = sc.inverse_transform(predictions.reshape(-1, 1)).reshape(-1)
        # predictions = np.random.rand(5, 1)
        start += 5
        # calculate the performance metric
        mape_score.append(mean_absolute_percentage_error(targets, predictions))
    scores[key] = mape_score

# save the performance metrics to file
np.savez("score.npz", scores=scores)

mean_mapes = []
for key, value in scores.items():
    mean_mapes.append(np.mean(value))

data = np.load("score.npz", allow_pickle=True)

lst = data.files
for item in lst:
    print(item)
    print(data[item])
    
print("\n Average mape score:", np.mean(mape_score))
print(np.mean(mean_mapes)*100)