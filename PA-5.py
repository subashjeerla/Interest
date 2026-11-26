#------------------ DO NOT EDIT --------------------------
!pip install -q "tqdm>=4.36.1"

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import pandas as pd
import numpy as np

# seaborn - Python data visualization library based on matplotlib
import seaborn as sns
import matplotlib.pyplot as plt
%matplotlib inline

# Tqdm is a Python library that provides fast,
# extensible progress bars for loops and iterables.
from tqdm.notebook import tqdm

# math module provides access to the mathematical functions defined by the C standard
import math

torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(0)

##--------------------------------========================================================
#---------------------------- DO NOT EDIT --------------------------
# Following code snippet generates a binary sequence for Training
#-------------------------------------------------------------------
num_samples  = 1000
sequence_len = 10

# Sequences
X_train = np.zeros((num_samples, sequence_len))
for row_idx in range(num_samples):
    X_train[row_idx,:] = np.around(np.random.rand(sequence_len)).astype(int)
print("Dataset X_train",X_train)

# Sample target
y_train = np.sum(X_train, axis=1)
print("Label Set",y_train)


X_test = np.asmatrix([[0, 1, 1, 0, 1, 0, 1, 1, 1, 1]])
y_test = X_test.sum()
print("Sample testing Label",y_test)


# Necessary preprocessing of data
X_train= torch.Tensor(X_train)
y_train=torch.Tensor(y_train)
X_test= torch.tensor(X_test)
y_test=torch.tensor(y_test)
y_test=torch.unsqueeze(y_test, 0)

ds_train = torch.utils.data.TensorDataset(X_train, y_train)
train_loader = torch.utils.data.DataLoader(ds_train, batch_size=32, shuffle=True)

ds_test = torch.utils.data.TensorDataset(X_test, y_test)
test_loader = torch.utils.data.DataLoader(ds_test, batch_size=32, shuffle=True)
##===================================================================================================
#---------------------------- DO NOT EDIT --------------------------
# Following code snippet generates a batch of binary sequence for Testing
#-------------------------------------------------------------------
num_samples = 10
sequence_len = 10

# Sequences
Testing_X = np.zeros((num_samples, sequence_len))
for row_idx in range(num_samples):
    Testing_X[row_idx,:] = np.around(np.random.rand(sequence_len)).astype(int)
print(Testing_X)

# Batch Targets
Testing_Y = np.sum(Testing_X, axis=1)
print(Testing_Y)

# Necessary preprocessing of data
Testing_X = torch.tensor(Testing_X)
Testing_Y=torch.tensor(Testing_Y)
# Testing_Y=torch.unsqueeze(Testing_Y, 0)

ds_test_batch = torch.utils.data.TensorDataset(Testing_X, Testing_Y)
test_loader_batch = torch.utils.data.DataLoader(ds_test_batch, batch_size=10, shuffle=True)
##===============================================0000000000000000000000000000==========================================================
# Template for the Custom LSTM Cell given below
# Include paramters as required and implement all necessary methods

class CustomLSTMCell(nn.Module):

    def __init__(self, input_size, hidden_size):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size

        self.Wf = nn.Linear(input_size + hidden_size, hidden_size)
        self.Wi = nn.Linear(input_size + hidden_size, hidden_size)
        self.Wc = nn.Linear(input_size + hidden_size, hidden_size)
        self.Wo = nn.Linear(input_size + hidden_size, hidden_size)

    def forget_gate(self, x, h_prev):

        combined = torch.cat((x, h_prev), dim=1)
        return torch.sigmoid(self.Wf(combined))

    def input_gate(self, x, h_prev):

        combined = torch.cat((x, h_prev), dim=1)
        return torch.sigmoid(self.Wi(combined))

    def cell_gate(self, x, h_prev):

        combined = torch.cat((x, h_prev), dim=1)
        return torch.tanh(self.Wc(combined))

    def output_gate(self, x, h_prev):

        combined = torch.cat((x, h_prev), dim=1)
        return torch.sigmoid(self.Wo(combined))

    def forward(self, x, h_prev, c_prev):

        ft = self.forget_gate(x, h_prev)

        it = self.input_gate(x, h_prev)

        ct_candidate = self.cell_gate(x, h_prev)

        c_t = ft * c_prev + it * ct_candidate

        ot = self.output_gate(x, h_prev)

        h_t = ot * torch.tanh(c_t)

        return h_t, c_t

##=================================================================================================
# Template for the LSTM Network given below
# Include paramters as required and implement all necessary methods
# Network with 2 linear layers at the end and hidden nodes as hyperparameter


class customLSTM(nn.Module):

    def __init__(self, input_size=1, hidden_size=32):

        super().__init__()

        self.hidden_size = hidden_size

        self.lstm_cell = CustomLSTMCell(
            input_size,
            hidden_size
        )

        self.fc1 = nn.Linear(
            hidden_size,
            16
        )

        self.fc2 = nn.Linear(
            16,
            1
        )

    def forward(self, x):

        batch_size = x.size(0)

        h = torch.zeros(
            batch_size,
            self.hidden_size
        )

        c = torch.zeros(
            batch_size,
            self.hidden_size
        )

        for t in range(x.size(1)):

            x_t = x[:, t].unsqueeze(1)

            h, c = self.lstm_cell(
                x_t,
                h,
                c
            )

        x = torch.relu(
            self.fc1(h)
        )

        x = self.fc2(x)

        return x.squeeze()
#=========================================================================================================
# Train customLSTM - 1
# Plot loss and accuracy curves
# Print Training accuracy

def train_model(loss_function,
                lr=0.01,
                hidden_size=32,
                epochs=50):

    model = customLSTM(
        input_size=1,
        hidden_size=hidden_size
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=lr
    )

    loss_history = []

    for epoch in range(epochs):

        model.train()

        epoch_loss = 0

        for x_batch, y_batch in train_loader:

            optimizer.zero_grad()

            predictions = model(x_batch)

            loss = loss_function(
                predictions,
                y_batch
            )

            loss.backward()

            optimizer.step()

            epoch_loss += loss.item()

        loss_history.append(epoch_loss)

    return model, loss_history


model_l1, l1_losses = train_model(
    nn.L1Loss(),
    lr=0.01,
    hidden_size=32,
    epochs=100
)

plt.figure(figsize=(8,5))
plt.plot(l1_losses)
plt.title("L1 Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()

model_l1.eval()

correct = 0
total = 0

with torch.no_grad():

    preds = model_l1(X_train)

    preds = torch.round(preds)

    correct = (preds == y_train).sum().item()

    total = len(y_train)

train_acc_l1 = 100 * correct / total

print("Training Accuracy (L1):",
      train_acc_l1,"%")


with torch.no_grad():

    pred = model_l1(X_test.float())

print("\nSample Test")

print("Predicted Sum:",
      round(pred.item()))

print("Actual Sum:",
      y_test.item())

#==========================================================================================================
# Train customLSTM - 2
# Plot loss and accuracy curves
# Print Training accuracy



model_mse, mse_losses = train_model(
    nn.MSELoss(),
    lr=0.01,
    hidden_size=32,
    epochs=100
)

plt.figure(figsize=(8,5))
plt.plot(mse_losses)
plt.title("MSE Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()


model_mse.eval()

with torch.no_grad():

    preds = model_mse(X_train)

    preds = torch.round(preds)

    correct = (preds == y_train).sum().item()

    total = len(y_train)

train_acc_mse = 100 * correct / total

print("Training Accuracy (MSE):",
      train_acc_mse,"%")
#====================================================================================
# Use best customLSTM on Testing data
# Print accuracy of a batch of data.


if train_acc_l1 > train_acc_mse:

    best_model = model_l1
    model_name = "L1"

else:

    best_model = model_mse
    model_name = "MSE"

print("\nBest Model:", model_name)

best_model.eval()

with torch.no_grad():

    batch_pred = best_model(
        Testing_X.float()
    )

batch_pred = torch.round(batch_pred)

accuracy = (
    batch_pred == Testing_Y
).float().mean()

print("\nBatch Test Accuracy:",
      accuracy.item()*100,"%")

print("\nPredictions")
print(batch_pred)

print("\nActual")
print(Testing_Y)


#================================================================================

print("\nOBSERVATIONS")
print("1. Long Short Term Memory (LSTM) overcoome the problems in rnn as Vanishing gradient,Long term dependency .")
print("2. Forget gate controls information retention.")
print("3. Input gate adds new information.")
print("4. Output gate controls hidden state exposure.")
print("5. MSE usually converges faster for this regression task.")
print("6. Network predicts binary sequence sums accurately.")
