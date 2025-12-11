import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error


X = np.load('dataset/X.npy')
Y = np.load('dataset/Y.npy')


X_tr, X_val, y_tr, y_val = train_test_split(X, Y, test_size=0.2, random_state=42)


device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Device:', device)


class MLP(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_ch, 64),
            nn.ReLU(),
            nn.Linear(64,32),
            nn.ReLU(),
            nn.Linear(32,1)
        )
    def forward(self,x):
        return self.net(x).squeeze(-1)


model = MLP(X.shape[1]).to(device)
opt = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()


batch = 4096
for epoch in range(30):
    perm = np.random.permutation(len(X_tr))
    model.train()
    losses = []
    for i in range(0, len(X_tr), batch):
        idx = perm[i:i+batch]
        xb = torch.tensor(X_tr[idx], dtype=torch.float32).to(device)
        yb = torch.tensor(y_tr[idx], dtype=torch.float32).to(device)
        opt.zero_grad()
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    with torch.no_grad():
        pv = model(torch.tensor(X_val, dtype=torch.float32).to(device)).cpu().numpy()
    rmse = (np.mean((y_val - pv)**2))**0.5

    print(f"Epoch {epoch+1} train_loss={np.mean(losses):.3f} val_rmse={rmse:.3f}")


torch.save(model.state_dict(), 'model_small.pth')
print('Model saved.')