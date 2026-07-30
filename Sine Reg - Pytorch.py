import nnfs
import torch
import numpy as np
import torch.nn as nn 
import nnfs.datasets as ds
import torch.optim as optim 
import matplotlib.pyplot as plt

nnfs.init()

# 1. Generate and correctly split the data
X, y = ds.sine_data(100)
split = int(0.8 * len(X))

# Convert to PyTorch tensors first, THEN split them
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32) 

torch.manual_seed(42)
indices = torch.randperm(len(X_tensor))
X_tensor = X_tensor[indices]
y_tensor = y_tensor[indices]

X_train, X_val = X_tensor[:split], X_tensor[split:]
y_train, y_val = y_tensor[:split], y_tensor[split:]

# 2. Model definition
model = nn.Sequential( 
    nn.Linear(1, 64),
    nn.ReLU(),
    nn.Dropout(p=0.2),
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Dropout(p=0.2),
    nn.Linear(64, 1)
)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01) # Slightly bumped LR for faster learning

# 3. Training Loop
for epoch in range(10001):
    model.train() # Make sure dropout is active for training
    
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 1000 == 0:
        model.eval() # Turn off dropout to check accuracy cleanly
        with torch.no_grad():
            val_outputs = model(X_val)
            ss_res = torch.sum((y_val - val_outputs) ** 2)
            ss_tot = torch.sum((y_val - torch.mean(y_val)) ** 2)
            r2_accuracy = 1 - (ss_res / ss_tot)

        print(
            f"Epoch {epoch:5d} | "
            f"Train Loss: {loss.item():.4f} | "
            f"Val R² Accuracy: {r2_accuracy.item()*100:.2f}%"
        )

# 4. Final Evaluation
model.eval() 
with torch.no_grad():
    final_outputs = model(X_tensor)
    ss_res = torch.sum((y_tensor - final_outputs) ** 2)
    ss_tot = torch.sum((y_tensor - torch.mean(y_tensor)) ** 2)
    final_r2 = 1 - (ss_res / ss_tot)
    final_loss = criterion(final_outputs, y_tensor)

print("\nTraining Complete")
print("----------------------------")
print(f"Final Loss     : {final_loss.item():.4f}")
print(f"Final Accuracy : {final_r2.item()*100:.2f}%")

plt.figure(figsize=(10, 5))

sort_indices = torch.argsort(X_tensor.flatten())
X_sorted = X_tensor[sort_indices].numpy()
y_sorted = y_tensor[sort_indices].numpy()
predictions_sorted = final_outputs[sort_indices].numpy()

plt.scatter(X_sorted, y_sorted, color="blue", label="True Sine Wave", alpha=0.6)
plt.scatter(X_sorted, predictions_sorted, color="red", label="Model Predictions")

plt.title("Regression Model Fit on Sine Data (Sorted Visualization)")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()