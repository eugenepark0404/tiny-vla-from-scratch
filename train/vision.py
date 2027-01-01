import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from robot.kinematics import forward, inverse
from robot.scene import draw, random_position

torch.manual_seed(0)
np.random.seed(0)

def make_data(n):
    """n red circle images, the correct angles, and the true circle positions"""
    positions = [random_position() for _ in range(n)]
    images = np.array([draw([("red", x, y)]) for x, y in positions])
    angles = np.array([inverse(x, y) for x, y in positions])
    X = torch.tensor(images).permute(0, 3, 1, 2)      # (count, color, height, width)
    Y = torch.tensor(angles, dtype=torch.float32)
    return X, Y, np.array(positions)

X, Y, _ = make_data(5000)
X_test, _, goal = make_data(200)                      # new images not seen in training

model = nn.Sequential(
    nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),    # 32 -> 16
    nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),   # 16 -> 8
    nn.Flatten(),
    nn.Linear(32 * 8 * 8, 128), nn.ReLU(),
    nn.Linear(128, 2),
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

def test():
    with torch.no_grad():
        pred = model(X_test).numpy()
    hands = np.array([forward(t1, t2)[1] for t1, t2 in pred])
    return pred, np.linalg.norm(hands - goal, axis=1)

print("mean error before training:", test()[1].mean())
for epoch in range(1, 21):
    order = torch.randperm(len(X))
    for i in range(0, len(X), 64):                    # train in batches of 64
        batch = order[i:i + 64]
        loss = ((model(X[batch]) - Y[batch]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if epoch % 5 == 0:
        print("epoch", epoch, "mean error:", test()[1].mean())

pred, errors = test()
print("share inside the circle:", (errors < 0.15).mean())

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for i, ax in enumerate(axes):
    ax.imshow(X_test[i].permute(1, 2, 0), origin="lower", extent=[0, 2, 0, 2])
    elbow, hand = forward(*pred[i])
    ax.plot([0, elbow[0], hand[0]], [0, elbow[1], hand[1]], "ko-", linewidth=3)
    ax.set_xlim(-0.5, 2)
    ax.set_ylim(-1, 2)
    ax.set_title(f"error {errors[i]:.3f}")
plt.savefig("images/vision.png")
print("Saved!")
