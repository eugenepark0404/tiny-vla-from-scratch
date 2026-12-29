import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from robot.kinematics import forward, inverse

torch.manual_seed(0)
np.random.seed(0)

# 1. 정답 데이터 만들기: 위치 5000개와 그때의 관절 각도
r = np.random.uniform(0.3, 1.9, 5000)
a = np.random.uniform(0, np.pi / 2, 5000)
positions = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
angles = np.array([inverse(x, y) for x, y in positions])
X = torch.tensor(positions, dtype=torch.float32)
Y = torch.tensor(angles, dtype=torch.float32)

# 2. 신경망: 위치 2개를 받아 각도 2개를 내놓는다
model = nn.Sequential(
    nn.Linear(2, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 2),
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

# 시험 문제: 원 위의 점 60개
c = np.linspace(0, 2 * np.pi, 60)
circle = np.stack([0.8 + 0.5 * np.cos(c), 0.8 + 0.5 * np.sin(c)], axis=1)

def test():
    with torch.no_grad():
        pred = model(torch.tensor(circle, dtype=torch.float32)).numpy()
    return np.array([forward(t1, t2)[1] for t1, t2 in pred])

# 3. 학습: 예측하고, 틀린 만큼 고치기를 반복
results = {0: test()}
for step in range(1, 3001):
    loss = ((model(X) - Y) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step in (100, 3000):
        results[step] = test()
        print(step, "loss:", loss.item())

# 4. 그림: 학습 전, 중간, 끝
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (step, hand) in zip(axes, results.items()):
    ax.plot(circle[:, 0], circle[:, 1], "r--", label="target")
    ax.plot(hand[:, 0], hand[:, 1], "b-", label="neural net")
    error = np.linalg.norm(hand - circle, axis=1).mean()
    ax.set_title(f"step {step}, error {error:.3f}")
    ax.set_xlim(-0.5, 2.1)
    ax.set_ylim(-0.5, 2.1)
    ax.grid()
axes[0].legend()
plt.savefig("images/bc.png")
print("저장 완료!")
