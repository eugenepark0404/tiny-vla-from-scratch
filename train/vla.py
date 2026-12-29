import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from robot.kinematics import forward, inverse
from robot.scene import COLORS, draw, random_position

torch.manual_seed(0)
np.random.seed(0)

# 1. 언어: 단어마다 번호를 붙인다
SENTENCES = ["go to the {} circle", "touch the {} one", "move to {}"]
words = sorted(set(" ".join(SENTENCES).replace("{}", "").split()) | set(COLORS))
WORD_ID = {word: i for i, word in enumerate(words)}

def encode(sentence):
    """문장 -> 어떤 단어가 들어 있는지 0과 1로 표시"""
    vector = np.zeros(len(words), dtype=np.float32)
    for word in sentence.split():
        vector[WORD_ID[word]] = 1
    return vector

# 2. 데이터: 원 세 개가 있는 이미지 + 명령 -> 정답 각도
def random_scene():
    """겹치지 않는 원 세 개 놓기"""
    while True:
        p = np.array([random_position() for _ in range(3)])
        gaps = [np.linalg.norm(p[a] - p[b]) for a, b in [(0, 1), (0, 2), (1, 2)]]
        if min(gaps) > 0.35:
            return {color: tuple(xy) for color, xy in zip(COLORS, p)}

def make_data(n):
    images, texts, angles, goals, sentences = [], [], [], [], []
    for _ in range(n):
        scene = random_scene()
        color = np.random.choice(list(COLORS))
        sentence = np.random.choice(SENTENCES).format(color)
        images.append(draw([(c, x, y) for c, (x, y) in scene.items()]))
        texts.append(encode(sentence))
        angles.append(inverse(*scene[color]))
        goals.append(scene[color])
        sentences.append(sentence)
    X = torch.tensor(np.array(images)).permute(0, 3, 1, 2)
    T = torch.tensor(np.array(texts))
    Y = torch.tensor(np.array(angles), dtype=torch.float32)
    return X, T, Y, np.array(goals), sentences

# 3. 모델: 눈(vision) + 귀(language) -> 행동(action)
class TinyVLA(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.language = nn.Linear(len(words), 32)
        self.action = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 256), nn.ReLU(),
            nn.Linear(256, 2),
        )

    def forward(self, image, text):
        seen = self.vision(image)                       # 이미지에서 찾은 특징 32가지
        focus = torch.sigmoid(self.language(text))      # 문장이 정한 각 특징의 중요도 (0~1)
        return self.action(seen * focus[:, :, None, None])

def test(model, X, T, goals):
    with torch.no_grad():
        pred = model(X, T).numpy()
    hands = np.array([forward(t1, t2)[1] for t1, t2 in pred])
    return pred, np.linalg.norm(hands - goals, axis=1)

if __name__ == "__main__":
    X, T, Y, _, _ = make_data(20000)
    X_test, T_test, _, goals, _ = make_data(500)

    model = TinyVLA()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(1, 21):
        order = torch.randperm(len(X))
        for i in range(0, len(X), 64):
            batch = order[i:i + 64]
            loss = ((model(X[batch], T[batch]) - Y[batch]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0:
            errors = test(model, X_test, T_test, goals)[1]
            print(f"epoch {epoch}, 평균 오차 {errors.mean():.3f}, 성공률 {(errors < 0.15).mean():.0%}")

    # 문장을 엉터리로 섞으면? (언어를 정말 쓰는지 확인)
    errors = test(model, X_test, T_test[torch.randperm(500)], goals)[1]
    print(f"문장을 섞었을 때 성공률 {(errors < 0.15).mean():.0%}")

    # 4. 같은 이미지에 명령만 바꿔 보기
    scene = random_scene()
    image = draw([(c, x, y) for c, (x, y) in scene.items()])
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    for ax, color in zip(axes, COLORS):
        sentence = f"go to the {color} circle"
        with torch.no_grad():
            t1, t2 = model(torch.tensor(image).permute(2, 0, 1)[None],
                           torch.tensor(encode(sentence))[None])[0].numpy()
        elbow, hand = forward(t1, t2)
        ax.imshow(image, origin="lower", extent=[0, 2, 0, 2])
        ax.plot([0, elbow[0], hand[0]], [0, elbow[1], hand[1]], "ko-", linewidth=3)
        ax.set_xlim(-0.5, 2)
        ax.set_ylim(-1, 2)
        ax.set_title(sentence)
    plt.savefig("images/vla.png")
    torch.save(model.state_dict(), "vla.pt")
    print("저장 완료!")
