import numpy as np

SIZE = 32          # 이미지는 32 x 32 픽셀
WORLD = 2.0        # 화면은 가로 0~2, 세로 0~2를 보여 준다

COLORS = {"red": (1, 0, 0), "green": (0, 0.7, 0), "blue": (0, 0, 1)}

# 각 픽셀의 실제 좌표
centers = (np.arange(SIZE) + 0.5) * WORLD / SIZE
PX, PY = np.meshgrid(centers, centers)

def random_position():
    """팔이 닿는 곳에서 무작위로 한 점 고르기"""
    r = np.random.uniform(0.4, 1.8)
    a = np.random.uniform(0.1, np.pi / 2 - 0.1)
    return r * np.cos(a), r * np.sin(a)

def draw(objects, radius=0.15):
    """[(색 이름, x, y), ...] -> 이미지"""
    image = np.ones((SIZE, SIZE, 3), dtype=np.float32)
    for color, x, y in objects:
        inside = (PX - x) ** 2 + (PY - y) ** 2 < radius ** 2
        image[inside] = COLORS[color]
    return image
