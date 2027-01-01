import numpy as np

SIZE = 32          # images are 32 x 32 pixels
WORLD = 2.0        # the view covers x from 0 to 2 and y from 0 to 2

COLORS = {"red": (1, 0, 0), "green": (0, 0.7, 0), "blue": (0, 0, 1)}

# World coordinates of each pixel
centers = (np.arange(SIZE) + 0.5) * WORLD / SIZE
PX, PY = np.meshgrid(centers, centers)

def random_position():
    """Pick a random point within reach of the arm"""
    r = np.random.uniform(0.4, 1.8)
    a = np.random.uniform(0.1, np.pi / 2 - 0.1)
    return r * np.cos(a), r * np.sin(a)

def draw(objects, radius=0.15):
    """[(color name, x, y), ...] -> image"""
    image = np.ones((SIZE, SIZE, 3), dtype=np.float32)
    for color, x, y in objects:
        inside = (PX - x) ** 2 + (PY - y) ** 2 < radius ** 2
        image[inside] = COLORS[color]
    return image
