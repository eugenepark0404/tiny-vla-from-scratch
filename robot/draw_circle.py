import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from robot.kinematics import forward, inverse

# 60 points on the circle the fingertip follows
angles = np.linspace(0, 2 * np.pi, 60)
xs = 0.8 + 0.5 * np.cos(angles)
ys = 0.8 + 0.5 * np.sin(angles)

fig, ax = plt.subplots(figsize=(5, 5))
ax.set_xlim(-1, 2)
ax.set_ylim(-1, 2)
ax.grid()
arm, = ax.plot([], [], "o-", linewidth=4)
trail, = ax.plot([], [], "r-")

def update(i):
    t1, t2 = inverse(xs[i], ys[i])
    elbow, hand = forward(t1, t2)
    arm.set_data([0, elbow[0], hand[0]], [0, elbow[1], hand[1]])
    trail.set_data(xs[:i + 1], ys[:i + 1])

ani = FuncAnimation(fig, update, frames=len(xs))
ani.save("images/circle.gif", writer=PillowWriter(fps=20))
print("Saved!")
