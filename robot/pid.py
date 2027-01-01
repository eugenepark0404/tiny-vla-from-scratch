import numpy as np
import matplotlib.pyplot as plt

dt = 0.01                    # time per step (seconds)
target = np.deg2rad(45)      # target angle

def simulate(Kp, Ki, Kd, steps=800):
    angle, speed, total = 0.0, 0.0, 0.0
    history = []
    for i in range(steps):
        error = target - angle            # angle left to the target
        total = total + error * dt        # error accumulated so far
        torque = Kp * error + Ki * total - Kd * speed   # motor torque (PID)

        gravity = 5 * np.cos(angle)       # pull of gravity
        speed = speed + (torque - gravity) * dt
        angle = angle + speed * dt
        history.append(np.rad2deg(angle))
    return history

if __name__ == "__main__":
    time = np.arange(800) * dt
    plt.plot(time, simulate(20, 0, 0), label="P")
    plt.plot(time, simulate(20, 0, 6), label="PD")
    plt.plot(time, simulate(20, 15, 6), label="PID")
    plt.axhline(45, color="black", linestyle="--", label="target")
    plt.xlabel("time (s)")
    plt.ylabel("angle (deg)")
    plt.legend()
    plt.grid()
    plt.savefig("images/pid.png")
    print("Saved!")
