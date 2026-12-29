import numpy as np
import matplotlib.pyplot as plt

dt = 0.01                    # 한 번 계산할 때 흐르는 시간(초)
target = np.deg2rad(45)      # 목표 각도

def simulate(Kp, Ki, Kd, steps=800):
    angle, speed, total = 0.0, 0.0, 0.0
    history = []
    for i in range(steps):
        error = target - angle            # 목표까지 남은 각도
        total = total + error * dt        # 지금까지 쌓인 오차
        torque = Kp * error + Ki * total - Kd * speed   # 모터 힘 (PID)

        gravity = 5 * np.cos(angle)       # 중력이 당기는 힘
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
    print("저장 완료!")
