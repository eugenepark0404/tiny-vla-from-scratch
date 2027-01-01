import numpy as np
import matplotlib.pyplot as plt

def forward(t1, t2, L1=1.0, L2=1.0):
    """Joint angles (radians) -> elbow and fingertip positions"""
    elbow = np.array([L1*np.cos(t1), L1*np.sin(t1)])
    hand = elbow + np.array([L2*np.cos(t1+t2), L2*np.sin(t1+t2)])
    return elbow, hand

def inverse(x, y, L1=1.0, L2=1.0):
    """Fingertip position -> joint angles (radians)"""
    c2 = (x**2 + y**2 - L1**2 - L2**2) / (2 * L1 * L2)
    if abs(c2) > 1 + 1e-9:
        raise ValueError("Position is out of reach")
    t2 = np.arccos(np.clip(c2, -1, 1))
    alpha = np.arctan2(y, x)
    beta = np.arctan2(L2 * np.sin(t2), L1 + L2 * np.cos(t2))
    t1 = alpha - beta
    return t1, t2

if __name__ == "__main__":
    h = np.pi / 2
    assert np.allclose(forward(0, 0)[1], [2, 0])
    assert np.allclose(forward(h, 0)[1], [0, 2])
    assert np.allclose(forward(0, h)[1], [1, 1])
    assert np.allclose(forward(h, h)[1], [-1, 1])
    assert np.allclose(forward(0, h, L1=2, L2=3)[1], [2, 3])
    for x, y in [(1, 1), (0.5, 1.2), (-0.8, 1.0), (1.0, -0.9)]:
        t1, t2 = inverse(x, y, L1=1.2, L2=0.7)
        assert np.allclose(forward(t1, t2, L1=1.2, L2=0.7)[1], [x, y])
    print("Passed!")

    elbow, hand = forward(np.pi / 6, np.pi / 8)
    pts = np.array([[0, 0], elbow, hand])
    plt.plot(pts[:, 0], pts[:, 1], "o-", linewidth=4)
    plt.axis("equal")
    plt.grid()
    plt.savefig("images/arm.png")
