# initial experiments to port NEC to Python and make it ameanable to
# automatic differentiation via jax
# Aaron J. Heller -- 17-Dec-2025

"""nec_core.py: Core classes and functions for NEC in Python."""


import numpy as np


class Wire:
    """A simple wire segment defined by two endpoints, radius, and number of segments."""

    def __init__(self, p1, p2, radius, nseg):
        self.p1 = np.array(p1)
        self.p2 = np.array(p2)
        self.radius = radius
        self.nseg = nseg

    def segment(self):
        return segment_wire(self)


# Each segment has:
#  Center position
#  Length Δl
#  Unit tangent vector


def segment_wire(wire):
    dz = (wire.p2 - wire.p1) / wire.nseg
    centers = []
    for i in range(wire.nseg):
        p = wire.p1 + (i + 0.5) * dz
        centers.append(p)
    return np.array(centers), dz


def mutual_impedance(rm, rn, dl, k):
    R = np.linalg.norm(rm - rn)
    G = np.exp(-1j * k * R) / (4 * np.pi * R)
    return 1j * k * 120 * np.pi * dl * G


def self_impedance(dl, a, k):
    return (120 / 2) * (np.log(2 * dl / a) - 1) + 1j * 120 * np.pi * dl * k / (
        2 * np.pi
    )
    



# testing
I = np.zeros(Nseg, dtype=complex)

Z = np.zeros((N, N), dtype=complex)

for m in range(N):
    for n in range(N):
        if m == n:
            Z[m, n] = self_impedance(dl, radius, k)
        else:
            Z[m, n] = mutual_impedance(r[m], r[n], dl, k)

V = np.zeros(N, dtype=complex)
V[s] = 1.0  # 1 volt delta gap

