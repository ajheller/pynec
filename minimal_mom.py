#!/usr/bin/env python3
# Minimal Method of Moments (MoM) implementation for a half-wave dipole antenna
#  Aaron J. Heller -- 17-Dec-2025

import numpy as np
from scipy.constants import c, mu_0, epsilon_0


c0 = 299792458.0
mu0 = 4e-7 * np.pi
eps0 = 1 / (mu0 * c0**2)
eta0 = np.sqrt(mu0 / eps0)  # ≈ 377 ohms


def make_dipole(length, radius, nseg):
    z = np.linspace(-length / 2, length / 2, nseg + 1)
    centers = 0.5 * (z[:-1] + z[1:])
    dl = length / nseg
    r = np.zeros((nseg, 3))
    r[:, 2] = centers
    return r, dl, radius


def greens_function(R, k):
    return np.exp(-1j * k * R) / (4 * np.pi * R)


def self_impedance(dl, a, k):
    real = (eta0 / (2 * np.pi)) * (np.log(2 * dl / a) - 1)
    imag = eta0 * k * dl / (4 * np.pi)
    return real + 1j * imag


def scalar_potential_term(rm, rn, dl, k):
    Rv = rm - rn
    R = np.linalg.norm(Rv)
    if R == 0:
        return 0.0
    z = Rv[2]
    G = np.exp(-1j * k * R) / (4 * np.pi * R)
    return -(eta0 / (1j * k)) * (z * z / (R * R)) * G * dl


# two-point Gauss-Legendre quadrature
gauss_pts = np.array([-0.577350269, 0.577350269])
gauss_wts = np.array([1.0, 1.0])


# piece-wise sinusodial (PWS) basis and derivative
def pws(z, zn, dl, k):
    return np.sin(k * (dl / 2 - abs(z - zn)))


def dpws(z, zn, dl, k):
    return -k * np.sign(z - zn) * np.cos(k * (dl / 2 - abs(z - zn)))


def mutual_impedance_pws(rm, rn, dl, k):
    Z = 0.0 + 0.0j
    for i, wi in zip(gauss_pts, gauss_wts):
        zi = rm[2] + i * dl / 2
        fi = pws(zi, rm[2], dl, k)
        dfi = dpws(zi, rm[2], dl, k)

        for j, wj in zip(gauss_pts, gauss_wts):
            zj = rn[2] + j * dl / 2
            fj = pws(zj, rn[2], dl, k)
            dfj = dpws(zj, rn[2], dl, k)

            Ri = np.array([0, 0, zi])
            Rj = np.array([0, 0, zj])
            R = np.linalg.norm(Ri - Rj)

            G = np.exp(-1j * k * R) / (4 * np.pi * R)
            Z += (k * k * fi * fj - dfi * dfj) * G * wi * wj

    return 1j * eta0 * Z * (dl / 2) ** 2


# def mutual_impedance(rm, rn, dl, k):
#     R = np.linalg.norm(rm - rn)
#     G = np.exp(-1j * k * R) / (4 * np.pi * R)

#     ZA = 1j * eta0 * k * dl * G
#     Zphi = scalar_potential_term(rm, rn, dl, k)

#     return ZA + Zphi


# def mutual_impedance(rm, rn, dl, k):
#     R = np.linalg.norm(rm - rn)
#     G = greens_function(R, k)
#     return 1j * eta0 * k * dl * G


def impedance_matrix(r, dl, a, freq):
    k = 2 * np.pi * freq / c0
    N = len(r)
    Z = np.zeros((N, N), dtype=complex)

    for m in range(N):
        for n in range(N):
            if m == n:
                Z[m, n] = self_impedance(dl, a, k)
            else:
                Z[m, n] = mutual_impedance_pws(r[m], r[n], dl, k)
    return Z


def excitation_vector(N, feed_seg, voltage=1.0):
    V = np.zeros(N, dtype=complex)
    V[feed_seg] = voltage
    return V


def solve_currents(Z, V):
    return np.linalg.solve(Z, V)


if __name__ == "__main__":
    # half-wave dipole test
    freq = 7.1e6  # 40 meters
    lam = c0 / freq

    length = 0.48 * lam
    radius = 1e-3
    nseg = 101

    r, dl, a = make_dipole(length, radius, nseg)
    print(f"{r=}\n {dl=}\n {a=}")

    Z = impedance_matrix(r, dl, a, freq)
    print(f"{Z=}")

    feed = nseg // 2
    V = excitation_vector(nseg, feed)
    I = solve_currents(Z, V)

    Zin = 1 / I[feed]
    print(f"{Zin=}")
