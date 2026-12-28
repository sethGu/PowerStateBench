"""Original 50 Hz steady-state solvers, bound to isolated per-call topologies."""

import numpy as np


def side(z):
    return int(z >= 3)


def pairs(z, across):
    return [k for k in range(6) if k != z and (side(k) != side(z)) == bool(across)]


eye = np.eye(3)
zero = np.ones((3, 3)) / 3
pn = eye - zero
a = np.exp(2j * np.pi / 3)
sym = np.array([[1, 1, 1], [1, a, a * a], [1, a * a, a]]) / 3


class Neutral:
    def __init__(self, r, isolated):
        self.r = r
        self.isolated = isolated

    def __getattr__(self, v):
        return getattr(self.r, v)

    def uniform(self, *args, **kw):
        v = self.r.uniform(*args, **kw)
        return 0.0 if self.isolated and args in [(0.89, 1.11), (0.00115, 0.0024)] else v


def apply(state, sites, res, verify=False):
    sol, A, Y, inj, _ = state
    U = np.eye(6)[:, sites]
    mat = np.diag(res)
    F = sol[-6:]
    f = np.linalg.solve(U.T @ F[:, 1:] @ U + mat, U.T @ F[:, 0])
    J = U @ f
    d = sol[:, 0] - sol[:, 1:] @ J
    assert np.max(abs(U.T @ d[-6:] - mat @ f)) < 0.0001
    if verify:
        Ym = Y.copy()
        Ym[-6:, -6:] += (U / np.asarray(res)) @ U.T
        direct = np.linalg.solve(Ym, inj)
        assert np.max(abs(direct - d)) < 1.0e-4
    return A[..., 0] - A[..., 1:] @ J, f


def bind4(cfg):
    tree, lines, loads, zones, meter, V, capother = cfg

    def part(r, z):
        l = np.array([lines[v]["length"] for v in zones[z]])
        # uniform along the total circuit length within the assigned area
        return int(r.choice(zones[z], p=l / l.sum())), r.uniform(0.005, 0.995)

    D = np.array([[1, -1, 0], [0, 1, -1], [-1, 0, 1.0]])

    def world(r, z, zz, sites=None):
        if sites is None:
            c1, t1 = part(r, z)
            c2, t2 = part(r, zz)
        else:
            c1, t1, c2, t2 = sites
        assert c1 != c2
        taps = {c1: (1010, t1), c2: (1020, t2)}
        nodes = list(tree) + [1010, 1020]
        idx = {v: slice(i * 3, i * 3 + 3) for i, v in enumerate(nodes)}
        Y = np.zeros((3 * len(nodes),) * 2, complex)
        H = np.zeros((len(meter), 2, 3, len(Y)), complex)
        mult = r.uniform(0.5, 1.35)
        for v, y in loads.items():
            mag = mult * r.uniform(0.5, 1.5) * r.uniform(0.73, 1.27, 3)
            Y[idx[v], idx[v]] += y * (D.T * mag) @ D / 3
        scale = r.uniform(0.87, 1.16)
        coil = r.uniform(0.89, 1.11)
        g = r.uniform(0.00115, 0.0024)
        ext = capother * r.uniform(0.85, 1.15)
        B = ext
        for v, e in lines.items():
            R = e["r"] * scale * r.uniform(0.95, 1.05)
            R0 = e["r0"] * scale * r.uniform(0.90, 1.10)
            X = e["x"] * r.uniform(0.97, 1.03)
            X0 = e["x0"] * r.uniform(0.92, 1.08)
            ys = pn / complex(R, X) + zero / complex(R0, X0)
            B0 = e["b0ch"] * r.uniform(0.96, 1.04)
            B += B0
            sh = 1j * (pn * e["bch"] + zero * B0)
            start = tree[v]
            seg = [(start, v, 1.0)]
            if v in taps:
                t, f = taps[v]
                seg = [(start, t, f), (t, v, 1 - f)]
            for x, y, l in seg:
                k, h = idx[x], idx[y]
                s = ys / l
                pi = sh / 2
                # preserve the original line pi-end charging exactly, independent of both taps
                Y[k, k] += s + (pi if x == start else 0)
                Y[h, h] += s + (pi if y == v else 0)
                Y[k, h] -= s
                Y[h, k] -= s
                if (x, v) in meter:
                    m = meter.index((x, v))
                    H[m, 0, :, k] = eye
                    H[m, 1, :, k] = s + pi
                    H[m, 1, :, h] = -s
        # Petersen coil current = (G - j*3*B*k)*V0. Other feeders lumped at the source.
        ys = pn / (
            complex(r.uniform(0.06, 0.22), r.uniform(0.55, 1.05))
            if V < 9000
            else complex(r.uniform(0.025, 0.12), r.uniform(1.95, 2.25))
        )
        Y[:3, :3] += ys + zero * (g / 3 - 1j * coil * B) + eye * (1j * ext)
        src = (
            V
            * r.uniform(0.955, 1.045)
            * np.exp(1j * r.uniform(-np.pi, np.pi))
            * np.array([1, a * a, a])
        )
        inj = np.zeros(len(Y), complex)
        inj[:3] = ys @ (src * (1 + r.normal(0, 0.002, 3) + 1j * r.normal(0, 0.001, 3)))
        rhs = np.zeros((len(Y), 7), complex)
        rhs[:, 0] = inj
        rhs[-6:, 1:] = np.eye(6)
        sol = np.linalg.solve(Y, rhs)
        A = H @ sol
        return sol, A, Y, inj, (c1, t1, c2, t2, mult, coil, g, scale)

    def observe(state, p, q, r1, r2, mode, verify=False):
        sol, A, Y, inj, _ = state
        j = [p, q + (3 if mode == 3 else 0)]
        U = np.eye(6)[:, j]
        R = np.array([r1, r2])
        if mode == 0:
            U = U[:, :1]
            R = R[:1]
        if mode == 1:
            U = U[:, :1] - U[:, 1:]
            R = np.array([r1 + r2])
        F = sol[-6:]
        f = np.linalg.solve(U.T @ F[:, 1:] @ U + np.diag(R), U.T @ F[:, 0])
        J = U @ f
        base = A[..., 0]
        fault = base - A[..., 1:] @ J
        err = 0
        if verify:
            Ym = Y.copy()
            Ym[-6:, -6:] += (U / R) @ U.T
            direct = np.linalg.solve(Ym, inj)
            pred = sol[:, 0] - sol[:, 1:] @ J
            err = max(
                abs(direct - pred).max(),
                abs(Ym @ pred - inj).max(),
                abs(U.T @ direct[-6:] - R * f).max(),
            )
            assert err < 1.0e-4, err
        return np.stack((base, fault)), abs(f[0]), abs(J.sum()), err

    return world, observe


def bind5(cfg):
    tree, lines, loads, zones, meter, V, capother = cfg

    def part(r, z):
        l = np.array([lines[v]["length"] for v in zones[z]])
        # uniform along the total circuit length within the assigned area
        return int(r.choice(zones[z], p=l / l.sum())), r.uniform(0.005, 0.995)

    D = np.array([[1, -1, 0], [0, 1, -1], [-1, 0, 1.0]])

    def world(r, z, zz, sites=None):
        if sites is None:
            c1, t1 = part(r, z)
            c2, t2 = part(r, zz)
        else:
            c1, t1, c2, t2 = sites
        assert c1 != c2 or t1 != t2
        taps = {c1: (1010, t1), c2: (1020, t2)}
        nodes = list(tree) + [1010, 1020]
        idx = {v: slice(i * 3, i * 3 + 3) for i, v in enumerate(nodes)}
        Y = np.zeros((3 * len(nodes),) * 2, complex)
        H = np.zeros((len(meter), 2, 3, len(Y)), complex)
        mult = r.uniform(0.5, 1.35)
        for v, y in loads.items():
            mag = mult * r.uniform(0.5, 1.5) * r.uniform(0.73, 1.27, 3)
            Y[idx[v], idx[v]] += y * (D.T * mag) @ D / 3
        scale = r.uniform(0.87, 1.16)
        coil = r.uniform(0.89, 1.11)
        g = r.uniform(0.00115, 0.0024)
        ext = capother * r.uniform(0.85, 1.15)
        B = ext
        for v, e in lines.items():
            R = e["r"] * scale * r.uniform(0.95, 1.05)
            R0 = e["r0"] * scale * r.uniform(0.90, 1.10)
            X = e["x"] * r.uniform(0.97, 1.03)
            X0 = e["x0"] * r.uniform(0.92, 1.08)
            ys = pn / complex(R, X) + zero / complex(R0, X0)
            B0 = e["b0ch"] * r.uniform(0.96, 1.04)
            B += B0
            sh = 1j * (pn * e["bch"] + zero * B0)
            start = tree[v]
            seg = [(start, v, 1.0)]
            if v in taps:
                t, f = taps[v]
                seg = [(start, t, f), (t, v, 1 - f)]
            if v == c1 == c2:
                (lo, t), (hi, u) = sorted([(t1, 1010), (t2, 1020)])
                seg = [(start, t, lo), (t, u, hi - lo), (u, v, 1 - hi)]
            for x, y, l in seg:
                k, h = idx[x], idx[y]
                s = ys / l
                pi = sh / 2
                # preserve the original line pi-end charging exactly, independent of both taps
                Y[k, k] += s + (pi if x == start else 0)
                Y[h, h] += s + (pi if y == v else 0)
                Y[k, h] -= s
                Y[h, k] -= s
                if (x, v) in meter:
                    m = meter.index((x, v))
                    H[m, 0, :, k] = eye
                    H[m, 1, :, k] = s + pi
                    H[m, 1, :, h] = -s
        # Petersen coil current = (G - j*3*B*k)*V0. Other feeders lumped at the source.
        ys = pn / (
            complex(r.uniform(0.06, 0.22), r.uniform(0.55, 1.05))
            if V < 9000
            else complex(r.uniform(0.025, 0.12), r.uniform(1.95, 2.25))
        )
        Y[:3, :3] += ys + zero * (g / 3 - 1j * coil * B) + eye * (1j * ext)
        src = (
            V
            * r.uniform(0.955, 1.045)
            * np.exp(1j * r.uniform(-np.pi, np.pi))
            * np.array([1, a * a, a])
        )
        inj = np.zeros(len(Y), complex)
        inj[:3] = ys @ (src * (1 + r.normal(0, 0.002, 3) + 1j * r.normal(0, 0.001, 3)))
        rhs = np.zeros((len(Y), 7), complex)
        rhs[:, 0] = inj
        rhs[-6:, 1:] = np.eye(6)
        sol = np.linalg.solve(Y, rhs)
        A = H @ sol
        return sol, A, Y, inj, (c1, t1, c2, t2, mult, coil, g, scale)

    def observe(state, p, q, r1, r2, mode, verify=False):
        sol, A, Y, inj, _ = state
        j = [p, q + (3 if mode == 3 else 0)]
        U = np.eye(6)[:, j]
        R = np.array([r1, r2])
        if mode == 0:
            U = U[:, :1]
            R = R[:1]
        if mode == 1:
            U = U[:, :1] - U[:, 1:]
            R = np.array([r1 + r2])
        F = sol[-6:]
        f = np.linalg.solve(U.T @ F[:, 1:] @ U + np.diag(R), U.T @ F[:, 0])
        J = U @ f
        base = A[..., 0]
        fault = base - A[..., 1:] @ J
        err = 0
        if verify:
            Ym = Y.copy()
            Ym[-6:, -6:] += (U / R) @ U.T
            direct = np.linalg.solve(Ym, inj)
            pred = sol[:, 0] - sol[:, 1:] @ J
            err = max(
                abs(direct - pred).max(),
                abs(Ym @ pred - inj).max(),
                abs(U.T @ direct[-6:] - R * f).max(),
            )
            assert err < 1.0e-4, err
        return np.stack((base, fault)), abs(f[0]), abs(J.sum()), err

    return world, observe
