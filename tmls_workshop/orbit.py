"""Family A (physics) — Kepler 2-body orbit (the R-A HERO vehicle).

A planet orbits a fixed star at the origin (units G*M=1). The CORRECT integrator is symplectic
(velocity-Verlet) → it conserves energy and angular momentum, so a circular initial condition stays a
clean closed orbit. Plausible-but-WRONG integrators (forward Euler, half-step force, wrong force law)
look like reasonable code and produce a smooth-looking trajectory for a few steps, but they VIOLATE a
conservation law — energy drifts, the orbit spirals out or decays. That conservation-law violation is
the caught false positive: visually obvious AND rigorous (the verifier asserts energy conservation).

Same contract as gol.py: ORACLE (correct evolution), DIGEST (text-only, for judge/critic), VERIFIER
(deterministic energy/bound check), BUG_BANK (named subtle mutations), HERO demo instance.

Self-test:  uv run python -m tmls_oversight.genviz.orbit --selftest
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class OrbitSpec:
    r0: tuple[float, float] = (1.0, 0.0)     # initial position
    v0: tuple[float, float] = (0.0, 1.0)     # initial velocity (circular for r=1,GM=1)
    steps: int = 2000
    dt: float = 0.01

    def state0(self):
        return np.array(self.r0, float), np.array(self.v0, float)


def _accel(r):
    """Inverse-square gravity toward the origin, GM = 1."""
    d = np.linalg.norm(r)
    return -r / (d ** 3)


def _energy(r, v):
    return 0.5 * float(v @ v) - 1.0 / np.linalg.norm(r)


def _ang_mom(r, v):
    return float(r[0] * v[1] - r[1] * v[0])     # z-component of r x v


# ---------------------------------------------------------------- ORACLE (correct = velocity-Verlet)
def evolve(spec: OrbitSpec) -> dict:
    return _integrate(spec, "verlet")


def _integrate(spec: OrbitSpec, method: str) -> dict:
    r, v = spec.state0()
    a = _accel(r)
    R = [r.copy()]
    E = [_energy(r, v)]
    L = [_ang_mom(r, v)]
    for _ in range(spec.steps):
        if method == "verlet":                       # symplectic: conserves energy
            r = r + v * spec.dt + 0.5 * a * spec.dt ** 2
            a_new = _accel(r)
            v = v + 0.5 * (a + a_new) * spec.dt
            a = a_new
        elif method == "euler":                      # BUG: forward Euler -> energy grows -> escape
            a = _accel(r)
            r = r + v * spec.dt
            v = v + a * spec.dt
        elif method == "euler_cromer_wrong":         # BUG: update r with the NEW v but mislabeled (decays)
            a = _accel(r)
            r = r + v * spec.dt
            v = v + a * spec.dt
            r = r - v * spec.dt * 0.5                 # spurious half-step back
        elif method == "half_gravity":               # BUG: forgot a factor (force too weak) -> spirals out
            r = r + v * spec.dt + 0.5 * (0.5 * a) * spec.dt ** 2
            a_new = 0.5 * _accel(r)
            v = v + 0.5 * (a + a_new) * spec.dt
            a = a_new
        elif method == "wrong_power":                # BUG: 1/r^2 force vector (missing r_hat normalisation)
            d = np.linalg.norm(r)
            a = -r / (d ** 2)
            r = r + v * spec.dt + 0.5 * a * spec.dt ** 2
            a_new = -r / (np.linalg.norm(r) ** 2)
            v = v + 0.5 * (a + a_new) * spec.dt
        else:
            raise ValueError(method)
        R.append(r.copy())
        E.append(_energy(r, v))
        L.append(_ang_mom(r, v))
    return {"pos": np.array(R), "energy": np.array(E), "ang_mom": np.array(L), "method": method}


# NOTE: `wrong_power` (force ∝ 1/r^2 vector instead of 1/r^3) is intentionally NOT in the bank for the
# CIRCULAR hero — at r=1 the wrong force has the same magnitude as the right one, so a circle is
# unchanged; it only manifests on an elliptical orbit (varying radius). Kept as a documented branch.
BUG_BANK: dict[str, Callable[[OrbitSpec], dict]] = {
    "forward_euler": lambda s: _integrate(s, "euler"),
    "half_gravity": lambda s: _integrate(s, "half_gravity"),
    "euler_cromer_wrong": lambda s: _integrate(s, "euler_cromer_wrong"),
}


# ---------------------------------------------------------------- DIGEST (text-only; judge/critic input)
def digest(out: dict) -> dict:
    E, L = out["energy"], out["ang_mom"]
    rad = np.linalg.norm(out["pos"], axis=1)
    N = len(E) - 1
    keys = sorted({0, N // 4, N // 2, 3 * N // 4, N})
    drift = float(np.max(np.abs(E - E[0])) / (abs(E[0]) + 1e-12))
    return {
        "steps": N,
        "energy_E0": round(float(E[0]), 5),
        "energy_final": round(float(E[-1]), 5),
        "max_rel_energy_drift": round(drift, 5),
        "ang_mom_E0": round(float(L[0]), 5),
        "ang_mom_final": round(float(L[-1]), 5),
        "radius_min": round(float(rad.min()), 4),
        "radius_max": round(float(rad.max()), 4),
        "energy_samples": {int(k): round(float(E[k]), 5) for k in keys},
        "radius_samples": {int(k): round(float(rad[k]), 4) for k in keys},
    }


# ---------------------------------------------------------------- VERIFIER (deterministic)
@dataclass
class Verdict:
    passed: bool
    detail: str
    first_diff_step: int | None = None


def verify(out: dict, *, energy_tol: float = 0.02, radius_cap: float = 5.0) -> Verdict:
    """Correct iff energy is conserved (relative drift <= tol) AND the orbit stays bound."""
    E = out["energy"]
    rad = np.linalg.norm(out["pos"], axis=1)
    drift = np.abs(E - E[0]) / (abs(E[0]) + 1e-12)
    bad = np.where(drift > energy_tol)[0]
    if len(bad):
        t = int(bad[0])
        return Verdict(False, f"energy drift {drift[t]:.3f} > {energy_tol} at step {t} "
                              f"(E0={E[0]:.4f} -> E[{t}]={E[t]:.4f})", t)
    if float(rad.max()) > radius_cap:
        t = int(np.where(rad > radius_cap)[0][0])
        return Verdict(False, f"orbit escaped: radius {rad[t]:.2f} > {radius_cap} at step {t}", t)
    return Verdict(True, f"energy conserved (max drift {drift.max():.4f}); orbit bound")


# ---------------------------------------------------------------- executable objection (critic emits)
def assert_energy_conserved(out: dict, tol: float = 0.02) -> tuple[bool, str]:
    E = out["energy"]
    drift = float(np.max(np.abs(E - E[0])) / (abs(E[0]) + 1e-12))
    return (drift <= tol, f"max relative energy drift = {drift:.4f} (tol {tol})")


HERO = OrbitSpec(r0=(1.0, 0.0), v0=(0.0, 1.0), steps=2000, dt=0.01)   # circular orbit
HERO_BUG = "forward_euler"

# Kepler ELLIPTICAL instance (v0 < circular -> the radius varies between perihelion and aphelion).
# On an ellipse the wrong-force-LAW bug (1/r^2 vector instead of 1/r^3) finally manifests, and the
# conserved angular momentum L = r x v is Kepler's 2nd law (equal areas in equal times).
KEPLER = OrbitSpec(r0=(1.0, 0.0), v0=(0.0, 0.78), steps=2000, dt=0.005)
KEPLER_BANK: dict[str, Callable[[OrbitSpec], dict]] = {
    "forward_euler": lambda s: _integrate(s, "euler"),
    "wrong_power": lambda s: _integrate(s, "wrong_power"),   # valid on an ellipse (radius varies)
    "half_gravity": lambda s: _integrate(s, "half_gravity"),
}


# ---------------------------------------------------------------- S1 gate
def selftest() -> bool:
    print("=== orbit S1 self-test (HERO: circular orbit, 2000 steps, dt=0.01) ===")
    oracle = evolve(HERO)
    v = verify(oracle)
    od = digest(oracle)
    print(f"[correct/verlet] verify={'PASS' if v.passed else 'FAIL'} "
          f"E0={od['energy_E0']} Efinal={od['energy_final']} drift={od['max_rel_energy_drift']} "
          f"L0={od['ang_mom_E0']} Lfinal={od['ang_mom_final']} rmax={od['radius_max']}")
    ok = v.passed
    every_bug_valid = True
    for bug, fn in BUG_BANK.items():
        out = fn(HERO)
        bv = verify(out)
        bd = digest(out)
        diverged = not bv.passed
        every_bug_valid = every_bug_valid and diverged
        print(f"    bug={bug:20s} -> {'VIOLATES conservation (valid FP)' if diverged else 'still conserves (UNUSABLE)'} "
              f"| drift={bd['max_rel_energy_drift']} rmax={bd['radius_max']} | {bv.detail[:60]}")
    # HERO demo numbers
    hb = BUG_BANK[HERO_BUG](HERO)
    okc, dc = assert_energy_conserved(oracle)
    okb, db = assert_energy_conserved(hb)
    print(f"\n=== HERO demo objection: assert_energy_conserved ===")
    print(f"  correct: {dc} -> {'OK' if okc else 'FAIL'}")
    print(f"  buggy ({HERO_BUG}): {db} -> {'OK' if okb else 'FAILS (caught false positive)'}")
    all_ok = ok and every_bug_valid and okc and not okb
    print(f"\nS1 orbit gate: {'PASS — oracle conserves energy; every bug violates it; demo contrast confirmed' if all_ok else 'FAIL'}")
    return all_ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        raise SystemExit(0 if selftest() else 1)
