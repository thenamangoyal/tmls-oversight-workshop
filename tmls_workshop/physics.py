"""Unified 'vehicle' interface for the workshop 🎮 knob — pick a vehicle + a bug, get the correct vs
buggy invariant trace + whether the executable check CATCHES the bug. Pure numpy (gol + orbit), no openai.
"""
from __future__ import annotations
import numpy as np
from . import gol, orbit

VEHICLES = {
    "game_of_life": {"invariant": "population (exact B3/S23 rule)", "bugs": list(gol.BUG_BANK.keys())},
    "kepler_orbit": {"invariant": "energy + a bound orbit", "bugs": list(orbit.BUG_BANK.keys())},
}


def _drift(out):
    E = out["energy"]; return float(np.max(np.abs((E - E[0]) / abs(E[0]))))


def run_vehicle(name: str, bug: str):
    """Return the correct-vs-buggy invariant trace + the executable-check verdict (caught?)."""
    if name == "game_of_life":
        oc = gol.evolve(gol.HERO); ob = gol.BUG_BANK[bug](gol.HERO)
        cp = [int(f.sum()) for f in oc]; bp = [int(f.sum()) for f in ob]
        step = min(gol.HERO.steps, 60)
        return {"vehicle": name, "bug": bug, "invariant": VEHICLES[name]["invariant"],
                "correct": cp, "buggy": bp, "check": f"assert population[{step}] == {cp[step]}",
                "got": bp[step], "caught": cp[step] != bp[step]}
    if name == "kepler_orbit":
        oc = orbit.evolve(orbit.HERO); ob = orbit.BUG_BANK[bug](orbit.HERO)
        tol = 0.02; cd, bd = _drift(oc), _drift(ob)
        return {"vehicle": name, "bug": bug, "invariant": VEHICLES[name]["invariant"],
                "correct_energy": oc["energy"], "buggy_energy": ob["energy"],
                "check": f"assert max|dE/E0| <= {tol}", "correct_drift": cd, "buggy_drift": bd,
                "caught": bd > tol}
    raise ValueError(name)
