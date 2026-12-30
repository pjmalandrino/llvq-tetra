"""the closed texts must raise; a mutant that opens them must be caught"""
import harness as H, numpy as np
def refused(f):
    try: f(); return False
    except H.Closed: return True
def suite(m): return dict(test=refused(lambda: m.ids("test")), confirm=refused(lambda: m.lot("CONFIRM")), unknown=refused(lambda: m.lot("EVAL")))
r = suite(H); print("refusals", r); assert all(r.values())
L = {k: H.lot(k) for k in ("FIT", "SELECT", "CHECK", "DEV", "PILOT")}; print({k: v.shape for k, v in L.items()})
g = H._grid(H.ids("validation")); assert len(g) == 128; first = {r[:1024].astype(np.int64).tobytes() for r in g}; assert not any(w.tobytes() in first for w in L["PILOT"]); conf = {r[1024:].astype(np.int64).tobytes() for r in g[64:]}; assert not any(w.tobytes() in conf for v in L.values() for w in v); print("PILOT holds no first half and no confirmation window")
al = [w.tobytes() for v in L.values() for w in v]; assert len(set(al)) == len(al); print("the five lots are disjoint")
keep = H.Closed; src = open("harness.py").read(); mut = src.replace('if name == "CONFIRM": raise Closed("the confirmation lot is closed in this mission")', 'if name == "CONFIRM": return _grid(ids("validation"))[np.arange(64, 128)][:, 1024:]').replace('if split not in ("train", "validation"): raise', 'if split not in ("train", "validation", "test"): raise'); assert mut != src
import types, os; mm = types.ModuleType("mm"); exec(compile(mut, "mm", "exec"), mm.__dict__); mm.np = type("N", (), dict(load=staticmethod(lambda p: np.load(p) if "test" not in str(p) else np.zeros(4096)), random=np.random, arange=staticmethod(np.arange), int64=np.int64, array=staticmethod(np.array))); H2 = mm
def refused2(f):
    try: f(); return False
    except mm.Closed: return True
r2 = dict(test=refused2(lambda: mm.ids("test")), confirm=refused2(lambda: mm.lot("CONFIRM"))); print("mutant refusals", r2); assert not any(r2.values()); print("GATE lots PASS: the mutant that opens both texts is caught")
