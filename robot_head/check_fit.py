"""Checks: nothing collides, board and plug space stay clear, and every snap really holds."""
from itertools import combinations
from build import *

def overlap(a, b):
    i = a & b
    return sum(s.volume for s in i.solids()) if i else 0

P = {n: p for n, p, _ in assembled()}
space = dict(P)
# Assumed board: 103 x 90.5 x 35, resting on the floor against the port wall
space["BOARD"] = box(-51.5, 51.5, BAY_REAR_Y-90.5, BAY_REAR_Y, FLOOR+9.3, FLOOR+BOARD_H)
# Space for plugs and cables: 60 mm straight back from the ports
space["PLUGS"] = box(-51, 51, REAR+.01, REAR+60, FLOOR+1, FLOOR+25)
bad = 0
for (a, pa), (b, pb) in combinations(space.items(), 2):
    v = overlap(pa, pb)
    if v > .05: bad += 1; print(f"COLLISION {a} / {b}: {v:.2f} mm3")
print("collisions:", bad)

# Pull each part 1 mm the way it would come off: it must hit what holds it.
def holds(part, by, d):
    global bad
    v = overlap(Pos(*d) * P[part], P[by]); ok = v > .3; bad += not ok
    print(f"{'holds' if ok else 'LOOSE'}  {part} <- {by}  ({v:.1f} mm3)")
for i in range(1, 5):
    holds(f"pin_{i}", "head_front", (0, 1, 0)); holds(f"pin_{i}", "head_back", (0, -1, 0))
    holds(f"pin_{i+4}", "head_front" if i % 2 else "head_back", (0, 0, -1)); holds(f"pin_{i+4}", "neck", (0, 0, 1))
    holds(f"rivet_{i}", "base", (0, 0, 1)); holds("neck", f"rivet_{i}", (0, 0, 1)); holds(f"foot_{i}", "base", (0, 0, -1))
holds("board_stop", "base", (0, 0, 1)); holds("optic_retainer", "head_front", (0, 1, 0))
for a, b in (("optic", "optic_retainer"), ("bezel", "optic"), ("visor", "optic_retainer")):
    holds({"bezel": "optic_bezel"}.get(a, a), b, (0, 1, 0))
for n, s in (("side_plate", S), ("ear_bar", -S)):
    for h in ("head_front", "head_back"): holds(n, h, (s, 0, 0))
raise SystemExit(bad > 0)
