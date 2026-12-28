"""Renders the step pictures for assembly_guide/ in the black/white/red/blue scheme."""
import numpy as np, matplotlib.pyplot as plt
from render import *
COL = dict(white=(.93,.93,.95), black=(.27,.28,.32), red=(.85,.12,.12), blue=(.10,.40,1.0), green=(.20,.55,.35), steel=(.62,.65,.70))
SWAP = {"base": "black", "neck": "black", "optic_bezel": "white", "side_plate": "red", "ear_bar": "red"}
OUTD = Path(__file__).parent/"assembly_guide"
A = {n: (mesh(p), COL[SWAP.get(n, c)]) for n, p, c in assembled()}
def put(n, p, c): A[n] = (mesh(p), COL[c])
# simplified stand-in for the Jetson
yb = BAY_REAR_Y
put("jet_pcb", box(-51.2, 51.2, yb-90.5, yb, FLOOR+4.8, FLOOR+6.8), "green")
put("jet_sink", box(-32, 38, yb-80, yb-22, FLOOR+9, FLOOR+35), "steel")
for i, (_, x0, x1, z0, z1, _r) in enumerate(PORTS):
    put(f"jet_p{i}", box(BAY_W/2-x1+.6, BAY_W/2-x0-.6, yb-17, yb-.2, FLOOR+6.8, FLOOR+z1-.6), "steel")
put("jet_dc", box(BAY_W/2-12.5, BAY_W/2-3.2, yb-13, yb-.2, FLOOR+6.8, FLOOR+18), "steel")
JET = [n for n in A if n.startswith("jet")]
HEAD = ["head_front", "head_back", "visor", "optic_bezel", "optic", "optic_retainer", "side_plate", "ear_bar"] + [f"pin_{i}" for i in (1, 2, 3, 4)]
NP = [f"pin_{i}" for i in (5, 6, 7, 8)]; RV = [f"rivet_{i}" for i in (1, 2, 3, 4)]; FT = [f"foot_{i}" for i in (1, 2, 3, 4)]

def scene(file, items, az, el, arrows=(), labels=(), W=1200, H=900, pad=1.16):
    """items: {name: offset}. arrows: (from, to). labels: (text, point, (dx, dy) in px)."""
    T = [A[n][0] + np.array(o, float) for n, o in items.items()]
    C = [np.tile(A[n][1], (len(A[n][0]), 1)) for n in items]
    P = np.concatenate(T)
    a, e = np.radians([az, el])
    f = np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])
    r = np.array([-np.sin(a), np.cos(a), 0]); u = np.cross(f, r)
    q = P.reshape(-1, 3); x, y = q@r, q@u
    ctr = r*(x.min()+x.max())/2 + u*(y.min()+y.max())/2
    span = pad*max(np.ptp(y), np.ptp(x)*H/W)
    img, zb = raster(P, np.concatenate(C), az, el, W, H, span, ctr, depth=True)
    z = np.maximum(zb, -2000); ed = np.zeros((H, W), bool)
    for ax in (0, 1):
        ed |= np.abs(np.roll(z, 1, ax)+np.roll(z, -1, ax)-2*z) > 1.0
    img[ed] = img[ed]*.25
    def pr(p): d = np.array(p, float)-ctr; return d@r*H/span+W/2, H/2-d@u*H/span
    fig = plt.figure(figsize=(W/100, H/100), dpi=100); ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img); ax.axis("off"); ax.set_xlim(0, W); ax.set_ylim(H, 0)
    for p0, p1 in arrows:
        ax.annotate("", pr(p1), pr(p0), arrowprops=dict(arrowstyle="-|>,head_width=.55,head_length=.9", lw=5, color="#e8730c", shrinkA=0, shrinkB=0))
    for t, p, (dx, dy) in labels:
        px, py = pr(p)
        tx, ty = np.clip(px+dx, 150, W-150), np.clip(py+dy, 50, H-50)
        ax.annotate(t, (px, py), (tx, ty), fontsize=19, ha="center", va="center", color="#15181d",
            bbox=dict(boxstyle="round,pad=.35", fc="white", ec="#15181d", lw=1.3), arrowprops=dict(arrowstyle="-", lw=1.6, color="#15181d"))
    fig.savefig(OUTD/file, dpi=100); plt.close(fig); print(file)

O = (0, 0, 0)
def at(names, off=O): return {n: off for n in names}
h = HEAD_Z; ox, oz = S*OPTIC_X, OPTIC_Z+h
if __name__ == "__main__":
    OUTD.mkdir(exist_ok=True)
    # 1: optic stack, seen from behind
    scene("step1.png", {"head_front": O, "visor": (0, 55, 0), "optic_bezel": (0, 95, 0), "optic": (0, 130, 0)}, 40, 22,
        [((ox, 95, oz+38), (ox, 20, oz+38))],
        [("Front half\n(seen from behind)", (-50, 0, h+95), (40, -150)), ("Visor", (S*36, -5, h+62), (-20, 190)), ("Ring", (ox, 36, oz-18), (40, 150)), ("Optic", (ox, 74, oz-15), (60, 130))])
    # 2: spring bar
    scene("step2.png", {"head_front": O, "visor": O, "optic_bezel": O, "optic": O, "optic_retainer": (0, 75, 0)}, 62, 20,
        [((0, 18, h+66), (0, -28, h+66))],
        [("Spring bar, fingers\npointing at you", (44.8*S, 40, h+66), (-130, 190)), ("Catch", (S*47, -38, h+66), (-190, -160)), ("Catch", (-S*47, -38, h+66), (150, -190))])
    # 3: plate + ear + pins
    scene("step3.png", {"head_front": O, "visor": O, "optic_bezel": O, "optic": O, "optic_retainer": O, "side_plate": (0, 50, 0), "ear_bar": (0, 38, 0), **at(HEAD[8:], (0, 62, 0))}, 48, 24,
        [((S*62, 24, h+65), (S*62, 2, h+65)), ((-46, 40, h+22), (-46, 18, h+22)), ((44, 40, h+104), (44, 18, h+104))],
        [("Side plate", (S*62, 70, h+50), (-30, 200)), ("Ear bar", (-S*64, 40, h+85), (120, -110)), ("4 pins", (44, 72, h+104), (-60, -110))])
    # 4: close head
    scene("step4.png", {**at(HEAD), "head_back": (0, 70, 0)}, -22, 18,
        [((0, 62, h+140), (0, 18, h+140))],
        [("Back half", (40, 120, h+104), (60, -110)), ("Front half", (30, -50, h+104), (-60, -130)), ("Plate sits in\nboth openings", (63, 10, h+45), (-10, 260))])
    # 5: neck to head (drawn upright)
    scene("step5.png", {**at(HEAD, (0, 0, 70)), **at(NP, (0, 0, 28)), "neck": O}, -42, 14,
        [((38, -29, h+40), (38, -29, h+5))],
        [("Cut corners face\nthe front", (56, -56, BASE_H+4), (-330, 40)), ("4 pins", (38, 24, h+32), (230, 0))])
    # 6: feet, from below
    scene("step6.png", {"base": O, **at(FT, (0, 0, -42))}, -40, -28,
        [((56, -38, -20), (56, -38, -2)), ((56, 38, -20), (56, 38, -2)), ((-56, -38, -20), (-56, -38, -2))],
        [("Underside of base", (0, -10, 0), (0, -190)), ("Foot", (56, -38, -45), (130, 60))], pad=1.25)
    # 7: board in
    scene("step7.png", {"base": O, **at(JET, (0, -9.5, 62))}, -50, 34,
        [((-20, -62, 92), (-20, -62, 50)), ((62, -30, 62), (62, 12, 62))],
        [("Jetson (simplified)\nfan up, ports to the back", (38, 0, 98), (190, -110)), ("1 Lower", (-20, -62, 70), (-150, 0)), ("2 Slide back", (62, -8, 62), (170, 60))])
    # 8: stop
    scene("step8.png", {"base": O, **at(JET), "board_stop": (0, 0, 55)}, -62, 42,
        [((0, STOP_Y-8, 58), (0, STOP_Y-8, 24))],
        [("Board stop,\nprongs down", (-40, STOP_Y-6, 68), (-180, -70)), ("Port wall", (20, REAR, BASE_H), (180, -90))])
    # 9: head on base + rivets
    scene("step9.png", {"base": O, "board_stop": O, **at(JET), **at(FT), **at(HEAD+NP+["neck"], (0, 0, 60)), **at(RV, (0, 0, 92))}, -45, 18,
        [((0, -60, 98), (0, -60, 50)), ((56, -38, 128), (56, -38, 113))],
        [("Rivets push down\nthrough the neck plate", (56, -38, 138), (-300, 10)), ("Rivet", (56, 38, 141), (150, -20))])
    # 10: rear, done
    scene("step10.png", at(["base", "neck", "board_stop"]+JET+FT+RV), 90, 14, [],
        [("DC power", (BAY_W/2-DC_X, REAR, FLOOR+DC_Z), (-60, 250)), ("DisplayPort", (BAY_W/2-24.5, REAR, FLOOR+10), (-40, -290)), ("USB-A x4", (BAY_W/2-53, REAR, FLOOR+15), (0, 265)),
         ("Ethernet", (BAY_W/2-79, REAR, FLOOR+14), (10, -300)), ("USB-C", (BAY_W/2-93, REAR, FLOOR+8), (60, 215))], H=700, pad=1.7)
    scene("done.png", at([n for n in A if n not in JET]), -55, 12, W=1100, H=1200, pad=1.06)
    # service
    scene("service.png", {"base": O, "board_stop": O, **at(JET), **at(FT), **at(HEAD+NP+["neck"]+RV, (0, 0, 60))}, -45, 18,
        [((62, 0, 112), (62, 0, 150)), ((-62, 0, 112), (-62, 0, 150)), ((62, 0, 40), (62, 0, 8))],
        [("Pull up on the neck", (62, 20, 106), (170, 70)), ("Hold the base down", (64, 30, 20), (150, 90))])
    # parts
    scene("exploded.png", {"base": O, "board_stop": (0, 0, 60), "neck": (0, 0, 55), **at(FT, (0, 0, -35)), **at(RV, (0, 0, 62)), **at(NP, (0, 0, 82)), **at(HEAD[8:], (0, 0, 150)),
        "head_front": (0, -60, 150), "head_back": (0, 60, 150), "visor": (0, -110, 150), "optic_bezel": (0, -135, 150), "optic": (0, -165, 150), "optic_retainer": (0, -25, 150), "side_plate": (60*S, 0, 150), "ear_bar": (-60*S, 0, 150)}, -35, 16, W=1200, H=1300, pad=1.06)
