"""Builds every part of the B1 head. Output: output/stl, output/3mf, output/assembly.step"""
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from build123d import *
from params import *

OUT = Path(__file__).parent / "output"

# ---------- helpers ----------
def planes_of(points):
    eq = ConvexHull(np.array(points, float)).equations
    _, i = np.unique(np.round(eq, 5) + 0.0, axis=0, return_index=True)   # merge coplanar triangles
    return eq[i]

def poly_solid(planes, inset=0.0):
    """Exact solid from outward plane equations, optionally offset inwards."""
    s = Pos(0, 0, 60) * Box(300, 300, 300)
    for a, b, c, d in planes:
        n = Vector(a, b, c)
        s = split(s, Plane(origin=n * -(d + inset), z_dir=n), keep=Keep.BOTTOM)
    return s

def box(x0, x1, y0, y1, z0, z1):
    return Pos((x0+x1)/2, (y0+y1)/2, (z0+z1)/2) * Box(abs(x1-x0), abs(y1-y0), abs(z1-z0))

def vcyl(x, y, z0, z1, d):
    return Pos(x, y, (z0+z1)/2) * Cylinder(d/2, z1-z0)

def ycyl(x, z, y0, y1, d):
    return Pos(x, (y0+y1)/2, z) * Rot(90, 0, 0) * Cylinder(d/2, y1-y0)

def prism_y(pts, y0, y1, grow=0.0):
    """Extrude an (x, z) polygon from y0 to y1."""
    f = make_face(Polyline(*[(x, z) for x, z in pts], close=True))
    if grow: f = offset(f, grow, kind=Kind.INTERSECTION)
    return Plane((0, y1, 0), x_dir=(1, 0, 0), z_dir=(0, -1, 0)) * extrude(f, y1-y0)

def prism_x(pts, x0, x1):
    """Extrude a (y, z) polygon from x0 to x1."""
    f = make_face(Polyline(*pts, close=True))
    return Plane((x0, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) * extrude(f, x1-x0)

def one(part, name):
    s = part.solids()
    assert len(s) == 1, f"{name}: expected one body, got {len(s)}"
    assert s[0].is_valid, f"{name}: invalid solid"
    return s[0]

S = -OPTIC_SIDE                                  # +1 = as designed, -1 = mirrored
mx = lambda pts: [(S*x, z) for x, z in pts]

# ---------- snaps ----------
# 2D profiles are (along, across). Pins print flat, so layers run along the prongs.
def prongs(slit_from=2.5):
    """One snap end, from 0 to PIN_L."""
    h, t, b, k = PIN_W/2, PIN_L, BUMP_AT, SNAP_BUMP
    up = [(0, h), (b, h), (b+1.3, h+k), (b+1.7, h+k), (t-.8, h-.4), (t, h-1.0)]
    f = make_face(Polyline(*up, *[(x, -y) for x, y in reversed(up)], close=True))
    slit = make_face(Polyline((slit_from, -1.2), (slit_from, 1.2), (t+1, 1.2), (t+1, -1.2), close=True))
    return f - slit - Pos(slit_from, 0) * Circle(1.2)

def socket(origin, along, across, start=0.0):
    """Cutter for one snap end; `start` = how much of the pin is used up before the mouth."""
    h, b, k = PIN_W/2+SNAP_GAP, BUMP_AT, SNAP_BUMP+.1
    up = [(start-.01, h), (b-.05, h), (b+1.3, h+k), (b+2.1, h+k), (b+3.8, h), (PIN_L+.5, h)]
    f = make_face(Polyline(*up, *[(x, -y) for x, y in reversed(up)], close=True))
    o = Vector(*origin) - Vector(*along)*start
    pl = Plane(o, x_dir=along, z_dir=Vector(*along).cross(Vector(*across)))
    return pl * extrude(f, PIN_T/2+SNAP_GAP, both=True)

def place(shape, origin, along, across):
    return Plane(origin, x_dir=along, z_dir=Vector(*along).cross(Vector(*across))) * shape

def flat(face, t=PIN_T): return extrude(face, t/2, both=True)

def make_pin():                                  # double ended
    f = prongs()
    return one(flat(f + mirror(f, Plane.YZ)), "pin")

RIVET_HEAD = 3.0
def make_rivet():                                # pushed down through the neck deck
    return one(flat(prongs() + Pos(-(RIVET_HEAD-.2)/2, 0) * Rectangle(RIVET_HEAD-.2, 11)), "rivet")

def make_foot():
    return one(flat(prongs() + Pos(-FOOT_H/2, 0) * Rectangle(FOOT_H, 16)), "foot")

X, Y, Z, DOWN = (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, -1)

# ---------- base ----------
REAR = BAY_REAR_Y + PORT_WALL
BAY_FRONT = BAY_REAR_Y - BAY_D - SLIDE_GAP
FRONT = BAY_FRONT - BASE_FRONT_WALL
NECK_Z, HEAD_Z = BASE_H, BASE_H + NECK_H

def outline(half, front, rear=REAR, c=9):
    return Polyline((-half, rear), (-half, front+c), (-half+c, front),
                    (half-c, front), (half, front+c), (half, rear), close=True)

def make_base():
    lo = make_face(outline(BASE_HALF_W+BASE_FLARE, FRONT-BASE_FLARE))
    hi = Pos(0, 0, BASE_H) * make_face(outline(BASE_HALF_W, FRONT))
    b = loft([lo, hi], ruled=True)
    b += box(-58, 58, REAR-1, REAR+CABLE_SHELF, 0, FLOOR)
    b -= box(-BAY_W/2, BAY_W/2, BAY_FRONT, BAY_REAR_Y, FLOOR, BASE_H+1)
    for s in (-1, 1):                            # rear hold-down tabs
        b += box(s*(BAY_W/2-TAB_IN), s*(BAY_W/2+1), BAY_REAR_Y-8, BAY_REAR_Y+.5, FLOOR+TAB_Z0, FLOOR+TAB_Z1)
    for _, x0, x1, z0, z1, r in PORTS:
        cut = extrude(RectangleRounded(x1-x0, z1-z0, r), 3, both=True)
        b -= Pos(BAY_W/2-(x0+x1)/2, BAY_REAR_Y+PORT_WALL/2, FLOOR+(z0+z1)/2) * Rot(90, 0, 0) * cut
    dx = BAY_W/2 - DC_X
    b -= ycyl(dx, FLOOR+DC_Z, BAY_REAR_Y-1, REAR+1, DC_HOLE)
    b -= ycyl(dx, FLOOR+DC_Z, REAR-DC_RECESS_DEPTH, REAR+1, DC_RECESS)
    for y in range(-28, 29, 8):                  # side exhaust
        for s in (-1, 1): b -= box(s*(BAY_W/2-1), s*80, y-2, y+2, FLOOR+11, BASE_H-7)
    for x in range(-40, 41, 8):                  # front exhaust
        b -= box(x-2, x+2, FRONT-10, BAY_FRONT+1, FLOOR+14, BASE_H-7)
    for x in range(-36, 37, 9):                  # floor intake
        b -= box(x-2, x+2, -32, 34, -1, FLOOR+1)
    for x in STOP_X:                             # board-stop snap holes
        b -= box(x-PIN_W/2-SNAP_GAP, x+PIN_W/2+SNAP_GAP, STOP_Y-8-FIT, STOP_Y+FIT, -1, FLOOR+1)
    for x in (-50, -34, -18, -2, 14, 30, 46):    # zip-tie slot pairs
        for d in (-3.5, 3.5): b -= box(x+d-1, x+d+1, REAR+8, REAR+12, -1, FLOOR+1)
    for x, y in BASE_PINS:                       # rivets from above, feet from below
        b -= socket((x, y, BASE_H), DOWN, Y, start=DECK_T-RIVET_HEAD)
        b -= socket((x, y, 0), Z, Y)
    return one(b, "base")

STOP_X, STOP_Y = (-30, 30), BAY_REAR_Y - BAY_D   # STOP_Y = face that touches the board

def make_stop():
    """Drops in behind the board; prongs snap through the floor. Drawn in x-z, prints flat."""
    f = make_face(Polyline((-45, FLOOR), (45, FLOOR), (45, FLOOR+12), (-45, FLOOR+12), close=True))
    h, k, root = PIN_W/2, SNAP_BUMP, FLOOR+9
    for x in STOP_X:
        for s in (-1, 1): f -= Pos(x+s*(h+.7), (FLOOR+root)/2-.5) * Rectangle(1.4, root-FLOOR+1)
        p = [(h, root+.5), (h, -.1), (h+k, -1.4), (h+k, -1.8), (h-.5, -4.6)]
        f += make_face(Polyline(*[(x+a, z) for a, z in p], *[(x-a, z) for a, z in reversed(p)], close=True))
        f -= Pos(x, (root-5)/2) * Rectangle(2.4, root+5) + Pos(x, root) * Circle(1.2)
    return one(Plane((0, STOP_Y, 0), x_dir=X, z_dir=(0, -1, 0)) * extrude(f, 8), "stop")

# ---------- neck ----------
def make_neck():
    top = make_face(outline(BASE_HALF_W-2, FRONT+2, REAR-2, 8.5))
    low = make_face(outline(BASE_HALF_W, FRONT))
    n = extrude(low, DECK_T-2) + Pos(0, 0, DECK_T-2) * loft([low, Pos(0, 0, 2)*top], ruled=True)
    w, (y0, y1) = NECK_HALF_W, NECK_Y
    ow, (oy0, oy1) = NECK_OPEN_HALF_W, NECK_OPEN_Y
    n += box(-w, w, y0, y1, NECK_H-4, NECK_H)
    for x, y in NECK_PINS: n += box(x-6.5, x+6.5, y-7, y+7, DECK_T-1, NECK_H)
    for y in np.arange(-9, 14, 5.5):             # side fins
        for s in (-1, 1): n += box(s*(ow+1), s*w, y-1, y+1, DECK_T-1, NECK_H)
    for x in np.arange(-27.5, 28, 5.5):          # front and rear fins
        n += box(x-1, x+1, y0, oy0, DECK_T-1, NECK_H) + box(x-1, x+1, oy1, y1, DECK_T-1, NECK_H)
    n -= box(-ow, ow, oy0, oy1, -1, NECK_H+1)
    for x, y in NECK_PINS: n -= socket((x, y, NECK_H), DOWN, Y)
    for x, y in BASE_PINS:
        w, t = PIN_W/2+SNAP_GAP, PIN_T/2+SNAP_GAP
        n -= box(x-t, x+t, y-w, y+w, -1, NECK_H)
        n -= box(x-t, x+t, y-5.5-FIT, y+5.5+FIT, DECK_T-RIVET_HEAD, NECK_H)
    return one(n, "neck")

# ---------- head ----------
DOVE = 2.5               # plate and ear flare inwards at 45 deg, trapped when the halves close
def dovetail(side, yy, zz, gap=0.0, depth=WALL):
    """Plug through the side wall, widening inwards. gap > 0 shrinks it."""
    def sec(x, g):
        w, h = yy[1]-yy[0]+2*g, zz[1]-zz[0]+2*g
        return Plane((side*x, sum(yy)/2, sum(zz)/2), x_dir=Y, z_dir=X) * make_face(Rectangle(w, h).wire())
    return loft([sec(60.01, -gap), sec(59.6, -gap)], ruled=True) + loft(
        [sec(59.6, -gap), sec(59.6-DOVE, DOVE-gap)], ruled=True) + (
        loft([sec(59.6-DOVE, DOVE-gap), sec(60-depth, DOVE-gap)], ruled=True) if depth > DOVE+.4 else Part())

CLIP_X, CLIP_Z, CLIP_Y = 45.0, 66.0, -41.0       # retainer bar catches: inner face, centre, groove
def ring(half, y): return [(s*x, y, z) for x, z in half for s in (-1, 1)]
HULL = planes_of(ring(MID, MID_Y[0]) + ring(MID, MID_Y[1]) + ring(FACE, FACE_Y) + ring(BACK, BACK_Y))

def make_head():
    outer, inner = poly_solid(HULL), poly_solid(HULL, WALL)
    h = outer - inner
    add = Part()
    for s in (-1, 1): add += box(s*33, s*43.5, FACE_Y, BACK_Y, 0, 20)   # neck pin rails
    for s in (-1, 1): add += box(s*CLIP_X, s*58, FACE_Y, CLIP_Y+5, CLIP_Z-8, CLIP_Z+8)
    for x, z in JOINT_PINS: add += ycyl(x, z, FACE_Y, BACK_Y, 13)
    h += add & outer
    ow, (oy0, oy1) = NECK_OPEN_HALF_W, NECK_OPEN_Y
    h -= box(-ow, ow, oy0, oy1, -1, WALL+6)
    for x, y in NECK_PINS: h -= socket((x, y, 0), Z, Y)
    for s in (-1, 1):                            # grooves for the retainer bar
        g = [(CLIP_X-1, CLIP_Y-2.2), (CLIP_X, CLIP_Y-1.4), (CLIP_X+.9, CLIP_Y), (CLIP_X+.9, CLIP_Y+.6), (CLIP_X, CLIP_Y+1.6), (CLIP_X-1, CLIP_Y+2.4)]
        h -= Pos(0, 0, CLIP_Z) * extrude(make_face(Polyline(*[(s*x, y) for x, y in g], close=True)), 5, both=True)
    # visor opening, jaw vents, rear vents
    h -= prism_y(mx(VISOR), FACE_Y-1, FACE_Y+WALL+.5)
    for z in (21, 26, 31): h -= box(-22, 22, FACE_Y-1, FACE_Y+WALL+1, z-1, z+1)
    for x in range(-24, 25, 8): h -= box(x-2, x+2, BACK_Y-WALL-1, BACK_Y+1, 40, 86)
    # side-plate window (plate side) and ear-bar window (optic side)
    h -= dovetail(S, PLATE_WIN_Y, PLATE_WIN_Z, depth=WALL+1)
    h -= dovetail(-S, EAR_WIN_Y, EAR_WIN_Z, depth=WALL+1)
    # shallow panel line
    skin = outer - poly_solid(HULL, .8)
    h -= skin & box(-70, 70, MID_Y[1]+1, MID_Y[1]+2.4, -5, 130)
    front = h & box(-80, 80, -80, 0, -10, 140)
    back = h & box(-80, 80, 0, 90, -10, 140)
    for x, z in JOINT_PINS:
        front -= socket((x, 0, z), (0, -1, 0), X)
        back -= socket((x, 0, z), Y, X)
    return one(front, "head_front"), one(back, "head_back")

def make_visor():
    back = FACE_Y + WALL
    v = prism_y(mx(VISOR), FACE_Y-VISOR_PROUD, back+.1, -FIT) + prism_y(mx(VISOR), back, back+FLANGE_T, FLANGE-.5)
    v -= ycyl(S*OPTIC_X, OPTIC_Z, FACE_Y-5, back+5, OPTIC_D+6+2*FIT)
    return one(v, "visor")

# Visor, bezel and optic all load from inside, each flange behind the last.
B0 = FACE_Y+WALL+FLANGE_T                        # back of the visor flange
FL = 1.6                                         # bezel and optic flange thickness
def make_bezel():
    x, z = S*OPTIC_X, OPTIC_Z
    b = ycyl(x, z, FACE_Y-VISOR_PROUD-1.2, B0+.1, OPTIC_D+6) + ycyl(x, z, B0, B0+FL, OPTIC_D+10)
    return one(b - ycyl(x, z, FACE_Y-9, B0+9, OPTIC_D+2*FIT), "bezel")

def make_optic():
    x, z, b = S*OPTIC_X, OPTIC_Z, B0+FL
    f = FACE_Y-VISOR_PROUD-.6
    o = ycyl(x, z, b, b+FL, OPTIC_D+5) + ycyl(x, z, f, b+.1, OPTIC_D)
    for i, d in enumerate((24, 18, 12)): o += ycyl(x, z, f-.8*(i+1), f+.1, d)   # stepped lens
    return one(o, "optic")

def make_retainer():
    """Spring bar behind the optic. Pinch the two end fingers to release. Drawn in x-y."""
    c, y1, e = B0+2*FL, B0+2*FL+6, CLIP_X-.2
    f = make_face(Polyline((-e, y1-2.5), (-e, c), (6, c), (6, B0), (38, B0), (38, c), (e, c), (e, y1-2.5), (39, y1), (-39, y1), close=True))
    for s in (-1, 1):
        p = [(e-1.8, c+1), (e, c+1), (e, CLIP_Y-1.4), (e+SNAP_BUMP, CLIP_Y), (e+SNAP_BUMP, CLIP_Y+.4), (e, CLIP_Y+2), (e, CLIP_Y+7), (e-1.8, CLIP_Y+7)]
        f += make_face(Polyline(*[(s*x, y) for x, y in p], close=True))
        f -= Pos(s*(e-1.8-1.2), c+2.5+10) * Rectangle(2.4, 20)
    r = Pos(0, 0, CLIP_Z) * extrude(f, 4, both=True)
    return one(r if S == 1 else mirror(r, Plane.YZ), "retainer")

def make_plate():
    (y0, y1), (z0, z1) = PLATE_WIN_Y, PLATE_WIN_Z
    a, b, c, d = y0-5, y1+5, z0-5, z1+5
    out = [(a, c+10), (a+10, c), (b, c), (b, d-10), (b-10, d), (a, d)]
    p = prism_x(out, 60, 63)
    p = chamfer(p.faces().sort_by(Axis.X)[-1].edges(), 1.0)
    p += dovetail(1, PLATE_WIN_Y, PLATE_WIN_Z, FIT)
    p -= box(50, 60, y0+2.5, y1-2.5, z0+2.5, z1-2.5)
    for z in np.arange(z0+5, z1-11, 7.0):        # slanted louvres
        p -= prism_x([(y0+4, z), (y1-4, z+5), (y1-4, z+8.5), (y0+4, z+3.5)], 50, 70)
    return one(p if S == 1 else mirror(p, Plane.YZ), "side_plate")

def make_ear():
    y = sum(EAR_WIN_Y)/2
    p = prism_x([(y-7, 42), (y-3, 36), (y+3, 36), (y+7, 42), (y+7, 88), (y+3, 94), (y-3, 94), (y-7, 88)], -66, -60)
    p = chamfer(p.faces().sort_by(Axis.X)[0].edges(), 2.0)
    p += dovetail(-1, EAR_WIN_Y, EAR_WIN_Z, FIT)
    return one(p if S == 1 else mirror(p, Plane.YZ), "ear_bar")

# ---------- assemble + export ----------
def build():
    front, back = make_head()
    base = make_base()
    up = Pos(0, 0, HEAD_Z)
    # name: (assembled part, colour, rotation that puts it print-side down)
    parts = {
        "base": (base, "silver", Rot()),
        "neck": (Pos(0, 0, NECK_Z) * make_neck(), "silver", Rot()),
        "board_stop": (make_stop(), "black", Rot(90, 0, 0)),
        "head_front": (up * front, "white", Rot(90, 0, 0)),
        "head_back": (up * back, "white", Rot(-90, 0, 0)),
        "visor": (up * make_visor(), "black", Rot(-90, 0, 0)),
        "optic_bezel": (up * make_bezel(), "silver", Rot(-90, 0, 0)),
        "optic": (up * make_optic(), "blue", Rot(-90, 0, 0)),
        "optic_retainer": (up * make_retainer(), "black", Rot()),
        "side_plate": (up * make_plate(), "silver", Rot(0, 90*S, 0)),
        "ear_bar": (up * make_ear(), "silver", Rot(0, -90*S, 0)),
    }
    # name: (part as printed, colour, [(origin, along, across), ...])
    snaps = {
        "pin": (make_pin(), "black", [((x, 0, z+HEAD_Z), Y, X) for x, z in JOINT_PINS]
                + [((x, y, HEAD_Z), Z, Y) for x, y in NECK_PINS]),
        "rivet": (make_rivet(), "black", [((x, y, NECK_Z+DECK_T-RIVET_HEAD), DOWN, Y) for x, y in BASE_PINS]),
        "foot": (make_foot(), "black", [((x, y, 0), Z, Y) for x, y in BASE_PINS]),
    }
    test = one(base & box(-90, 90, BAY_REAR_Y-9, 90, -1, 29), "fit_test")
    return parts, snaps, test

def assembled():
    """[(name, solid, colour)] for everything in its final position."""
    parts, snaps, _ = build()
    out = [(n, p, c) for n, (p, c, _) in parts.items()]
    for n, (p, c, at) in snaps.items():
        out += [(f"{n}_{i+1}", place(p, *a), c) for i, a in enumerate(at)]
    return out

def make_snap_test():
    """Socket block: print two, join them with one pin."""
    return one(box(-8, 8, -7, 7, 0, 20) - socket((0, 0, 20), DOWN, X), "snap_test")

def export(name, shape, rot):
    p = rot * shape
    c = p.bounding_box()
    p = Pos(-c.center().X, -c.center().Y, -c.min.Z) * p
    size = p.bounding_box().size
    assert max(size.X, size.Y, size.Z) <= BED, f"{name} too big: {size}"
    export_stl(p, str(OUT/"stl"/f"{name}.stl"), tolerance=.02, angular_tolerance=.2)
    m = Mesher(); m.add_shape(p, linear_deflection=.02, angular_deflection=.2); m.write(str(OUT/"3mf"/f"{name}.3mf"))
    print(f"{name:12s} {size.X:6.1f} x {size.Y:6.1f} x {size.Z:6.1f} mm  {p.volume/1000:6.1f} cm3")

if __name__ == "__main__":
    for d in ("stl", "3mf"): (OUT/d).mkdir(parents=True, exist_ok=True)
    for old in [*OUT.glob("stl/*"), *OUT.glob("3mf/*")]: old.unlink()
    parts, snaps, test = build()
    for n, (p, colour, rot) in parts.items(): export(f"{n}_{colour}", p, rot)
    for n, (p, colour, at) in snaps.items(): export(f"{n}_x{len(at)}_{colour}", p, Rot())
    export("fit_test", test, Rot())
    export("snap_test_x2", make_snap_test(), Rot())
    kids = []
    for n, p, colour in assembled():
        p.label = n; p.color = Color(colour); kids.append(p)
    export_step(Compound(children=kids, label="B1_head"), str(OUT/"assembly.step"))
