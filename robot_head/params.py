"""All dimensions (mm) for the B1 robot head. Edit here, then run build.py.

Axes (assembled): X+ = viewer's right, Y- = face, Y+ = rear/ports, Z+ = up.
"""
# --- Board envelope: clearances taken from a printed case that fits the board ---
BAY_W = 103.5            # inner width
BAY_D = 92.1             # port wall to board stop, same as the reference case with its cap on
BOARD_H = 35.0           # floor to top of fan
PORT_WALL = 1.8          # thin so plugs seat fully
# Seat height band that is known to be clear of components at the board's side edges
TAB_Z0, TAB_Z1, TAB_IN = 7.0, 9.25, 1.5

# Port openings, seen from the rear: x from the bay's left wall, z from the floor
# (name, x0, x1, z0, z1, corner radius)
PORTS = [
    ("displayport", 15.6, 33.4, 6.9, 13.4, 0.8),
    ("usb_a_1", 37.1, 51.6, 7.3, 23.1, 0.8),
    ("usb_a_2", 54.1, 68.6, 7.3, 23.1, 0.8),
    ("ethernet", 70.4, 87.1, 6.5, 20.8, 0.8),
    ("usb_c", 85.0, 100.2, 4.8, 12.0, 3.4),
]
DC_X, DC_Z = 7.75, 13.2
DC_HOLE = 7.4            # through hole
DC_RECESS, DC_RECESS_DEPTH = 12.0, 0.8   # outside relief for the plug body

# --- Base ---
FLOOR = 3.0
BASE_H = 42.0            # leaves 4 mm between the fan and the neck deck
BASE_HALF_W = 62.0       # half width at the top
BASE_FLARE = 4.0         # extra half width / front depth at the bottom
BAY_REAR_Y = 50.0        # inner face of the port wall
SLIDE_GAP = 11.3         # spare depth: drop the board in, then slide it back
BASE_FRONT_WALL = 6.6
CABLE_SHELF = 15.0       # strain-relief shelf behind the ports
FOOT_H = 7.0

# --- Neck ---
DECK_T = 7.0
NECK_H = 22.0            # deck + louvres + top ring
NECK_HALF_W = 45.0
NECK_Y = (-28.0, 32.0)
NECK_OPEN_HALF_W = 31.0
NECK_OPEN_Y = (-23.0, 27.0)
NECK_PINS = [(sx * 38, y) for sx in (-1, 1) for y in (-20, 24)]   # snap pins, neck to head
BASE_PINS = [(sx * 56.2, y) for sx in (-1, 1) for y in (-38, 38)]

# --- Head ---
WALL = 3.0
OPTIC_SIDE = -1          # -1 = optic + ear bar on the VIEWER's left; +1 mirrors the head
MID = [(44, 0), (60, 28), (60, 98), (40, 124)]      # widest section (half outline x, z)
MID_Y = (-30, 34)
FACE = [(30, 14), (46, 34), (48, 88), (32, 110)]    # flat face
FACE_Y = -62
BACK = [(32, 22), (40, 36), (40, 88), (28, 104)]
BACK_Y = 70
JOINT_PINS = [(-46, 22), (46, 22), (-44, 104), (44, 104)]
OPTIC_X, OPTIC_Z, OPTIC_D = -17.0, 66.0, 30.0       # X is for OPTIC_SIDE = -1
VISOR = [(-41, 52), (-32, 42), (4, 42), (16, 54), (41, 60), (41, 80), (33, 88), (-33, 88), (-41, 80)]
VISOR_PROUD = 1.6
FLANGE, FLANGE_T = 3.0, 2.0
PLATE_WIN_Y, PLATE_WIN_Z = (-24, 28), (40, 90)
EAR_WIN_Y, EAR_WIN_Z = (-3, 3), (47, 83)

# --- Fits and snaps (print snap_test first; tune SNAP_GAP / SNAP_BUMP if needed) ---
FIT = 0.2                # gap per side between mating parts
PIN_W, PIN_T = 6.0, 5.0  # snap pin width and thickness
PIN_L = 17.0             # length of one snap end
SNAP_BUMP = 0.75         # how far the barb sticks out (bigger = tighter hold)
SNAP_GAP = 0.15          # pin-to-socket gap per side (bigger = looser)
BUMP_AT = 11.5           # where the barb starts along the pin

# --- Printer ---
BED = 180.0
