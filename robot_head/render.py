"""Renders the assembled head to previews/ (simple z-buffered raster, no GPU)."""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from build import *
RGB = dict(white=(.93,.93,.95), black=(.10,.10,.12), silver=(.60,.63,.68), blue=(.05,.35,1.0))

def mesh(p):
    v, t = p.tessellate(.1, .2)
    return np.array([tuple(i) for i in v])[np.array(t)]

def raster(tris, cols, az, el, W=800, H=900, span=235, ctr=(0, 0, 90), depth=False):
    a, e = np.radians([az, el])
    f = np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])   # towards camera
    r = np.array([-np.sin(a), np.cos(a), 0]); u = np.cross(f, r)
    n = np.cross(tris[:,1]-tris[:,0], tris[:,2]-tris[:,0]); n /= np.linalg.norm(n, axis=1)[:,None]+1e-12
    L = f + .5*u - .55*r; L /= np.linalg.norm(L); h = L+f; h /= np.linalg.norm(h)
    sh = .30 + .65*np.clip(n@L, 0, 1); sp = .25*np.clip(n@h, 0, 1)**20
    c = np.clip(cols*sh[:,None] + sp[:,None], 0, 1)
    q = tris - ctr; s = H/span
    X, Y, Z = q@r*s+W/2, H/2-q@u*s, q@f
    img = np.ones((H, W, 3)); zb = np.full((H, W), -1e9)
    for i in np.where(n@f > 0)[0]:
        x, y, z = X[i], Y[i], Z[i]
        x0, x1 = max(int(x.min()), 0), min(int(x.max())+2, W); y0, y1 = max(int(y.min()), 0), min(int(y.max())+2, H)
        if x0 >= x1 or y0 >= y1: continue
        gx, gy = np.meshgrid(np.arange(x0, x1)+.5, np.arange(y0, y1)+.5)
        d = (y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2])
        if abs(d) < 1e-9: continue
        l0 = ((y[1]-y[2])*(gx-x[2])+(x[2]-x[1])*(gy-y[2]))/d; l1 = ((y[2]-y[0])*(gx-x[2])+(x[0]-x[2])*(gy-y[2]))/d
        l2 = 1-l0-l1; zz = l0*z[0]+l1*z[1]+l2*z[2]
        m = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6) & (zz > zb[y0:y1, x0:x1])
        zb[y0:y1, x0:x1][m] = zz[m]; img[y0:y1, x0:x1][m] = c[i]
    return (img, zb) if depth else img

if __name__ == "__main__":
    T, C = [], []
    for _, p, c in assembled():
        t = mesh(p); T.append(t); C.append(np.tile(RGB[c], (len(t), 1)))
    T, C = np.concatenate(T), np.concatenate(C)
    fig, ax = plt.subplots(2, 2, figsize=(16, 18))
    for a, (az, el, t) in zip(ax.ravel(), [(-90, 4, "Front"), (-50, 15, "Viewer's right: vented plate"), (-135, 12, "Viewer's left: ear bar"), (65, 18, "Rear: ports")]):
        a.imshow(raster(T, C, az, el)); a.set_title(t, fontsize=16); a.axis("off")
    plt.tight_layout(); plt.savefig(Path(__file__).parent/"previews"/"b1_head.png", dpi=70)

    # exploded view
    def shift(n):
        b, i = n.split("_")[0], int(n[-1]) if n[-1].isdigit() else 0
        if b == "foot": return (0, 0, -35)
        if b == "rivet": return (0, 0, 62)
        if b == "pin": return (0, 0, 150) if i <= 4 else (0, 0, 82)
        return {"base": (0, 0, 0), "board_stop": (0, 0, 60), "neck": (0, 0, 55), "head_front": (0, -60, 150), "head_back": (0, 60, 150),
                "visor": (0, -110, 150), "optic_bezel": (0, -135, 150), "optic": (0, -165, 150), "optic_retainer": (0, -25, 150),
                "side_plate": (60*S, 0, 150), "ear_bar": (-60*S, 0, 150)}[n]
    T, C = [], []
    for n, p, c in assembled():
        t = mesh(p) + np.array(shift(n)); T.append(t); C.append(np.tile(RGB[c], (len(t), 1)))
    img = raster(np.concatenate(T), np.concatenate(C), -35, 16, 1200, 1300, 420, (0, -25, 145))
    plt.imsave(Path(__file__).parent/"previews"/"b1_exploded.png", img)
