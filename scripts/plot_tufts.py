#!/usr/bin/env python3
"""Render the tufts found by `trx-shape tufts` as a sagittal figure.

usage: plot_tufts.py bundle.trx|.tck labels.csv tufts.json centroid.(json|trx) out.png [title]
Needs numpy, matplotlib (and nibabel for .tck).
"""
import csv, json, sys, zipfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def load_streamlines(path):
    if path.endswith(".tck") or path.endswith(".tck.gz"):
        import nibabel as nib
        return [np.asarray(s) for s in nib.streamlines.load(path).streamlines]
    z = zipfile.ZipFile(path)
    names = z.namelist()
    pos_name = [n for n in names if n.startswith("positions")][0]
    dt = {"float16": np.float16, "float32": np.float32, "float64": np.float64}[pos_name.split(".")[-1]]
    pos = np.frombuffer(z.read(pos_name), dtype=dt).reshape(-1, 3).astype(np.float32)
    off_name = [n for n in names if n.startswith("offsets")][0]
    off = np.frombuffer(z.read(off_name), dtype=np.uint64 if "uint64" in off_name else np.uint32).astype(np.int64)
    if off[-1] != len(pos):
        off = np.append(off, len(pos))
    return [pos[off[i]:off[i + 1]] for i in range(len(off) - 1)]


def load_centroid(path):
    if path.endswith(".json"):
        return np.asarray(json.load(open(path))["nodes"], dtype=np.float32)
    return load_streamlines(path)[0]


def main():
    bundle, labels_csv, tufts_json, centroid_path, out = sys.argv[1:6]
    title = sys.argv[6] if len(sys.argv) > 6 else bundle
    sls = load_streamlines(bundle)
    rows = list(csv.DictReader(open(labels_csv)))
    start_lbl = np.array([int(r["start_tuft"]) for r in rows])
    end_lbl = np.array([int(r["end_tuft"]) for r in rows])
    rep = json.load(open(tufts_json))
    cen = load_centroid(centroid_path)
    rng = np.random.default_rng(0)
    draw = rng.choice(len(sls), size=min(len(sls), 2500), replace=False)
    cmap = plt.get_cmap("tab20")

    def nearest_nodes(s):
        d = ((s[:, None, :] - cen[None, :, :]) ** 2).sum(-1)
        return d.argmin(1)

    branch = {end: {t["cluster"]: (t["branch_node"], t["separates"]) for t in rep[end]["tufts"]}
              for end in ("start", "end")}

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    for ax, (end, lbl) in zip(axes[:2], [("start", start_lbl), ("end", end_lbl)]):
        for i in draw:
            s = sls[i]
            ax.plot(s[:, 1], s[:, 2], color=(0.75, 0.75, 0.75), lw=0.3, alpha=0.3)
            if lbl[i] < 0:
                continue
            bn, sep = branch[end][lbl[i]]
            if not sep:
                continue
            k = nearest_nodes(s)
            mask = k <= bn if end == "start" else k >= bn
            seg = s[mask]
            if len(seg) >= 2:
                ax.plot(seg[:, 1], seg[:, 2], color=cmap(lbl[i] % 20), lw=0.4, alpha=0.5)
        ax.plot(cen[:, 1], cen[:, 2], "k-", lw=2)
        ax.plot(cen[::10, 1], cen[::10, 2], "ko", ms=3)
        ax.annotate("0", cen[0, 1:], fontsize=9, weight="bold")
        ax.annotate(str(len(cen) - 1), cen[-1, 1:], fontsize=9, weight="bold")
        handles = []
        for t in rep[end]["tufts"]:
            c = cmap(t["cluster"] % 20)
            ec = t["endpoint_centroid"]
            ax.plot(ec[1], ec[2], "*", color=c, ms=16, mec="k", mew=0.8)
            bn = cen[t["branch_node"]]
            ax.plot(bn[1], bn[2], "s", color=c, ms=9, mec="k", mew=0.8)
            handles.append(Line2D([], [], color=c, lw=4,
                                  label=f"tuft {t['cluster']}: {100*t['fraction']:.0f}%, branch node {t['branch_node']}"
                                        + ("" if t["separates"] else " (trunk)")))
        ax.legend(handles=handles, fontsize=8, loc="lower left")
        ax.set_title(f"{end} end: {rep[end]['n_tufts']} tufts — segments beyond the branch node coloured\n(★ endpoint centroid, ■ branch node, grey = trunk)")
        ax.set_xlabel("y (mm)"); ax.set_ylabel("z (mm)"); ax.set_aspect("equal")

    ax = axes[2]
    for end, lbl, marker in [("start", start_lbl, "o"), ("end", end_lbl, "^")]:
        pts = []
        for i, s in enumerate(sls):
            # which endpoint belongs to this end: nearer in index to node 0 / node N-1
            d0 = np.linalg.norm(s[0] - cen[0]) + np.linalg.norm(s[-1] - cen[-1])
            d1 = np.linalg.norm(s[-1] - cen[0]) + np.linalg.norm(s[0] - cen[-1])
            p = (s[0] if end == "start" else s[-1]) if d0 <= d1 else (s[-1] if end == "start" else s[0])
            pts.append(p)
        pts = np.asarray(pts)
        cols = [cmap(l % 20) if l >= 0 else (0.8, 0.8, 0.8, 1) for l in lbl]
        ax.scatter(pts[:, 1], pts[:, 2], c=cols, s=2, marker=marker, alpha=0.5, linewidths=0)
    ax.plot(cen[:, 1], cen[:, 2], "k-", lw=1.5)
    ax.set_title("endpoints coloured by tuft (○ start end, △ far end)")
    ax.set_xlabel("y (mm)"); ax.set_ylabel("z (mm)"); ax.set_aspect("equal")
    fig.suptitle(f"{title}\nscale {rep['scale_mm']} mm, density threshold {rep['density_threshold']}, "
                 f"min fraction {rep['min_fraction']}, branch threshold {rep['branch_threshold_mm']} mm", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main()
