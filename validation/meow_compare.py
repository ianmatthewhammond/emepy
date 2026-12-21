"""Replay identical numeric mode arrays with EMEPy and compare power sweeps."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from emepy.network import star
from emepy.scattering import junction, traces


def error(a, b):
    return float(np.max(np.abs(a - b)))


def cascade(groups, lengths, interfaces, wl):
    for i, (group, length) in enumerate(zip(groups, lengths)):
        beta = np.array([m.neff for m in group]) * (2*np.pi/wl)
        d = np.diag(np.exp(1j*length*beta))
        zero = np.zeros_like(d)
        prop = np.block([[zero, d], [d, zero]])
        if i == 0:
            result = prop
        else:
            result = star(star(result, interfaces[i-1], len(groups[i-1])), prop, len(group))
    return result


def compare(path, source, output):
    data = dict(np.load(path, allow_pickle=False))
    groups = []
    methods = ("raw", "default", "admittance", "dual", "balanced", "projection", "projection_1e-3")
    interfaces = {key: [] for key in methods}
    diagnostics = []
    for i in range(data["lengths"].shape[1]):
        group = [SimpleNamespace(x=data[f"x{i}"], y=data[f"y{i}"], neff=neff,
                                 **{k:data[f"{k}{i}"][j] for k in ("Ex","Ey","Hx","Hy")})
                 for j, neff in enumerate(data[f"neff{i}"])]
        groups.append(group)
        e, h = traces(group)
        if i:
            left = groups[i-1]
            n = len(left)
            lr = last_e.T @ h / 2
            rl = e.T @ last_h / 2
            raw = data[f"raw{i}"]
            check = {
                "interface": i, "lr": error(lr, data[f"lr{i}"]), "rl": error(rl, data[f"rl{i}"]),
                "self_left": error(data[f"self{i-1}"], np.eye(n)),
                "self_right": error(data[f"self{i}"], np.eye(len(group))),
                "singular_values": np.linalg.svd(lr+rl.T, compute_uv=False).tolist(),
                "correction_norm": float(np.linalg.norm(raw-data[f"default{i}"])),
            }
            for method, blocks in interfaces.items():
                if method in ("raw", "default"):
                    s = data[f"{method}{i}"]
                else:
                    if method == "projection_1e-3":
                        s = junction(left, group, method="projection", projection_rcond=1e-3)
                    else:
                        s = junction(left, group, method=method)
                    check[method] = {
                        key: error(s[a,b], raw[a,b])
                        for key,a,b in [("Rll",slice(n),slice(n)), ("Trl",slice(n),slice(n,None)),
                                        ("Tlr",slice(n,None),slice(n)), ("Rrr",slice(n,None),slice(n,None))]
                    }
                blocks.append(s)
            diagnostics.append(check)
        last_e, last_h = e, h
    powers = {}
    cascades = {}
    failures = {}
    for method, blocks in interfaces.items():
        stack = []
        for j, row in enumerate(data["lengths"]):
            try:
                stack.append(cascade(groups, row, blocks, data["wavelength"]))
            except np.linalg.LinAlgError as exc:
                failures.setdefault(method, []).append({"index": j, "error": str(exc)})
                stack.append(np.full_like(data["raw"][j], np.nan))
        result = np.stack(stack)
        valid = np.isfinite(result).all(axis=(1,2))
        print(method, "failed rows", np.flatnonzero(~valid), flush=True)
        if not valid.any():
            cascades[method] = None
            continue
        if method in data:
            cascades[method] = error(result[valid], data[method][valid])
            np.testing.assert_allclose(result[valid], data[method][valid], rtol=0, atol=1e-8)
        else:
            cascades[method] = error(result[valid], data["raw"][valid])
        powers[method] = np.abs(result[:, 0, 1:])**2
    csv = source / f"src/tests/assets/tidy3d_{path.stem}_data.csv"
    reference = np.genfromtxt(csv, delimiter=",", names=True)
    lengths = data["lengths"][:,1] if len(groups)==3 else data["lengths"].sum(axis=1)
    np.testing.assert_allclose(lengths, reference["length"], atol=1e-12)
    outputs = [0, 2, 4] if path.stem=="taper" else [0]
    fig, axes = plt.subplots(len(outputs), 1, figsize=(8,3.8*len(outputs)), squeeze=False,
                             layout="constrained")
    summary = {}
    for k, mode in enumerate(outputs):
        ax = axes[k,0]
        ref = reference[f"coupling_0{mode}"]
        ax.plot(lengths, ref, "k:", label="Tidy3D", linewidth=2.5)
        summary[mode] = {}
        for method, curves in powers.items():
            diff = np.abs(curves[:,mode]-ref)
            j = np.nanargmax(diff)
            summary[mode][method] = dict(error=float(diff[j]), length=float(lengths[j]))
            if method in failures:
                ax.plot(lengths, curves[:,mode], "x", label=f"{method} (partial)")
            else:
                ax.plot(lengths, curves[:,mode], label=method, linewidth=1.1)
        ax.set(xlabel="Length (µm)", ylabel=f"Power |S[0, {1+mode}]|²", title=path.stem.replace("_"," "))
        ax.legend(ncol=4, fontsize=8)
    fig.savefig(output/f"meow_{path.stem}.png", dpi=140)
    plt.close(fig)
    report = dict(points=len(lengths), failed_cascades=failures, power=summary, complex_cascade_error=cascades, interfaces=diagnostics)
    (output/f"meow_{path.stem}.json").write_text(json.dumps(report, indent=2)+"\n")
    print(path.stem, summary, cascades)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path.cwd())
    args = parser.parse_args()
    for path in args.paths:
        compare(path, args.source, args.output)
