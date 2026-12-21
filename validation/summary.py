"""Plot the stored results and verify the numerical gate ledger."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
results = here/"results"


def records(name):
    return [json.loads(row) for row in (results/f"{name}.jsonl").read_text().splitlines()]


def main():
    rib = {r["label"]:r for r in records("ribs")}
    k = [2,3,4,5,6,8,10,12]
    stock = np.loadtxt(results/"stock.txt")
    old = [stock[(stock[:,0]==.1)&(stock[:,1]==j),2].item() for j in k]
    new = [rib[f"original_grid_0.1_{j}"] for j in k]
    np.testing.assert_allclose([old[1],old[4]], [191.18276,769.49028],rtol=1e-5)
    assert max(max(row["gain"], row["device_gain"]) for row in new) <= 1.001
    buffer = records("buffer")
    assert {r["k"] for r in buffer if r["total"]==16 and r["accepted"]} == set(k)
    assert all(r["measured"]<=1.001 for r in buffer if r["accepted"])
    t = rib["modern_0.2_2"]["through"]
    np.testing.assert_allclose(t, rib["S_lumerical_eme"]["through"], atol=.005, rtol=0)
    with open(results/"grating.csv") as f:
        rows=list(csv.DictReader(f))
    spectrum = [r for r in rows if r["test"]=="spectrum"]
    assert len(spectrum)==41 and max(float(r["error"]) for r in rows) < 1e-9
    blue, red, gold, ink = "#116E84", "#B13A36", "#BA7315", "#19314A"
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.titleweight":"bold","axes.titlecolor":ink,"text.color":ink,
                         "axes.labelcolor":ink,"axes.axisbelow":True})
    fig, axs=plt.subplots(2,2,figsize=(12,8.5),layout="constrained")
    ax=axs[0,0]
    ax.semilogy(k,old,"o-",color=red,label="Original junction")
    ax.semilogy(k,[r["max"] for r in new],"o-",color=blue,label="New junction")
    ax.set(title="Rib step · identical saved modes",xlabel="Modes per side",ylabel="Largest |Sᵢⱼ|",xticks=k)
    ax.legend(frameon=False)
    ax=axs[0,1]
    case=[r for r in buffer if r["k"]==4]
    for name,col in [("E",blue),("H",gold)]:
        ax.plot([r["total"] for r in case],[100*r[name] for r in case],"o-",color=col,label=name+" residual")
    ax.set(title="Four external modes · first input",xlabel="Total internal modes per side",
           ylabel="Relative tangential mismatch (%)",xticks=[4,12,16,20,24],ylim=(0,18))
    ax.legend(frameon=False)
    ax=axs[1,0]
    for label,col in [("T",blue),("R",gold)]:
        ax.plot([float(r["wl"]) for r in spectrum],[float(r[label]) for r in spectrum],color=col,lw=2,label=label)
    ax.set(title="50 periods · 96 nodes · one mode · default",xlabel="Wavelength (µm)",
           ylabel="Power fraction",ylim=(0,.1))
    ax.legend(frameon=False)
    ax=axs[1,1]
    for method,col in [("admittance",blue),("dual",gold)]:
        graph=[r for r in records("aligned") if r["wl"]==1.55]
        ax.plot([r["step_nm"] for r in graph],[r["powers"][method][0] for r in graph],"o-",color=col,label=method)
    ref=records("grating-meow")[1]["default"][0]
    ax.axhline(ref,linestyle="--",color=ink,label="MEOW · 96 nodes")
    ax.set(title="Aligned silicon edges · 1.55 µm · one mode",xlabel="Core grid spacing (nm)",ylabel="Transmitted power fraction",ylim=(-.035,.82))
    ax.invert_xaxis()
    ax.legend(frameon=False,loc="center")
    for ax in axs.flat:
        ax.grid(axis="y",alpha=.22)
        ax.title.set_fontsize(12)
    fig.savefig(results/"checks.png",dpi=155)
    summary={}
    for name,size in [("evanescent_coupler",100),("mmi",100),("taper",45)]:
        data=json.loads((here/f"meow_{name}.json").read_text())
        assert data["points"]==size
        for m in ("raw","default"):
            assert data["complex_cascade_error"][m] < 1e-8
        summary[name]={m:max(channel[m]["error"] for channel in data["power"].values())
                       for m in ("admittance","dual","balanced")}
    print("Rib amplitude errors", np.abs(np.array(t)-rib["S_lumerical_eme"]["through"]))
    print("Worst reference power errors",json.dumps(summary,indent=2))
    for name,values in summary.items():
        for method,value in values.items():
            print(name, method, "PASS" if value <= .01 else "FAIL")
    for param in ("mesh","box","basis"):
        worst=max(abs(np.diff([float(r["T"]) for r in rows if r["test"]==param and float(r["wl"])==wl]))[-2:].max()
                  for wl in (1.5,1.55,1.6))
        print("Grating",param,"PASS" if worst<=.005 else "FAIL",worst)


if __name__=="__main__":
    main()
