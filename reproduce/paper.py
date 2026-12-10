"""Recompute the numerical figures and the operating points from independent cohorts."""
import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bb56_hcnot_statistics import benchmark
from prechecks import results as precheck_results
from bb_statistics import row
from boundary import analyze
from curve_data import (ROOT, BB, HALF, OPS, bb_curves, boundary_rows, gross_rows,
                        hg_curves, metadata, save_table, table)
from gross_sweep import summarize
from plots import INK, tradeoff, boundary, gross_scan

sys.path.insert(0, str(ROOT / "src"))
from pesc import gross8


def bb_endpoints():
    final = []
    for modeldir in sorted((ROOT/"circuits/bb").iterdir()):
        audit = metadata(modeldir/"audit.json")
        model = modeldir.name
        staged = model.startswith("q11")
        ref = table(BB/("q11final_results.csv" if staged else "final_results.csv"))
        records = {r["policy"]:r for r in ref if r["model"] == model}
        data = np.array([np.loadtxt(BB/f"cohorts/{model}/{i:02}.txt") for i in range(12)]) / 2**26
        herald = np.array([np.loadtxt(BB/f"sources/1_{i}.txt",max_rows=1)[0] for i in range(12)])
        for label, original in records.items():
            accepted, control = data[:,0].copy(), data[:,7].copy()
            if label.startswith("soft"):
                bins = int(label[4:])+1
                accepted += data[:,16:16+bins].sum(axis=1)
                control += data[:,22:22+bins].sum(axis=1)
            result = row(accepted,control,herald,audit,1)
            v,ci = result["values"], result["intervals"]
            for key in ("mean_ppm","joint_ppm","worst_ppm","control_ppm","accept","conditional","herald_all","active_qubit_ticks_per_T"):
                np.testing.assert_allclose([v[key], *ci[key]], [float(original[key+s]) for s in ("","_lo95","_hi95")],rtol=2e-12)
            if label == "hard" or (label == "soft2" and audit["n"] == 56):
                final.append(dict(host=f'[[{audit["n"]},{audit["k"]},{8 if staged else 6}]]',policy=label,
                    source_ready=v["herald_all"],conditional_accept=v["conditional"],batch_accept=v["accept"],
                    mean_infidelity=v["mean_ppm"]*1e-6,lo95=ci["mean_ppm"][0]*1e-6,hi95=ci["mean_ppm"][1]*1e-6,
                    control=v["control_ppm"]*1e-6,worst=v["worst_ppm"]*1e-6,joint=v["joint_ppm"]*1e-6,
                    active_qubit_ticks_per_T=v["active_qubit_ticks_per_T"]))
    return final


def half_endpoints(curve):
    result=[]
    test=metadata(HALF/"boundary_comparison/plan.json")["evaluation"]
    for index, endpoint in [(0, curve[-1]), (1, curve[0])]:
        masses=[]
        for i in test:
            p=OPS/"p1000"/f"{i:02}.out"
            n,h,ref,_,pref,_=np.loadtxt(p,max_rows=1)
            a,j,*delta=np.loadtxt(p,skiprows=1)[index]
            masses.append(h**4*pref/n*np.r_[a,j,a*ref+np.array(delta)])
        a,j,*lanes=np.mean(masses,axis=0)
        np.testing.assert_allclose(np.mean(lanes)/a,endpoint["mean_infidelity"],rtol=1e-11)
        result.append(dict(host=endpoint["host"],policy=endpoint["policy"],source_ready=endpoint["source_ready"],
            conditional_accept=1-endpoint["conditional_discard"],batch_accept=endpoint["batch_accept"],
            mean_infidelity=endpoint["mean_infidelity"],lo95=endpoint["lo95"],hi95=endpoint["hi95"],control="",
            worst=max(lanes)/a,joint=j/a,active_qubit_ticks_per_T=endpoint["active_qubit_ticks_per_T"]))
    return result


def gross8_point():
    rows=[]
    for i in range(16):
        ref=metadata(gross8.DATA/f"cohorts/{i:02}.json")
        with np.load(gross8.DATA/f"cohorts/{i:02}.npz") as obs:
            data=gross8.endpoint(i,obs["keys"],obs["weights"],ref["draws"])
        np.testing.assert_allclose(data["lanes"],ref["lanes"],rtol=2e-8)
        np.testing.assert_allclose(data["fresh"],ref["fresh"],rtol=1e-10)
        rows.append(data)
    a=np.array([r["fresh"] for r in rows])
    lanes=np.array([r["lanes"] for r in rows])
    v,inf=gross8.ratio(a[:,None]*lanes,a)
    res=gross8.estimate(v.mean(),inf.mean(axis=1))
    np.testing.assert_allclose([res["estimate"],*res["ci95"]],[5.53e-6,5.33e-6,5.74e-6],rtol=.0012)
    herald=np.mean([gross8.source(i)[2]**8 for i in range(16)])
    return dict(mean_infidelity=res["estimate"],lo95=res["ci95"][0],hi95=res["ci95"][1],
                batch_accept=a.mean(),source_ready=herald,conditional_accept=a.mean()/herald)


def compare(rows,path):
    expected=table(path)
    assert len(rows)==len(expected)
    for r,e in zip(rows,expected,strict=True):
        assert r.keys()==e.keys()
        for k,v in r.items():
            if isinstance(v,(int,float,np.number)):
                np.testing.assert_allclose(v,float(e[k]),rtol=5e-12,atol=1e-18)
            else:
                assert v==e[k], (path,k,v,e[k])


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    points=bb_endpoints()
    bb=bb_curves()
    half,ranks=hg_curves()
    points.extend(half_endpoints(half))
    paired=analyze()["results"]
    saved=metadata(HALF/"boundary_comparison/summary.json")["results"]
    for arm in paired:
        for key,values in paired[arm].items():
            np.testing.assert_allclose(list(values.values()),list(saved[arm][key].values()),rtol=1e-12)
    sweep=summarize()
    compare(sweep,ROOT/"data/gross12/points.csv")
    bound=boundary_rows()
    gross=gross_rows()
    for filename,records in [("figure2_points.csv",bb+half),("halfgross_word_ranking.csv",ranks),
                             ("figureB1_points.csv",bound),("figureD1_points.csv",gross)]:
        compare(records,ROOT/"figures"/filename)
        save_table(out/filename,records)
    for name, rows in [("table_III", points), ("table_IV", sweep), ("gross8", [gross8_point()]),
                       ("bb56_hcnot", [benchmark()]), ("prechecks", precheck_results())]:
        compare(rows, ROOT / "data/tables" / (name + ".csv"))
        save_table(out / (name + ".csv"), rows)
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,"ps.fonttype":42,
                         "axes.labelsize":9,"xtick.labelsize":8.3,"ytick.labelsize":8.3,
                         "axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#90a1a8",
                         "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
                         "axes.linewidth":.65,"xtick.major.width":.65,"ytick.major.width":.65}):
        for name,fig in [("figure2_tradeoff",tradeoff(bb,half)),("figureB1_boundary",boundary(bound)),
                         ("figureD1_gross12",gross_scan(gross))]:
            settings=dict(bbox_inches="tight",pad_inches=.02) if name in ("figure2_tradeoff","figureD1_gross12") else {}
            fig.savefig(out/(name+".pdf"),metadata={"CreationDate":None,"Title":name},**settings)
            plt.close(fig)
    print("Verified 93 tradeoff points, 58 ranks, the boundary comparison, four Gross noise rates,")
    print("the eight-state BB56 and Gross benchmarks, and eight source-precheck configurations.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("build/paper"))
    run(parser.parse_args().output)
