"""Replay one published receiver cohort, or run a shorter independent simulation."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import stim

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from pesc import gross8
from pesc.channel import dem_rows
from pesc.source_models import bb_source, stratified_source

NATIVE = ROOT/"src/pesc/native"
MODELS = {int(p.name[4])*14 if p.name.startswith("poly") else 66:p.name
          for p in (ROOT/"circuits/bb").iterdir() if p.is_dir()}


def compile_cpp(source, work, *flags):
    exe = work/source.stem
    subprocess.run([os.environ.get("CXX","c++"),"-std=c++20","-O3","-DNDEBUG",*flags,
                    str(source),"-o",str(exe)],check=True)
    return exe


def source_table(path,header,records):
    with path.open("w") as out:
        print(*header,file=out)
        np.savetxt(out,records,fmt="%.17g")


def expand(source,dest):
    with gzip.open(source,"rb") as reader, dest.open("wb") as writer:
        shutil.copyfileobj(reader,writer)


def bb_job(n,i,shots,seed,work,out):
    model = MODELS[n]
    folder = ROOT/"circuits/bb"/model
    data = ROOT/"data/bb"
    src = work/"source.txt"
    source_table(src,*bb_source(i))
    expected = data/f"sources/1_{i}.txt"
    for skip in (0,1):
        params = {"max_rows":1} if skip==0 else {"skiprows":1}
        np.testing.assert_allclose(np.loadtxt(src,**params),np.loadtxt(expected,**params),rtol=2e-12)
    code = ROOT/"src/pesc/bb"
    env = os.environ.copy()
    flags=[]
    if n==66:
        census=compile_cpp(code/"cubic.cc",work)
        table=work/"cubic.bin"
        subprocess.run([census,folder,table],check=True)
        assert table.with_suffix(".bin.stats").read_bytes()==(folder/"cubic_census.txt").read_bytes()
        env["PESC_BB_CUBIC_TABLE"]=str(table)
        flags.append("-DPESC_BB_ENABLE_CUBIC")
    exe=compile_cpp(code/"sample.cc",work,*flags)
    base=1230000000 if n==66 else 1100030000+100000*(42,56,70,98).index(n)
    subprocess.run([exe,folder,data/"prior.txt",src,str(shots),str(base+i if seed is None else seed),
                    ".0015",out,data/f"policies/{model}-1.txt"],check=True,env=env)


def bb56_hcnot_job(cohort, shots, seed, work, out):
    plan = json.loads((ROOT/"data/bb56_hcnot/plan.json").read_text())
    exe = compile_cpp(ROOT/"src/pesc/bb/sample.cc", work)
    if seed is None:
        seed = plan["first_seed"] + cohort
    samples = work / "all-arms.txt"
    subprocess.run([exe, ROOT/"circuits/bb56_hcnot", ROOT/"data/bb/prior.txt",
                    ROOT/f"data/bb/sources/1_{cohort}.txt", str(shots), str(seed),
                    str(plan["proposal"]), samples], check=True)
    # The shared BB sampler writes the hard noisy and clean arms at rows 0 and 7.
    rows = samples.read_text().splitlines(keepends=True)
    assert len(rows) == 16
    out.write_text(rows[0] + rows[7])


def gross_channel(rate,dest):
    data=ROOT/"data/gross12"
    with gzip.open(ROOT/"circuits/gross12/receiver.stim.gz","rt") as inp:
        circuit=stim.Circuit(inp.read())
    changed=stim.Circuit()
    for op in circuit.flattened():
        args=op.gate_args_copy()
        if args==[.001]:
            assert op.name in {"DEPOLARIZE1","DEPOLARIZE2","X_ERROR","Z_ERROR","M","MX"}
            args=[rate/1e6]
        changed.append(op.name,op.targets_copy(),args)
    def words(x,n):
        return [(x>>(64*j))%2**64 for j in range(n)]
    with (data/"channel.txt").open() as original,dest.open("w") as output:
        for (sig,l,p),line in zip(dem_rows(changed.detector_error_model()),original,strict=True):
            d=sig%2**282
            row=[*words(d%64|((d>>150)<<6),3),*words((d>>6)%2**144,3),
                 *words((sig>>282)%2**72,2),*words(sig>>354,3),l]
            old=line.split()
            assert row==list(map(int,old[:-2]))
            if rate==1000:np.testing.assert_allclose(p,float(old[-2]),rtol=1e-12,atol=1e-18)
            print(*row,format(p,".17g"),old[-1],file=output)


def hcnot_job(case,i,rate,shots,seed,work,out):
    half=case.startswith("half")
    data=ROOT/"data"/("half_gross" if half else "gross12")
    src=work/"source.txt"
    source_table(src,*stratified_source(data.name,i,rate/1e6))
    flags=[]
    policy=work/"policy.txt"
    if half:
        flags=["-DHALF_GROSS","-DGROSS_SOFT_LANES=4"]
        folder=data/("first_z_zero" if case=="half-full-hard" else "p1000")
        shutil.copyfile(folder/"channel.txt",work/"channel.txt")
        expand(data/"recovery.txt.gz",work/"recovery.txt")
        if case=="half-boundary":
            flags.append("-DCLOSED_COMPARISON")
            words=[int(x.split()[0]) for x in (data/"catalogue.txt").read_text().splitlines()]
            cases=[(w,t) for t in (0,1) for w in words]
            (work/"catalogue.txt").write_text("".join(f"{w} {t} 0 0 0 0 0 0 0 0 0\n" for w,t in cases))
            sets=[[j for j,(w,t) in enumerate(cases) if (int(w!=0),t)==key]
                  for key in ((0,0),(1,0),(0,1),(1,1))]
            policy.write_text("4\n"+"".join(f"{len(v)} "+" ".join(map(str,v))+"\n" for v in sets))
            base=2332410000
        else:
            shutil.copyfile(data/"catalogue.txt",work/"catalogue.txt")
            if case == "half-hard":
                policy.write_text("1\n1 0\n")
            else:
                shutil.copyfile(folder/"policies.txt",policy)
            base=2373005011 if case=="half-full-hard" else 2372682001
        mode="integrate"
    else:
        folder=work/"paired"
        folder.mkdir()
        for name in ("decoder.txt","third_inputs.txt"):
            expand(data/"decoder"/(name+".gz"),folder/name)
        gross_channel(rate,work/"channel.txt")
        shutil.copyfile(data/"catalogue.txt",work/"catalogue.txt")
        if rate!=1000:flags=[f"-DNOISE_RATE_PPM={rate}"]
        header = "2\n1 0\n" if rate == 1000 else "1\n"
        policy.write_text(header+"145 "+" ".join(map(str,range(145)))+"\n")
        base=9791000 if rate==1000 else 2773800000+rate*100
        mode="z_full"
    exe=compile_cpp(NATIVE/"hcnot.cc",work,*flags)
    exact=work/"exact.txt"
    subprocess.run([exe,"exact",work,src,"0","0",exact,"-"],check=True)
    subprocess.run([exe,mode,work,src,str(shots),str(base+i if seed is None else seed),out,policy,exact],check=True)


def gross8_job(i,shots,seed,work,out):
    data=gross8.DATA
    for f in (data/"decoder").glob("*.gz"):
        expand(f,work/f.stem)
    (work/"format.txt").write_text("5\n")
    p,risk,*_=gross8.source(i)
    sectors=np.load(data/"sectors.npy")
    kernel=gross8.convolve(p,risk,gross8.Coordinates(sectors),sectors)
    src=work/"kernel.bin"
    with src.open("wb") as f:
        kernel.tofile(f)
        np.array([p[0]**8,risk[0,0],risk[1,0]]).tofile(f)
    config=json.loads((data/"receiver_config.json").read_text())
    plan=json.loads((data/"sampling.json").read_text())
    response=work/"response.bin"
    exe=compile_cpp(NATIVE/"gross8.cc",work)
    subprocess.run([exe,work,src,work/"statistics.json",str(shots),str(plan["seed"]+100*i if seed is None else seed),
        str(config["residual_checks"]),str(config["cutoff_tick"]),"6","dem"],check=True,
        env={**os.environ,"PESC_GROSS8_RESPONSE":str(response)})
    weights=np.fromfile(response).reshape(-1,33)
    keys=np.flatnonzero(weights[:,0])
    result=gross8.endpoint(i,keys,weights[keys],shots)
    out.write_text(json.dumps(result,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    choices=[*(f"bb{n}" for n in MODELS),"bb56-hcnot","half-soft","half-hard","half-full-hard","half-boundary","gross12","gross8"]
    parser.add_argument("case",choices=choices)
    parser.add_argument("--cohort",type=int,default=0)
    parser.add_argument("--rate-ppm",type=int,choices=(100,200,500,1000),default=1000)
    parser.add_argument("--shots",type=int,help="Receiver proposals. Defaults to the production cohort size.")
    parser.add_argument("--seed",type=int,help="Defaults to the published stream.")
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    c=args.case
    if c!="gross12" and args.rate_ppm!=1000:parser.error("This case uses 1000 ppm.")
    groups=range(12) if c.startswith("bb") else (range(15) if c=="gross12" else range(16))
    if c.startswith("half"):groups=[*range(16),*range(17,25)]
    if args.cohort not in groups:parser.error("Unknown cohort.")
    power=26 if c.startswith("bb") or c=="gross12" and args.rate_ppm==1000 else {
        "half-soft":22,"half-hard":22,"half-full-hard":24,"half-boundary":24,"gross8":25,"gross12":23}.get(c)
    n=2**power if args.shots is None else args.shots
    if n<1:parser.error("Shot count must be positive.")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as path:
        work=Path(path).resolve()
        result=work/"result"
        if c == "bb56-hcnot":
            bb56_hcnot_job(args.cohort, n, args.seed, work, result)
        elif c.startswith("bb"):bb_job(int(c[2:]),args.cohort,n,args.seed,work,result)
        elif c=="gross8":gross8_job(args.cohort,n,args.seed,work,result)
        else:hcnot_job(c,args.cohort,args.rate_ppm,n,args.seed,work,result)
        result.replace(args.output)
    print(c, args.cohort, n, args.output)


if __name__=="__main__":
    main()
