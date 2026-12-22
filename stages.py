"""Validate on 50 paired scenes, lock the prompt, run all 200 held-out scenes."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

from bench import SPLITS, digest, immutable


def run(*args):
    print(time.strftime('%F %T'), "run", *args, flush=True)
    subprocess.run([sys.executable,"-u","bench.py",*args], check=True)


def read(path,methods,n):
    rows = {r["method"]:r for r in csv.DictReader((path/"summary.csv").open(encoding="utf-8-sig"))}
    if set(rows)!=set(methods) or any(int(r["n"])!=n for r in rows.values()):
        raise RuntimeError("Incomplete result set")
    if any(r["llm_calls"]!=r["decisions"] for m,r in rows.items() if m.startswith("A")):
        raise RuntimeError("Missing LLM call")
    return rows


def pack():
    out=Path("v4_summary.tar.gz")
    with tarfile.open("v4_summary.tmp","w:gz") as tar:
        for f in sorted(Path("runs").glob("*/*")):
            if f.is_file() and f.suffix in (".md",".csv",".json"):
                tar.add(f)
        for pat in ("*.py","*.sh","splits/*.json","*.npz","experience.json","*.lock.json","PROTOCOL.md"):
            for f in sorted(Path(".").glob(pat)):
                if f.name not in ("pusht_data.npz",):
                    tar.add(f)
    Path("v4_summary.tmp").replace(out)


def main():
    prompts={"A":"full","A_no_examples":"no_examples","A_short":"short"}
    val=[*prompts,"rule","random","B","C"]
    formal=["A","B","C","rule","random"]
    selection="Maximize (count >=80% + count >95%), then strict wins, then lower decision p50, in validation only"
    freeze={p:digest(p) for p in ["bench.py","stages.py","contact.py","hybrid.py","world_model.py",
                                   "pusht_env.py","experience.py","experience.json","pusht_jepa.npz","report_v4.py"]}
    immutable(Path("val.lock.json"),dict(prompts=prompts,selection=selection,sha256=freeze,
        val=val,formal=formal,splits={k:list(v) for k,v in SPLITS.items()}))
    run("val",*val)
    rows=read(Path("runs/val"),val,50)
    def rank(m):
        r=rows[m]
        a=int(r["ge80_hits"])
        b=int(r["gt95_hits"])
        return a+b,b,-float(r["p50_ms"])
    selected=max(prompts,key=rank)
    immutable(Path("formal.lock.json"), dict(selection=selection,selected=selected,variant=prompts[selected],
              scores={m:list(rank(m)) for m in prompts}, validation_sha256=digest("runs/val/summary.csv"),
              sha256=freeze))
    print("FROZEN",selected,rank(selected), flush=True)
    pack()
    for f,h in freeze.items():
        if digest(f)!=h:
            raise RuntimeError(f"Code changed during validation: {f}")
    run("formal",*formal,"--variant",prompts[selected])
    read(Path("runs/formal"),formal,200)
    pack()
    print(time.strftime("%F %T"),"ALL_COMPLETE",flush=True)


if __name__=="__main__":
    main()
