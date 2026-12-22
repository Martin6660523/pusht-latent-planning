"""Paired PushT evaluation. Run from the isolated E72 experiment folder."""
import argparse
import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import statistics
import time

import numpy as np
from contact import ContactPolicy, NoReachableContact
from experience import build
from hybrid import HybridPolicy
from prepare_qwen import MODEL_ID
from pusht_env import PushT
from report_v4 import report
from world_model import MPCPlanner

TRAIN = Path("pusht_data.npz")
MODEL = Path("pusht_jepa.npz")
SPLITS = {"dev":(944000,20), "val":(945000,50), "formal":(946000,200)}
LIMIT = 12_000
clock = time.perf_counter


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False,
                               default=lambda x:x.tolist()), encoding="utf8")
    temp.replace(path)


def immutable(path, data):
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise RuntimeError(f"Changed inputs at {path}. Start a new run directory.")
    else:
        save(path,data)


def experience():
    if digest(TRAIN) != "5bb064d063264990250fe3c9f15ca5f2ec5ed472eb460391eeebe3e153eb95ec":
        raise ValueError("Wrong training split")
    path = Path("experience.json")
    data = build(TRAIN)
    immutable(path, data)
    return data["text"]


class Frozen:
    def __init__(self):
        self.conn = http.client.HTTPConnection("127.0.0.1", 18724, timeout=25)
        self.last = None
        self.calls = 0
        self.last_response = 0.

    def choose(self, prefix, scene, allowed):
        assert allowed.isalpha() and allowed.isupper()
        prompt = (f"<|im_start|>system\n{prefix}<|im_end|>\n"
                  f"<|im_start|>user\n{scene}<|im_end|>\n<|im_start|>assistant\n")
        body = dict(prompt=prompt, n_predict=1, temperature=0, seed=314159,
                    grammar=f"root ::= [{allowed}]", stream=False, cache_prompt=True)
        # The C++ listener closes idle keep-alive connections while CPU-only
        # methods run. Reconnect *before* sending, never resend an action query.
        if clock()-self.last_response>1.0:
            self.conn.close()
        self.conn.request("POST","/completion",json.dumps(body),{"Content-Type":"application/json"})
        res = self.conn.getresponse()
        raw = res.read()
        self.last_response = clock()
        if res.status != 200:
            raise RuntimeError((res.status,raw[:250]))
        reply = json.loads(raw)
        c = reply["content"].strip()
        if len(c)!=1 or c not in allowed or reply.get("truncated") or reply.get("tokens_predicted")!=1:
            raise RuntimeError((c,allowed,reply.get("truncated"),reply.get("tokens_predicted")))
        self.calls += 1
        self.last = dict(scene=scene, answer=c, input_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                         evaluated=reply.get("tokens_evaluated"), cached=reply.get("tokens_cached"),
                         timing=reply.get("timings",{}))
        return c


class World:
    def __init__(self):
        self.mpc = MPCPlanner(MODEL, seed=0, horizon=6, population=80, iterations=2)

    def reset(self, seed, goal):
        self.mpc.reset(seed,goal=goal)

    def step(self, obs, index):
        return self.mpc.act(obs), dict(llm_call=False)


def controller(method,variant,client,examples):
    if method=="B":
        return World()
    if method=="C":
        return HybridPolicy(MODEL,client)
    mode = method if method in ("rule","random") else "llm"
    return ContactPolicy(mode,client,examples,variant)


def episode(env, policy, method, seed, client, limit=300):
    obs = env.reset(seed)
    initial = obs.tolist()
    goal = env.goal.tolist()
    cov = env.coverage()
    init = peak = cov
    steps = []
    stop = "steps"
    started = clock()
    policy.reset(seed,env.goal)
    for i in range(limit):
        t0 = clock()
        if (t0-started)*1000 >= LIMIT:
            stop = "time"
            break
        before = client.calls
        try:
            a,meta = policy.step(obs,i)
        except NoReachableContact:
            # Retain the complete partial trajectory. Never replace a failed board.
            stop = "no_reachable_contact"
            break
        t1 = clock()
        delta = client.calls-before
        assert delta == int(meta["llm_call"]) and (method in ("B","C","rule","random") or delta==1)
        if delta:
            meta["query"] = client.last
            assert meta["chosen"] == client.last["answer"]
        row = dict(ms=(t1-t0)*1000,action=a.tolist(),meta=meta,executed=False)
        if (t1-started)*1000 < LIMIT:
            obs,_,success,info = env.step(a)
            end = (clock()-started)*1000
            next_cov = float(info["coverage"])
            assert bool(success)==(next_cov>.95)
            row.update(after=obs.tolist(), coverage=next_cov, executed=True, end_ms=end)
            if end <= LIMIT:
                cov = next_cov
                peak = max(peak,cov)
        else:
            end = (t1-started)*1000
            row.update(end_ms=end)
        steps.append(row)
        if end>LIMIT:
            stop = "time"
            break
        if cov>.95:
            stop = "strict_success"
            break
        if info["truncated"]:
            break
    elapsed = (clock()-started)*1000
    return dict(method=method,seed=seed,initial=initial,goal=goal,initial_coverage=init,
                steps=steps,stop=stop,elapsed_ms=elapsed,peak=peak,final=cov,
                ge80=peak>=.8,gt95=peak>.95,calls=sum(int(s["meta"]["llm_call"]) for s in steps))


def make_seeds(env,split):
    start,n = SPLITS[split]
    seeds, excluded = [], []
    seed = start
    while len(seeds)<n:
        env.reset(seed)
        # Avoid rewarding a controller for a board already solved at time zero.
        (excluded if env.coverage()>=.8 else seeds).append(seed)
        seed+=1
    assert seed<=start+1000
    return dict(seeds=seeds, excluded_initial_ge80=excluded)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split",choices=SPLITS)
    ap.add_argument("methods",nargs="+",choices=["A","B","C","rule","random","A_short","A_no_examples"])
    ap.add_argument("--variant",default="full")
    ap.add_argument("--name",default=None)
    args=ap.parse_args()
    lock=open("evaluation.lock","w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    name=args.name or args.split
    out=Path("runs")/name
    if args.split=="formal" and (args.name or any(m.startswith("A_") for m in args.methods)):
        raise ValueError("Formal run must use the frozen protocol")
    if digest(MODEL)!="42b7071631fcedc1e85c26a2d9def2ddb960f41b0b805c3f6ef906f2bb3ce179":
        raise RuntimeError("Unexpected world model")
    uses_llm=any(m not in ("B","random","rule") for m in args.methods)
    examples=experience() if uses_llm else ""
    client=Frozen()
    env=PushT()
    try:
        split=make_seeds(env,args.split)
        immutable(Path("splits")/(args.split+".json"),split)
        seeds=split["seeds"]
        files=["bench.py","pusht_env.py","world_model.py","contact.py","hybrid.py","experience.py",str(MODEL)]
        immutable(out/"protocol.json",dict(split=args.split,**split,limit_ms=LIMIT,max_steps=300,
            thresholds=["peak>=0.80","peak>0.95"],model=MODEL_ID,variant=args.variant,
            sha256={p:digest(p) for p in files}))
        for method in args.methods:
            variant=method[2:] if method.startswith("A_") else args.variant
            policy=controller(method,variant,client,examples)
            path=out/method
            if all((path/f"{s}.json").exists() for s in seeds):
                continue
            episode(env,policy,method,943001,client,limit=6)
            n80=n95=0
            for idx,seed in enumerate(seeds,1):
                target=path/f"{seed}.json"
                if target.exists():
                    d=json.loads(target.read_text())
                else:
                    d=episode(env,policy,method,seed,client)
                    d["variant"]=variant
                    save(target,d)
                n80+=int(d["ge80"])
                n95+=int(d["gt95"])
                p50=statistics.median(s["ms"] for s in d["steps"])
                print(f"{time.strftime('%H:%M:%S')} {name} {method} {idx}/{len(seeds)} seed={seed} "
                      f"80={n80} 95={n95} peak={d['peak']:.3f} final={d['final']:.3f} "
                      f"steps={len(d['steps'])} calls={d['calls']} p50={p50:.2f}ms "
                      f"sec={d['elapsed_ms']/1000:.2f} stop={d['stop']}",flush=True)
            report(out)
        report(out)
    finally:
        client.conn.close()
        env.close()


if __name__=="__main__":
    main()
