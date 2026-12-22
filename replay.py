"""Replay the first preassigned PushT scene from logged states only.

Run `python replay.py runs/formal` after A, B and C have completed that seed.
The film uses a shared wall clock and holds the latest observed pose. The
three stills sample time zero, half the earliest finish, and the last finish.
"""
import argparse
import bisect
from functools import lru_cache
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT, FPS = 1920, 1080, 30
WHITE, INK, MUTED, RULE = "#FFFFFF", "#152D42", "#496174", "#CAD8E1"
ACCENT = {"A": "#BD542A", "B": "#285DA8", "C": "#087C70"}
METHOD = {"A": "Frozen Qwen", "B": "World model + MPC", "C": "Qwen + MPC"}
SUB = {"A": "Selects a geometric action each step",
       "B": "Predicts and ranks possible pushes",
       "C": "Selects a strategy at planning events"}
GOAL, G_EDGE, BLOCK, PUSHER = "#B9E9CE", "#167448", "#334B62", "#066BD9"
T = ((-60, 0), (60, 0), (60, 30), (15, 30),
     (15, 120), (-15, 120), (-15, 30), (-60, 30))
END = {"steps": "Step limit", "strict_success": "Strict hit", "time": "Time limit",
       "no_reachable_contact": "No contact"}
BOARD = 520
X = (54, 674, 1294)
COL = 572


@lru_cache(None)
def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        import matplotlib
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def label(d, xy, text, size, color=INK, bold=False, anchor="lm", width=0):
    f = font(size, bold)
    while width and d.textlength(text, font=f) > width and size > 14:
        size -= 1
        f = font(size, bold)
    d.text(xy, text, fill=color, font=f, anchor=anchor)


class Track:
    def __init__(self, directory, seed, arm):
        self.arm = arm
        self.seed = seed
        raw = json.loads((directory / arm / f"{seed}.json").read_text(encoding="utf8"))
        if raw["seed"] != seed or raw["method"] != arm:
            raise ValueError("Trace does not match method and seed")
        self.goal = raw["goal"]
        self.times = [0.]
        self.states = [raw["initial"]]
        self.coverage = [raw["initial_coverage"]]
        self.peak = self.coverage.copy()
        self.ms = [None]
        for row in raw["steps"][:300]:
            if not row.get("executed", True) or row["end_ms"] > 12000:
                break
            if row["end_ms"] <= self.times[-1]:
                raise ValueError("Non-increasing time in trace")
            self.times.append(row["end_ms"])
            self.states.append(row["after"])
            self.ms.append(row["ms"])
            self.coverage.append(row["coverage"])
            self.peak.append(max(self.peak[-1], self.coverage[-1]))
        self.hits = [next((i for i,c in enumerate(self.coverage) if test(c)), None)
                     for test in (lambda c:c>=.80, lambda c:c>.95)]
        if not (math.isclose(self.peak[-1], raw["peak"], abs_tol=1e-12)
                and math.isclose(self.coverage[-1], raw["final"], abs_tol=1e-12)
                and [h is not None for h in self.hits] == [raw["ge80"],raw["gt95"]]):
            raise ValueError("Replay and scored outcome disagree")
        self.stop = END[raw["stop"]]
        self.finish = 12000. if raw["stop"]=="time" else min(12000., raw["elapsed_ms"])
        if self.finish < self.times[-1]:
            raise ValueError("Step completes after episode end")

    def at(self, t):
        return bisect.bisect_right(self.times, t)-1

    @lru_cache(maxsize=12)
    def board(self, idx):
        # Screen coordinates increase right and down. Rotate about the T bar's
        # own origin using the same vertex convention as pusht_env.py.
        size = BOARD * 2
        scale = size/512
        canvas = Image.new("RGB", (size,size), "#DCE5EC")
        d = ImageDraw.Draw(canvas)
        d.rectangle([7*scale,7*scale,504*scale,504*scale], fill="#F5F8FB")
        def shape(pose):
            x,y,a = pose
            c,s = math.cos(a),math.sin(a)
            return [(round(scale*(x+u*c-v*s)), round(scale*(y+u*s+v*c))) for u,v in T]
        target = shape(self.goal)
        d.polygon(target, fill=GOAL)
        # Last few *observed* pusher positions. No interpolated physics.
        for j in range(max(0,idx-8),idx):
            x,y = self.states[j][:2]
            radius = 1.5+.28*(8-idx+j)
            d.ellipse([(x-radius)*scale,(y-radius)*scale,(x+radius)*scale,(y+radius)*scale],
                      fill="#8ABCF1")
        obs = self.states[idx]
        d.polygon(shape(obs[2:]), fill=BLOCK)
        d.line(target+[target[0]], fill=G_EDGE, width=5, joint="curve")
        x,y = obs[:2]
        d.ellipse([(x-15)*scale,(y-15)*scale,(x+15)*scale,(y+15)*scale],
                  fill=PUSHER,outline=WHITE,width=3)
        return canvas.resize((BOARD,BOARD),Image.Resampling.LANCZOS)


def header(draw, seed):
    label(draw,(54,54),"PushT",48,INK,True)
    label(draw,(245,56),"One scene, three controllers",41,INK)
    label(draw,(1866,40),f"Paired scene    /    Seed {seed}",25,INK,True,"rm")
    label(draw,(1866,79),"12 seconds or 300 steps per controller",23,MUTED,False,"rm")
    draw.line((54,114,1866,114),fill=RULE,width=2)
    for x,arm in zip(X,"ABC"):
        label(draw,(x,157),arm,34,ACCENT[arm],True)
        label(draw,(x+48,157),METHOD[arm],33,INK,True,width=COL-50)
        label(draw,(x,199),SUB[arm],25,MUTED,width=COL)


def legend(d,x,y):
    for dx,name,color in ((0,"Pusher",PUSHER),(143,"Block",BLOCK),(273,"Goal",G_EDGE)):
        if dx == 0:
            d.ellipse((x+dx,y-10,x+dx+20,y+10),fill=color)
        else:
            d.rectangle((x+dx,y-10,x+dx+20,y+10),fill=GOAL if color==G_EDGE else color,
                        outline=color,width=2)
        label(d,(x+dx+30,y),name,23)


def timestamp(t):
    return f"{t/1000:.3f} s"


def percent(c):
    value=f"{c:.1%}"
    if c>.95 and value=="95.0%":
        return ">95.0%"
    if c<.80 and value=="80.0%":
        return "<80.0%"
    return value


def frame(base, tracks, t, duration, speed):
    im=base.copy()
    d=ImageDraw.Draw(im)
    for x,tr in zip(X,tracks):
        i=tr.at(t)
        im.paste(tr.board(i),(x+(COL-BOARD)//2,228))
        label(d,(x,787),f"Now {percent(tr.coverage[i])}",30,INK,True,width=260)
        label(d,(x+COL,787),f"Peak {percent(tr.peak[i])}",30,ACCENT[tr.arm],True,"rm",280)
        d.line((x,817,x+COL,817),fill=RULE,width=2)
        for j,(cut,h) in enumerate(zip(("≥80%",">95%"),tr.hits)):
            reached=h is not None and h<=i
            stamp=timestamp(tr.times[h]) if reached else "—"
            label(d,(x+j*295,850),f"First {cut}  {stamp}",23,
                  G_EDGE if reached else MUTED, reached, width=276)
        label(d,(x,898),f"Step {i}",23,INK,True)
        recent="—" if not i else f"{tr.ms[i]:.1f} ms"
        label(d,(x+128,898),f"Decision  {recent}",22,MUTED,width=236)
        label(d,(x+COL,898),tr.stop if t>=tr.finish else ("Ready" if t==0 else "Running"),
              22,ACCENT[tr.arm],True,"rm",174)
    d.line((54,943,1866,943),fill=RULE,width=2)
    legend(d,54,1004)
    label(d,(508,985),f"Elapsed wall time   {timestamp(t)}",28,INK,True)
    label(d,(508,1030),f"Recorded states   /   {speed:.2f}× playback   /   Final poses held",23,MUTED)
    d.line((1240,1004,1866,1004),fill=RULE,width=8)
    position=1240+round(626*t/duration)
    d.line((1240,1004,position,1004),fill=INK,width=8)
    d.ellipse((position-10,994,position+10,1014),fill=INK)
    return im


def panel(tracks, moments):
    im=Image.new("RGB",(WIDTH,2070),WHITE)
    d=ImageDraw.Draw(im)
    header(d,tracks[0].seed)
    for j,(name,t) in enumerate(zip(("Start","In progress","End"),moments)):
        y=230+j*585
        for x,tr in zip(X,tracks):
            i=tr.at(t)
            label(d,(x,y+20),f"{name}   /   {timestamp(t)}",22,MUTED)
            label(d,(x+COL,y+20),percent(tr.coverage[i]),27,ACCENT[tr.arm],True,"rm")
            im.paste(tr.board(i),(x+(COL-BOARD)//2,y+46))
    legend(d,54,2022)
    label(d,(1866,2022),"Coverage at the same elapsed wall time. Final poses held after each run ends.",
          24,MUTED,False,"rm")
    return im


def main():
    import imageio_ffmpeg
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=Path)
    root=ap.parse_args().directory
    protocol=json.loads((root/"protocol.json").read_text(encoding="utf8"))
    seed=protocol["seeds"][0]  # Never skip ahead based on scores or availability.
    tracks=[Track(root,seed,k) for k in "ABC"]
    a=tracks[0]
    for tr in tracks[1:]:
        if (tr.goal!=a.goal or tr.states[0]!=a.states[0] or
                abs(tr.coverage[0]-a.coverage[0])>1e-12):
            raise ValueError("Inconsistent paired initial conditions")
    out=root/"figures"
    out.mkdir(exist_ok=True)
    duration=max(tr.finish for tr in tracks)
    moments=(0.,min(tr.finish for tr in tracks)/2,duration)
    n=round(FPS*min(18,max(8,duration/400)))
    speed=(duration/1000)/(n/FPS)
    base=Image.new("RGB",(WIDTH,HEIGHT),WHITE)
    header(ImageDraw.Draw(base),seed)
    def render(t):
        return frame(base,tracks,t,duration,speed)
    panel(tracks,moments).save(out/"04_replay.png")
    for name,t in zip(("start","progress","end"),moments):
        render(t).save(out/f"04_replay_{name}.png")
    temp=out/"04_replay.partial.mp4"
    writer=imageio_ffmpeg.write_frames(str(temp),(WIDTH,HEIGHT),fps=FPS,codec="libx264",
        quality=None,pix_fmt_in="rgb24",pix_fmt_out="yuv420p",macro_block_size=1,
        output_params=["-preset","veryfast","-threads","4","-crf","17","-movflags","+faststart"],
        ffmpeg_log_level="error")
    writer.send(None)
    try:
        still=render(0.).tobytes()
        for _ in range(FPS):
            writer.send(still)
        for k in range(1,n+1):
            writer.send(render(duration*k/n if k<n else duration).tobytes())
        last=render(duration).tobytes()
        for _ in range(2*FPS):
            writer.send(last)
    finally:
        writer.close()
    frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(temp))
    if frames!=n+3*FPS:
        raise RuntimeError(f"Unexpected video length {frames} frames")
    temp.replace(out/"04_replay.mp4")
    print(f"Seed {seed} | {frames} frames | {seconds:.2f} s | {out}")


if __name__=="__main__":
    main()
