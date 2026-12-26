#!/usr/bin/env python3
"""Game-code corpus: for each game, (spec + trajectory) -> that game's executable code.

Each game has its own **per-game executable WorldModel** (the target the model
must learn to *generate*). We author the ground-truth code for a broad suite
spanning Atari-like arcade games, physics systems, and DMC-like continuous
control, collect trajectories, and support zero-shot generation on HELD games.

Schema: `codewm_rl.game_corpus_v1`. Output: JSONL + summary.json.

Example:
  python3.11 scripts/build_game_corpus.py --out data/game_corpus
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

W, H = 8, 8
CONT = [-1.0, -0.5, 0.0, 0.5, 1.0]
GAMES: dict = {}


def game(name, spec, actions, init, step, code):
    GAMES[name] = {"spec": spec, "actions": actions, "init": init, "step": step, "code": code}


# ---------------------------------------------------------------- arcade ----
def _pong_init(rng):
    return {"px": W // 2, "bx": int(rng.integers(0, W)), "by": 0}


def _pong_step(s, a):
    px, bx, by = s["px"], s["bx"], s["by"]
    if a == 0:
        px = max(0, px - 1)
    elif a == 2:
        px = min(W - 1, px + 1)
    by += 1
    done = by >= H - 1
    r = (1.0 if px == bx else -1.0) if done else 0.0
    return {"px": px, "bx": bx, "by": by}, r, done


game("pong", "A ball falls one cell/step at column bx; a paddle at px moves left/right (0/2). Reward +1 if it catches the ball on the bottom row, -1 if it misses.", 3,
     _pong_init, _pong_step, '''W,H=8,8
class WorldModel:
 def step(self,s,a):
  px,bx,by=s["px"],s["bx"],s["by"]
  if a==0: px=max(0,px-1)
  elif a==2: px=min(W-1,px+1)
  by=by+1; done=by>=H-1
  r=(1.0 if px==bx else -1.0) if done else 0.0
  return {"px":px,"bx":bx,"by":by},r,done
''')


def _breakout_init(rng):
    return {"px": W // 2, "bx": W // 2, "by": H - 2, "vx": 1, "vy": -1, "bricks": 4}


def _breakout_step(s, a):
    px, bx, by, vx, vy, b = s["px"], s["bx"], s["by"], s["vx"], s["vy"], s["bricks"]
    if a == 0:
        px = max(0, px - 1)
    elif a == 1:
        px = min(W - 1, px + 1)
    bx += vx; by += vy
    if bx < 0 or bx > W - 1:
        vx = -vx; bx += 2 * vx
    if by <= 0:
        vy = -vy; by += 2 * vy
        if b > 0:
            b -= 1; vy = 1
    r = 0.0
    if by >= H - 1:
        if px == bx:
            vy = -1; by = H - 2
        else:
            return {"px": px, "bx": bx, "by": by, "vx": vx, "vy": vy, "bricks": b}, -1.0, True
    done = b <= 0
    if done:
        r = 1.0
    return {"px": px, "bx": bx, "by": by, "vx": vx, "vy": vy, "bricks": b}, r, done


game("breakout", "A ball bounces off top/side walls and clears 4 bricks; a paddle at the bottom (0=left,1=right) must catch it; miss -> episode ends with -1.", 2,
     _breakout_init, _breakout_step, '''W,H=8,8
class WorldModel:
 def step(self,s,a):
  px,bx,by,vx,vy,b=s["px"],s["bx"],s["by"],s["vx"],s["vy"],s["bricks"]
  if a==0: px=max(0,px-1)
  elif a==1: px=min(W-1,px+1)
  bx+=vx; by+=vy
  if bx<0 or bx>W-1: vx=-vx; bx+=2*vx
  if by<=0:
   vy=-vy; by+=2*vy
   if b>0: b-=1; vy=1
  r=0.0
  if by>=H-1:
   if px==bx: vy=-1; by=H-2
   else: return {"px":px,"bx":bx,"by":by,"vx":vx,"vy":vy,"bricks":b},-1.0,True
  done=b<=0
  if done: r=1.0
  return {"px":px,"bx":bx,"by":by,"vx":vx,"vy":vy,"bricks":b},r,done
''')


def _catch_init(rng):
    return {"px": W // 2, "bx": int(rng.integers(0, W)), "by": 0}


def _catch_step(s, a):
    px, bx, by = s["px"], s["bx"], s["by"]
    if a == 0:
        px = max(0, px - 1)
    elif a == 1:
        px = min(W - 1, px + 1)
    by += 1
    done = by >= H - 1
    r = (1.0 if abs(px - bx) <= 1 else -1.0) if done else 0.0
    return {"px": px, "bx": bx, "by": by}, r, done


game("catch", "A ball falls at column bx; a paddle at px moves left(0)/right(1); reward +1 if |px-bx|<=1 at the bottom, else -1.", 2,
     _catch_init, _catch_step, '''W,H=8,8
class WorldModel:
 def step(self,s,a):
  px,bx,by=s["px"],s["bx"],s["by"]
  if a==0: px=max(0,px-1)
  elif a==1: px=min(W-1,px+1)
  by+=1; done=by>=H-1
  r=(1.0 if abs(px-bx)<=1 else -1.0) if done else 0.0
  return {"px":px,"bx":bx,"by":by},r,done
''')


def _snake_init(rng):
    return {"hx": 4, "hy": 4, "fx": 6, "fy": 4, "dir": 1}


def _snake_step(s, a):
    hx, hy, fx, fy, d = s["hx"], s["hy"], s["fx"], s["fy"], s["dir"]
    if a in (0, 1, 2, 3):
        d = a
    dx = [0, 1, 0, -1][d]; dy = [-1, 0, 1, 0][d]
    hx = min(max(hx + dx, 0), W - 1); hy = min(max(hy + dy, 0), H - 1)
    r = 0.0
    if hx == fx and hy == fy:
        r = 1.0; fx = (fx + 3) % W; fy = (fy + 5) % H
    return {"hx": hx, "hy": hy, "fx": fx, "fy": fy, "dir": d}, r, False


game("snake", "A snake head moves on an 8x8 grid with direction 0=up,1=right,2=down,3=left; reward +1 when it reaches the food, which then respawns.", 4,
     _snake_init, _snake_step, '''W,H=8,8
class WorldModel:
 def step(self,s,a):
  hx,hy,fx,fy,d=s["hx"],s["hy"],s["fx"],s["fy"],s["dir"]
  if a in (0,1,2,3): d=a
  dx=[0,1,0,-1][d]; dy=[-1,0,1,0][d]
  hx=min(max(hx+dx,0),W-1); hy=min(max(hy+dy,0),H-1)
  r=0.0
  if hx==fx and hy==fy:
   r=1.0; fx=(fx+3)%W; fy=(fy+5)%H
  return {"hx":hx,"hy":hy,"fx":fx,"fy":fy,"dir":d},r,False
''')


def _freeway_init(rng):
    return {"py": H - 1, "cx1": int(rng.integers(0, W)), "cx2": int(rng.integers(0, W)), "y1": 2, "y2": 5}


def _freeway_step(s, a):
    py, cx1, cx2, y1, y2 = s["py"], s["cx1"], s["cx2"], s["y1"], s["y2"]
    if a == 0:
        py = max(0, py - 1)
    elif a == 1:
        py = min(H - 1, py + 1)
    y1 = (y1 + 1) % H; y2 = (y2 + 1) % H
    hit = (py == y1 and cx1 == 4) or (py == y2 and cx2 == 4)
    r = -1.0 if hit else (1.0 if py == 0 else 0.0)
    return {"py": py, "cx1": cx1, "cx2": cx2, "y1": y1, "y2": y2}, r, False


game("freeway", "A chicken at row py moves up(0)/down(1); two cars at columns cx1,cx2 sweep down; reward +1 if the chicken reaches row 0, -1 if hit by a car at column 4.", 2,
     _freeway_init, _freeway_step, '''W,H=8,8
class WorldModel:
 def step(self,s,a):
  py,cx1,cx2,y1,y2=s["py"],s["cx1"],s["cx2"],s["y1"],s["y2"]
  if a==0: py=max(0,py-1)
  elif a==1: py=min(H-1,py+1)
  y1=(y1+1)%H; y2=(y2+1)%H
  hit=(py==y1 and cx1==4) or (py==y2 and cx2==4)
  r=-1.0 if hit else (1.0 if py==0 else 0.0)
  return {"py":py,"cx1":cx1,"cx2":cx2,"y1":y1,"y2":y2},r,False
''')


def _invaders_init(rng):
    return {"sx": 4, "sx2": 0, "ey": 1}


def _invaders_step(s, a):
    sx, sx2, ey = s["sx"], s["sx2"], s["ey"]
    if a == 0:
        sx = max(0, sx - 1)
    elif a == 1:
        sx = min(W - 1, sx + 1)
    hit = False
    if a == 2 and sx == sx2:
        hit = True
        sx2 = int((sx2 + 3) % W); ey += 1
    dead = ey >= H - 1
    r = 1.0 if hit else (-1.0 if dead else 0.0)
    return {"sx": sx, "sx2": sx2, "ey": ey}, r, dead


game("invaders", "A shooter at sx moves left/right (0/1) and fires (2); an enemy is at sx2 which respawns at a new column and descends when hit; episode ends when it reaches the bottom.", 3,
     _invaders_init, _invaders_step, '''W,H=8,8
class WorldModel:
 def step(self,s,a):
  sx,sx2,ey=s["sx"],s["sx2"],s["ey"]
  if a==0: sx=max(0,sx-1)
  elif a==1: sx=min(W-1,sx+1)
  hit=False
  if a==2 and sx==sx2: hit=True; sx2=(sx2+3)%W; ey+=1
  dead=ey>=H-1
  r=1.0 if hit else (-1.0 if dead else 0.0)
  return {"sx":sx,"sx2":sx2,"ey":ey},r,dead
''')


def _maze_init(rng):
    return {"ax": 0, "ay": 0}


def _maze_step(s, a):
    ax, ay = s["ax"], s["ay"]
    dx = [0, 1, 0, -1][a]; dy = [-1, 0, 1, 0][a]
    ax = min(max(ax + dx, 0), W - 1); ay = min(max(ay + dy, 0), H - 1)
    done = ax == W - 1 and ay == H - 1
    r = 1.0 if done else 0.0
    return {"ax": ax, "ay": ay}, r, done


game("maze", "An agent moves on an 8x8 grid (0=up,1=right,2=down,3=left); reward +1 when it reaches the bottom-right corner.", 4,
     _maze_init, _maze_step, '''W,H=8,8
class WorldModel:
 def step(self,s,a):
  ax,ay=s["ax"],s["ay"]
  dx=[0,1,0,-1][a]; dy=[-1,0,1,0][a]
  ax=min(max(ax+dx,0),W-1); ay=min(max(ay+dy,0),H-1)
  done=ax==W-1 and ay==H-1
  r=1.0 if done else 0.0
  return {"ax":ax,"ay":ay},r,done
''')


def _flappy_init(rng):
    return {"y": 4, "v": 0, "gap": int(rng.integers(2, 6))}


def _flappy_step(s, a):
    y, v, gap = s["y"], s["v"], s["gap"]
    v = -2 if a == 1 else v + 1
    y = y + v
    y = min(max(y, 0), H - 1)
    done = not (gap - 1 <= y <= gap + 1)
    r = 1.0 if not done else -1.0
    gap = (gap + 1) % (H - 3) + 1
    return {"y": y, "v": v, "gap": gap}, r, done


game("flappy", "A bird at row y with velocity v: action 1 sets v=-2 (flap), else v+=1; it must stay within the pipe gap; +1 alive, -1 crash.", 2,
     _flappy_init, _flappy_step, '''H=8
class WorldModel:
 def step(self,s,a):
  y,v,gap=s["y"],s["v"],s["gap"]
  v=-2 if a==1 else v+1
  y=y+v; y=min(max(y,0),H-1)
  done=not (gap-1<=y<=gap+1)
  r=1.0 if not done else -1.0
  gap=(gap+1)%(H-3)+1
  return {"y":y,"v":v,"gap":gap},r,done
''')


# --------------------------------------------------------------- physics ----
def _phys_init(rng):
    return {"q": float(rng.uniform(-1.5, 1.5)), "v": 0.0}


def _spring_step(s, a):
    q, v = s["q"], s["v"]
    acc = -3.0 * q - 0.2 * v + a
    v += 0.05 * acc; q += 0.05 * v
    return {"q": q, "v": v}, math.exp(-q * q), False


game("spring", "Damped harmonic oscillator. acc = -3.0*q - 0.2*v + a. Euler dt=0.05: v = v + 0.05*acc; q = q + 0.05*v. Observed each step = (q, v). reward = exp(-q^2). done = False.", None,
     _phys_init, _spring_step, '''import math
class WorldModel:
 def step(self,s,a):
  q,v=s["q"],s["v"]
  acc=-3.0*q-0.2*v+a
  v=v+0.05*acc; q=q+0.05*v
  return {"q":q,"v":v},math.exp(-q*q),False
''')


def _pendulum_step(s, a):
    q, v = s["q"], s["v"]
    acc = -6.0 * math.sin(q) - 0.2 * v + a
    v += 0.05 * acc; q += 0.05 * v
    return {"q": q, "v": v}, math.exp(-(q - 1.0) ** 2), False


game("pendulum", "Driven pendulum. acc = -6.0*sin(q) - 0.2*v + a. Euler dt=0.05: v = v + 0.05*acc; q = q + 0.05*v. Observed = (q, v). reward = exp(-(q-1)^2). done = False.", None,
     _phys_init, _pendulum_step, '''import math
class WorldModel:
 def step(self,s,a):
  q,v=s["q"],s["v"]
  acc=-6.0*math.sin(q)-0.2*v+a
  v=v+0.05*acc; q=q+0.05*v
  return {"q":q,"v":v},math.exp(-(q-1.0)**2),False
''')


def _duffing_step(s, a):
    q, v = s["q"], s["v"]
    acc = q - q ** 3 - 0.1 * v + a
    v += 0.05 * acc; q += 0.05 * v
    return {"q": q, "v": v}, math.exp(-q * q), False


game("duffing", "Duffing oscillator. acc = q - q**3 - 0.1*v + a. Euler dt=0.05: v = v + 0.05*acc; q = q + 0.05*v. Observed = (q, v). reward = exp(-q^2). done = False.", None,
     _phys_init, _duffing_step, '''import math
class WorldModel:
 def step(self,s,a):
  q,v=s["q"],s["v"]
  acc=q-q**3-0.1*v+a
  v=v+0.05*acc; q=q+0.05*v
  return {"q":q,"v":v},math.exp(-q*q),False
''')


def _vdp_step(s, a):
    q, v = s["q"], s["v"]
    acc = 1.5 * (1 - q * q) * v - q + a
    v += 0.05 * acc; q += 0.05 * v
    return {"q": q, "v": v}, math.exp(-q * q), False


game("vanderpol", "Van der Pol oscillator. acc = 1.5*(1-q*q)*v - q + a. Euler dt=0.05: v = v + 0.05*acc; q = q + 0.05*v. Observed = (q, v). reward = exp(-q^2). done = False.", None,
     _phys_init, _vdp_step, '''import math
class WorldModel:
 def step(self,s,a):
  q,v=s["q"],s["v"]
  acc=1.5*(1-q*q)*v-q+a
  v=v+0.05*acc; q=q+0.05*v
  return {"q":q,"v":v},math.exp(-q*q),False
''')


def _cartpole_init(rng):
    return {"x": float(rng.uniform(-0.1, 0.1)), "xd": 0.0, "th": float(rng.uniform(-0.2, 0.2)), "thd": 0.0}


def _cartpole_step(s, a):
    x, xd, th, thd = s["x"], s["xd"], s["th"], s["thd"]
    c, sint = math.cos(th), math.sin(th)
    total = 1.1; pml = 0.05
    temp = (a + pml * thd * thd * sint) / total
    thacc = (9.8 * sint - c * temp) / (0.5 * (4 / 3 - 0.1 * c * c / total))
    xacc = temp - pml * thacc * c / total
    xd += 0.02 * xacc; x += 0.02 * xd; thd += 0.02 * thacc; th += 0.02 * thd
    done = abs(x) > 2.4 or abs(th) > 0.21
    return {"x": x, "xd": xd, "th": th, "thd": thd}, 0.5 * (c + 1.0), done


game("cartpole", "Classic cart-pole, force a in [-1,1]. Constants total=1.1, pml=0.05, g=9.8, dt=0.02. temp=(a+pml*thd*thd*sin(th))/total; thacc=(9.8*sin(th)-cos(th)*temp)/(0.5*(4/3-0.1*cos(th)*cos(th)/total)); xacc=temp-pml*thacc*cos(th)/total. Euler dt=0.02 in this order: xd+=0.02*xacc; x+=0.02*xd; thd+=0.02*thacc; th+=0.02*thd. Observed = (x, xd, th, thd). reward = 0.5*(cos(th)+1.0). done = |x|>2.4 or |th|>0.21.", None,
     _cartpole_init, _cartpole_step, '''import math
class WorldModel:
 def step(self,s,a):
  x,xd,th,thd=s["x"],s["xd"],s["th"],s["thd"]
  c,sint=math.cos(th),math.sin(th); total=1.1; pml=0.05
  temp=(a+pml*thd*thd*sint)/total
  thacc=(9.8*sint-c*temp)/(0.5*(4/3-0.1*c*c/total))
  xacc=temp-pml*thacc*c/total
  xd+=0.02*xacc; x+=0.02*xd; thd+=0.02*thacc; th+=0.02*thd
  done=abs(x)>2.4 or abs(th)>0.21
  return {"x":x,"xd":xd,"th":th,"thd":thd},0.5*(c+1.0),done
''')


def _bounce_init(rng):
    return {"y": 0.0, "v": 0.0}


def _bounce_step(s, a):
    y, v = s["y"], s["v"]
    v = v - 9.8 * 0.05
    y = y + 0.05 * v
    if y < 0:
        y = -y; v = -0.8 * v
    return {"y": y, "v": v}, 1.0 if y < 0.1 else 0.0, False


game("bounce", "A ball under gravity. Constants g=9.8, dt=0.05, restitution=0.8. Step: v = v - 9.8*0.05; y = y + 0.05*v; if y<0: y = -y; v = -0.8*v. Observed = (y, v). reward = 1.0 if y<0.1 else 0.0. done = False.", None,
     _bounce_init, _bounce_step, '''class WorldModel:
 def step(self,s,a):
  y,v=s["y"],s["v"]
  v=v-9.8*0.05; y=y+0.05*v
  if y<0: y=-y; v=-0.8*v
  return {"y":y,"v":v},1.0 if y<0.1 else 0.0,False
''')


def _swingup_init(rng):
    return {"th": math.pi + float(rng.uniform(-0.2, 0.2)), "thd": 0.0}


def _swingup_step(s, a):
    th, thd = s["th"], s["thd"]
    acc = -9.8 * math.sin(th) - 0.1 * thd + 2.0 * a
    thd += 0.05 * acc; th += 0.05 * thd
    return {"th": th, "thd": thd}, 0.5 * (math.cos(th) + 1.0), False


game("swingup", "DMC-style cartpole swing-up. acc = -9.8*sin(th) - 0.1*thd + 2.0*a. Euler dt=0.05: thd = thd + 0.05*acc; th = th + 0.05*thd. Observed = (th, thd). reward = 0.5*(cos(th)+1.0). done = False.", None,
     _swingup_init, _swingup_step, '''import math
class WorldModel:
 def step(self,s,a):
  th,thd=s["th"],s["thd"]
  acc=-9.8*math.sin(th)-0.1*thd+2.0*a
  thd=thd+0.05*acc; th=th+0.05*thd
  return {"th":th,"thd":thd},0.5*(math.cos(th)+1.0),False
''')


def _reacher_init(rng):
    return {"q1": float(rng.uniform(-1, 1)), "q2": float(rng.uniform(-1, 1)), "v1": 0.0, "v2": 0.0}


def _reacher_step(s, a):
    q1, q2, v1, v2 = s["q1"], s["q2"], s["v1"], s["v2"]
    a1 = a; a2 = -a
    v1 += 0.05 * (-2.0 * math.sin(q1) - 0.2 * v1 + a1)
    v2 += 0.05 * (-2.0 * math.sin(q2) - 0.2 * v2 + a2)
    q1 += 0.05 * v1; q2 += 0.05 * v2
    tx, ty = 1.5, 0.5
    ex = (math.cos(q1) + 0.5 * math.cos(q1 + q2) - tx) ** 2
    ey = (math.sin(q1) + 0.5 * math.sin(q1 + q2) - ty) ** 2
    return {"q1": q1, "q2": q2, "v1": v1, "v2": v2}, math.exp(-(ex + ey)), False


game("reacher", "A 2-link arm, angles q1,q2, velocities v1,v2, single torque a (+a on joint1, -a on joint2), target (1.5,0.5). Euler dt=0.05: v1+=0.05*(-2.0*sin(q1)-0.2*v1+a); v2+=0.05*(-2.0*sin(q2)-0.2*v2-a); q1+=0.05*v1; q2+=0.05*v2. Observed = (q1,q2,v1,v2). ex=(cos(q1)+0.5*cos(q1+q2)-1.5)**2; ey=(sin(q1)+0.5*sin(q1+q2)-0.5)**2; reward=exp(-(ex+ey)). done = False.", None,
     _reacher_init, _reacher_step, '''import math
class WorldModel:
 def step(self,s,a):
  q1,q2,v1,v2=s["q1"],s["q2"],s["v1"],s["v2"]
  v1+=0.05*(-2.0*math.sin(q1)-0.2*v1+a)
  v2+=0.05*(-2.0*math.sin(q2)-0.2*v2-a)
  q1+=0.05*v1; q2+=0.05*v2
  ex=(math.cos(q1)+0.5*math.cos(q1+q2)-1.5)**2
  ey=(math.sin(q1)+0.5*math.sin(q1+q2)-0.5)**2
  return {"q1":q1,"q2":q2,"v1":v1,"v2":v2},math.exp(-(ex+ey)),False
''')


TRAIN_GAMES = ["pong", "catch", "snake", "spring", "duffing", "cartpole", "swingup"]
HELD_GAMES = ["breakout", "freeway", "invaders", "maze", "flappy", "pendulum", "vanderpol", "bounce", "reacher"]


def rollout(name, n, seed=0):
    g = GAMES[name]
    rng = np.random.default_rng(seed)
    s = g["init"](rng)
    trans, rews = [], []
    for _ in range(n):
        a = int(rng.integers(0, g["actions"])) if g["actions"] else float(rng.choice(CONT))
        ns, r, done = g["step"](s, a)
        trans.append({"s": dict(s), "a": a, "next": dict(ns)})
        rews.append({"s": dict(s), "a": a, "r": float(r), "done": bool(done)})
        s = ns if not done else g["init"](rng)
    return trans, rews


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=REPO / "data" / "game_corpus")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n = 0
    out = args.out / "game_corpus.jsonl"
    frames_dir = args.out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    from codewm_rl.envs.game_render import render
    with out.open("w", encoding="utf-8") as f:
        for split, names in (("train", TRAIN_GAMES), ("held", HELD_GAMES)):
            for name in names:
                for ep in range(args.episodes):
                    trans, rews = rollout(name, args.steps, seed=args.seed + 100 * n + ep)
                    frame_paths = []
                    for t in range(min(6, len(trans))):
                        im = render(name, trans[t]["s"], 64)
                        fp = frames_dir / f"{name}_{n:03d}_{t}.png"
                        Image.fromarray(im).save(fp)
                        frame_paths.append(str(fp.relative_to(args.out)))
                    rec = {"schema": "codewm_rl.game_corpus_v1", "game": name, "split": split,
                           "spec": GAMES[name]["spec"], "actions": GAMES[name]["actions"],
                           "transitions": trans[:24], "reward_trace": rews[:24],
                           "frames": frame_paths,
                           "code": GAMES[name]["code"], "state_keys": sorted(trans[0]["s"].keys())}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
    summary = {"schema": "codewm_rl.game_corpus_v1", "n_games": len(GAMES),
               "train_games": TRAIN_GAMES, "held_games": HELD_GAMES, "n_records": n,
               "out": str(out), "elapsed_sec": time.time() - t0}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
