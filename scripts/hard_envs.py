#!/usr/bin/env python3
"""Hard (but spec-writable) environments: underactuated / long-horizon control.

These are NOT saturated (unlike the 16 easy games), so Expert Iteration / GRPO have
headroom. Same interface as build_game_corpus.GAMES entries:
  dict(name, spec, actions (None=continuous), code, init, step, max_steps)
"""

from __future__ import annotations

import math

import numpy as np


def _dp_init(rng):
    return {"th1": float(rng.uniform(-1, 1)), "th2": float(rng.uniform(-1, 1)), "w1": 0.0, "w2": 0.0}


def _dp_step(s, a):
    th1, th2, w1, w2 = s["th1"], s["th2"], s["w1"], s["w2"]
    w1 += 0.05 * (-2.0 * math.sin(th1) - 0.1 * w1 + a)
    w2 += 0.05 * (-2.0 * math.sin(th1 + th2) - 0.1 * w2)
    th1 += 0.05 * w1
    th2 += 0.05 * w2
    r = (math.cos(th1) + math.cos(th1 + th2) + 2.0) / 3.0
    return {"th1": th1, "th2": th2, "w1": w1, "w2": w2}, r, False


double_pend = dict(
    name="double_pend",
    spec=("Underactuated double pendulum, state (th1,th2,w1,w2), torque a on joint1 only. "
          "Euler dt=0.05: w1+=0.05*(-2.0*sin(th1)-0.1*w1+a); w2+=0.05*(-2.0*sin(th1+th2)-0.1*w2); "
          "th1+=0.05*w1; th2+=0.05*w2. reward=(cos(th1)+cos(th1+th2)+2.0)/3.0. done=False."),
    actions=None, init=_dp_init, step=_dp_step, max_steps=150,
    code=("import math\nclass WorldModel:\n def step(self,s,a):\n"
          "  th1,th2,w1,w2=s['th1'],s['th2'],s['w1'],s['w2']\n"
          "  w1+=0.05*(-2.0*math.sin(th1)-0.1*w1+a)\n"
          "  w2+=0.05*(-2.0*math.sin(th1+th2)-0.1*w2)\n"
          "  th1+=0.05*w1; th2+=0.05*w2\n"
          "  r=(math.cos(th1)+math.cos(th1+th2)+2.0)/3.0\n"
          "  return {'th1':th1,'th2':th2,'w1':w1,'w2':w2},r,False\n"))


def _acro_init(rng):
    return {"th1": float(rng.uniform(-1, 1)), "th2": float(rng.uniform(-1, 1)), "w1": 0.0, "w2": 0.0}


def _acro_step(s, a):
    th1, th2, w1, w2 = s["th1"], s["th2"], s["w1"], s["w2"]
    w1 += 0.05 * (-2.0 * math.sin(th1) - 0.1 * w1)
    w2 += 0.05 * (-2.0 * math.sin(th1 + th2) - 0.1 * w2 + a)
    th1 += 0.05 * w1
    th2 += 0.05 * w2
    ex = (math.cos(th1) + math.cos(th1 + th2) - 1.0) ** 2
    ey = (math.sin(th1) + math.sin(th1 + th2)) ** 2
    return {"th1": th1, "th2": th2, "w1": w1, "w2": w2}, math.exp(-(ex + ey)), False


acrobot = dict(
    name="acrobot",
    spec=("Underactuated acrobot, state (th1,th2,w1,w2), torque a on joint2 only. "
          "Euler dt=0.05: w1+=0.05*(-2.0*sin(th1)-0.1*w1); w2+=0.05*(-2.0*sin(th1+th2)-0.1*w2+a); "
          "th1+=0.05*w1; th2+=0.05*w2. ex=(cos(th1)+cos(th1+th2)-1.0)**2; "
          "ey=(sin(th1)+sin(th1+th2))**2; reward=exp(-(ex+ey)). done=False."),
    actions=None, init=_acro_init, step=_acro_step, max_steps=150,
    code=("import math\nclass WorldModel:\n def step(self,s,a):\n"
          "  th1,th2,w1,w2=s['th1'],s['th2'],s['w1'],s['w2']\n"
          "  w1+=0.05*(-2.0*math.sin(th1)-0.1*w1)\n"
          "  w2+=0.05*(-2.0*math.sin(th1+th2)-0.1*w2+a)\n"
          "  th1+=0.05*w1; th2+=0.05*w2\n"
          "  ex=(math.cos(th1)+math.cos(th1+th2)-1.0)**2\n"
          "  ey=(math.sin(th1)+math.sin(th1+th2))**2\n"
          "  return {'th1':th1,'th2':th2,'w1':w1,'w2':w2},math.exp(-(ex+ey)),False\n"))


def _swing_init(rng):
    return {"th": math.pi + float(rng.uniform(-0.2, 0.2)), "thd": 0.0}


def _swing_step(s, a):
    th, thd = s["th"], s["thd"]
    acc = -9.8 * math.sin(th) - 0.05 * thd + 1.0 * a
    thd += 0.05 * acc
    th += 0.05 * thd
    th = ((th + math.pi) % (2 * math.pi)) - math.pi
    return {"th": th, "thd": thd}, 0.5 * (math.cos(th) + 1.0), False


pend_swing = dict(
    name="pend_swing",
    spec=("Underactuated pendulum swing-up with weak torque, state (th, thd), angle wrapped to "
          "[-pi,pi]. Euler dt=0.05: acc=-9.8*sin(th)-0.05*thd+1.0*a; thd+=0.05*acc; th+=0.05*thd; "
          "th=((th+pi)%(2*pi))-pi. reward=0.5*(cos(th)+1.0). done=False."),
    actions=None, init=_swing_init, step=_swing_step, max_steps=150,
    code=("import math\nclass WorldModel:\n def step(self,s,a):\n"
          "  th,thd=s['th'],s['thd']\n"
          "  acc=-9.8*math.sin(th)-0.05*thd+1.0*a\n"
          "  thd+=0.05*acc; th+=0.05*thd\n"
          "  th=((th+math.pi)%(2*math.pi))-math.pi\n"
          "  return {'th':th,'thd':thd},0.5*(math.cos(th)+1.0),False\n"))


def _balance_init(rng):
    return {"x": float(rng.uniform(-0.1, 0.1)), "xd": 0.0, "th": float(rng.uniform(-0.3, 0.3)), "thd": 0.0}


def _balance_step(s, a):
    x, xd, th, thd = s["x"], s["xd"], s["th"], s["thd"]
    c, sint = math.cos(th), math.sin(th)
    total = 1.1; pml = 0.05
    temp = (a + pml * thd * thd * sint) / total
    thacc = (9.8 * sint - c * temp) / (0.5 * (4 / 3 - 0.1 * c * c / total))
    xacc = temp - pml * thacc * c / total
    xd += 0.02 * xacc; x += 0.02 * xd; thd += 0.02 * thacc; th += 0.02 * thd
    return {"x": x, "xd": xd, "th": th, "thd": thd}, 0.5 * (math.cos(th) + 1.0), False


cartpole_balance = dict(
    name="cartpole_balance",
    spec=("Cart-pole balance with NO termination, force a in [-1,1]. total=1.1, pml=0.05, g=9.8, "
          "dt=0.02. temp=(a+pml*thd*thd*sin(th))/total; "
          "thacc=(9.8*sin(th)-cos(th)*temp)/(0.5*(4/3-0.1*cos(th)*cos(th)/total)); "
          "xacc=temp-pml*thacc*cos(th)/total. Euler dt=0.02: xd+=0.02*xacc; x+=0.02*xd; "
          "thd+=0.02*thacc; th+=0.02*thd. Observed=(x,xd,th,thd). reward=0.5*(cos(th)+1.0). done=False."),
    actions=None, init=_balance_init, step=_balance_step, max_steps=200,
    code=("import math\nclass WorldModel:\n def step(self,s,a):\n"
          "  x,xd,th,thd=s['x'],s['xd'],s['th'],s['thd']\n"
          "  c,sint=math.cos(th),math.sin(th); total=1.1; pml=0.05\n"
          "  temp=(a+pml*thd*thd*sint)/total\n"
          "  thacc=(9.8*sint-c*temp)/(0.5*(4/3-0.1*c*c/total))\n"
          "  xacc=temp-pml*thacc*c/total\n"
          "  xd+=0.02*xacc; x+=0.02*xd; thd+=0.02*thacc; th+=0.02*thd\n"
          "  return {'x':x,'xd':xd,'th':th,'thd':thd},0.5*(c+1.0),False\n"))


HARD_ENVS = [double_pend, acrobot, pend_swing, cartpole_balance]


def hard_envs():
    return list(HARD_ENVS)


def register():
    """Register hard envs into build_game_corpus.GAMES (idempotent)."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[0]))
    import build_game_corpus as gc
    for e in HARD_ENVS:
        gc.GAMES.setdefault(e["name"], {"spec": e["spec"], "actions": e["actions"],
                                        "init": e["init"], "step": e["step"], "code": e["code"]})
    return [e["name"] for e in HARD_ENVS]


register()
