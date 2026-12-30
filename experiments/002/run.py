"""Run a paired lifetime. Use PYTHONPATH=. from the PM8 root."""
import copy
import json
import sys
import time

import numpy as np
from pm8.world import B, COUNT, make
from pm8.unit import Unit, quant, bias, ridge, H, W
from pm8.tracking import Tracker, STEP, design, feedback, fit_history, fit_down
from oracle import BASE, START, END, CAL

N = COUNT*B
CUT = 20*B
ARMS = ['anchor','routing','local','feedback','shuffled']


def inputs(x,ports,sl,k,left,right):
    core = x[sl,[0,1] if k == 0 else [3,2]].reshape(len(x[sl]),8) if k < 2 else left
    return core, ports(k,sl,x[sl,2-k] if k < 2 else right)


def selected(unit,p):
    return p[:,unit.pick] if unit.pick >= 0 else np.zeros_like(p[:,0])


def baseline(x,ports):
    cells = [Unit('anchor') for _ in range(3)]
    h = [np.empty((N,2)) for _ in cells]
    picks = np.empty((N,3),dtype=int)
    y = np.empty((N,2))
    for j in range(COUNT):
        sl = slice(j*B,(j+1)*B)
        data = []
        for k,unit in enumerate(cells):
            a,p = inputs(x,ports,sl,k,h[0][sl],h[1][sl])
            data.append((a,p))
            picks[sl,k] = unit.pick
            h[k][sl], future = unit.emit(a,p)
            if k == 2:
                h[1][sl] = selected(unit,p)
                y[sl] = future
        for unit,pair in zip(cells,data):
            unit.update(*pair)
        if j == 19:
            calibration = copy.deepcopy(cells)
    return calibration,h,y,picks


def track(x,ports,calibration,history,adapt,seed,diagnostic=None):
    units = [Tracker(c,adapt,2. if diagnostic=='margin' else 1.) for c in calibration]
    rng = np.random.default_rng(seed+90000)
    h = [np.zeros_like(a) for a in history]
    for u,v in zip(h,history):
        u[:CUT] = v[:CUT]
    picks = np.empty((N,3),dtype=int)
    arms = [diagnostic] if diagnostic else (['local','feedback','shuffled'] if adapt else ['routing'])
    codes = {key: h[2].copy() for key in arms}
    forecasts = {key: np.zeros_like(h[2]) for key in arms}
    last_prior = None
    for j in range(20,COUNT):
        start = j*B
        window = slice(start-W,start)
        block = slice(start,start+B)
        forecast = fit_history(h[2][window])
        if adapt and not diagnostic:
            prior_map, decoders = fit_down([a[window] for a in h])
        rotations = []
        for t in range(start,start+B,STEP):
            sl = slice(t,t+STEP)
            rotations.append(units[2].rotation)
            for k,unit in enumerate(units):
                a,p = inputs(x,ports,sl,k,h[0][sl],h[1][sl])
                if k == 2 and diagnostic == 'forced':
                    # Oracle intervention only. Supply the correct lower message
                    # for every tick, even if a change falls within this chunk.
                    p = np.repeat(h[1][sl,None,:],3,axis=1)
                    unit.pick = 0
                picks[sl,k] = unit.pick
                h[k][sl] = unit.emit(a,p)
                if k == 2:
                    # Preserve only the observed right message for the inverse fit.
                    h[1][sl] = selected(unit,p)
                unit.update(a,p)
        codes[arms[0]][block] = h[2][block]
        if adapt and not diagnostic:
            # Vectorized causal prior at t uses t-6 through t-1. Each rotation
            # below is the one in effect BEFORE processing its 64-tick chunk.
            prior = design(h[2][start-6:start+B-1]) @ prior_map
            if last_prior is None:
                last_prior = design(h[2][start-STEP-6:start-1]) @ prior_map
            shuffled = np.empty_like(prior)
            for i in range(0,B,STEP):
                shuffled[i:i+STEP] = last_prior[rng.permutation(STEP)]
                last_prior = prior[i:i+STEP]
            for key,q in [('feedback',prior),('shuffled',shuffled)]:
                pair = feedback([v[block] for v in h[:2]],q,decoders,units)
                aligned = np.column_stack(pair).reshape(-1,STEP,4) @ np.asarray(rotations)
                codes[key][block] = quant(units[2].project(aligned.reshape(B,4)))
        for key in arms:
            forecasts[key][block] = design(codes[key][start-5:start+B]) @ forecast
    return codes,forecasts,picks


def evaluate(seed,challenge,diagnostics=False):
    x,routes,ports,truth = make(seed,challenge)
    cal,h,y,picks = baseline(x,ports)
    target = truth[2][H:N+H]
    reader = ridge(bias(h[2][CAL]),truth[2][CAL])
    turns = np.flatnonzero(np.diff(np.sign(np.diff(np.unwrap(np.arctan2(*truth[2].T[::-1]))))))+2
    turns = turns[(turns>=START)&(turns<END)]
    mask = np.zeros(N,dtype=bool)
    for t in turns:
        mask[t:t+24] = True
    examples = np.arange(CUT+800,N,B)
    out = dict(seed=seed,challenge=challenge,turns=turns.tolist(),turn_ticks=int(mask.sum()),
               sensors=x[examples].tolist(),targets=target[examples].tolist(),arms={})

    def score(key,code,pred,choice):
        actual = bias(pred[CUT:]) @ reader
        now = bias(code[CUT:]) @ reader
        loss = ((actual-target[CUT:])**2).sum(axis=1)
        err = ((now-truth[2][CUT:N])**2).sum(axis=1)
        valid = choice[CUT:]==np.column_stack(routes)[CUT:N]
        moving = slice(START-CUT,END-CUT)
        out['arms'][key] = dict(
            future=loss.reshape(-1,B).mean(1).tolist(),
            current=err.reshape(-1,B).mean(1).tolist(),
            correct=valid.reshape(-1,B,3).mean(1).tolist(),
            chunks=loss[moving].reshape(-1,STEP).mean(1).tolist(),
            motion_route=valid[moving].mean(0).tolist(),
            after_turn=float(loss[mask[CUT:]].mean()),
            codes=code[examples].tolist(),pred=actual[examples-CUT].tolist())
    score('anchor',h[2],y,picks)
    tests = [(False,None),(True,None)] if not diagnostics else [(True,None),(True,'forced'),(True,'margin')]
    for adapt,diagnostic in tests:
        codes,preds,choices = track(x,ports,cal,h,adapt,seed,diagnostic)
        if diagnostic == 'forced':
            choices[CUT:,2] = routes[2][CUT:N]
        for key in codes:
            score(key,codes[key],preds[key],choices)
    return out


if __name__=='__main__':
    seed = int(sys.argv[1])
    for challenge in ('drift','reverse'):
        dest = BASE/'runs'/f'{seed}_{challenge}.json'
        if dest.exists():
            continue
        t = time.monotonic()
        result = evaluate(seed,challenge)
        dest.write_text(json.dumps(result,allow_nan=False))
        print(seed,challenge,round(time.monotonic()-t,1),flush=True)
