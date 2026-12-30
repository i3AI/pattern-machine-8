"""Exact lower-message intervention, keeping the 001 parent intact."""
import json
import sys
from pathlib import Path
import numpy as np
from pm8.unit import Unit, ridge, bias, H
from pm8.world import make, B, COUNT

BASE = Path(__file__).resolve().parent
START = 44*B + 317
END = START + 16*B
CAL = slice(16*B,20*B)


def oracle(seed, order):
    _, routes, ports, truth = make(seed, order)
    parent = Unit('anchor')
    recorded = []
    for j in range(COUNT):
        sl = slice(j*B, (j+1)*B)
        left = truth[0][sl]
        candidates = ports(2, sl, truth[1][sl])
        z, future = parent.emit(left, candidates)
        recorded.append((z, future, (routes[2][sl] == parent.pick)))
        parent.update(left, candidates)
    z, y, right = map(np.concatenate, zip(*recorded))
    reader = ridge(bias(z[CAL]), truth[2][CAL])
    pred = bias(y) @ reader
    target = truth[2][H:COUNT*B+H]
    loss = ((pred-target)**2).sum(1)
    return dict(moving=loss[START:END].mean(), all=loss[20*B:].mean(),
                correct=right[START:END].mean(), blocks=loss.reshape(-1,B).mean(1).tolist(),
                examples=[[truth[0][t].tolist(),truth[1][t].tolist(),pred[t].tolist(),target[t].tolist()]
                          for t in range(20*B+800,COUNT*B,B)])


if __name__ == '__main__':
    seed = int(sys.argv[1])
    data = {k:oracle(seed,k) for k in ['ordered','drift']}
    (BASE/'runs'/f'{seed}_oracle.json').write_text(json.dumps(data,allow_nan=False))
    print(seed,*(round(v['moving'],4) for v in data.values()))
