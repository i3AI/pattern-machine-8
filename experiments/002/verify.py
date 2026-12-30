"""Audit saved pairs, causality in the fast code and parity with 001."""
import numpy as np
import json
from experiment import run as original
from pm8.unit import features,code
from run import BASE, N, CUT, START, END, B, H, make, baseline, track, Tracker, ARMS
from score import read, SEEDS, WORLDS


def verify_streams():
    ts = np.arange(CUT+800,N,B)
    for s in SEEDS:
        primary = read(s,'drift')
        control = read(s,'oracle')
        for name in WORLDS:
            d = read(s,name)
            assert d['seed']==s and d['challenge']==name and list(d['arms'])==ARMS
            x,r,_,truth = make(s,name)
            assert np.array_equal(d['sensors'],x[ts]) and np.array_equal(d['targets'],truth[2][ts+H])
            assert primary['targets']==d['targets']
            assert primary['sensors'][:32]==d['sensors'][:32]
            assert primary['sensors'][32:52]!=read(s,'reverse')['sensors'][32:52]
            u = truth[2]
            direction = np.sign(u[:-1,0]*u[1:,1]-u[:-1,1]*u[1:,0])
            turns = [i for i in range(START,END) if direction[i-1]!=direction[i-2]]
            assert turns==d['turns']
            assert d['turn_ticks']==len({i+j for i in turns for j in range(24)})
            assert d['arms']['local']['correct']==d['arms']['feedback']['correct']==d['arms']['shuffled']['correct']
            extra = json.loads((BASE/'diagnostics'/f'{s}_{name}.json').read_text())
            assert extra['forced']['motion_route'][2]==1
            for k,v in {**d['arms'],**extra}.items():
                for field in ['pred','future','codes','current','correct','chunks','after_turn']:
                    assert np.isfinite(v[field]).all()
                assert len(v['chunks'])==256 and len(v['future'])==len(v['codes'])==76
                if k in ARMS:
                    assert v['pred'][:32]==primary['arms'][k]['pred'][:32]
                assert np.all(np.square(np.array(v['pred'])-d['targets']).sum(1) <= B*np.array(v['future'])+1e-8)
            for key,c in control.items():
                assert np.array_equal([q[3] for q in c['examples']],d['targets'])
                assert len(c['blocks'])==96
    print('40 stream pairs and diagnostics checked, including all stored sensors, turns and targets.')


def causal_check():
    s = 80200
    x,r,p,truth = make(s)
    cells,h,y,picks = baseline(x,p)
    for cell in cells:
        a = cell.data(cell.x,cell.ports)
        np.testing.assert_allclose(Tracker(cell,True).project(a),code(features(a),cell.f),atol=1e-10)
    old=original(s,'anchor')
    data=read(s,'drift')['arms']['anchor']
    np.testing.assert_allclose(data['future'],[row['future'] for row in old[20:]],atol=1e-10)
    np.testing.assert_allclose(data['pred'],[row['example'][2] for row in old[20:]],atol=1e-10)
    t = START+2390
    alt = x.copy()
    alt[t:] = -0.25
    for adaptive,diagnostic in [(False,None),(True,None),(True,'margin')]:
        codes,forecasts,_ = track(x,p,cells,h,adaptive,s,diagnostic)
        other,outputs,_ = track(alt,p,cells,h,adaptive,s,diagnostic)
        for k in codes:
            assert np.array_equal(codes[k][CUT:t],other[k][CUT:t])
            assert np.array_equal(forecasts[k][CUT:t],outputs[k][CUT:t])
            assert not np.array_equal(forecasts[k][t:],outputs[k][t:])
    print('Original 001 baseline, quadratic projection parity and causal prefix checks passed.')


if __name__=='__main__':
    import sys
    if '--streams' not in sys.argv:
        causal_check()
    if '--causal' not in sys.argv:
        verify_streams()
