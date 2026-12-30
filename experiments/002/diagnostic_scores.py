from score import BASE, read, WORLDS, SEEDS, metrics, interval
import json
import numpy as np

def extra(s,world):
    return json.loads((BASE/'diagnostics'/f'{s}_{world}.json').read_text())

if __name__=='__main__':
    summary={}
    for world in WORLDS:
        rows = [extra(s,world) for s in SEEDS]
        summary[world]={}
        for arm in ['forced','margin']:
            ms=[metrics(r[arm]) for r in rows]
            result={k:np.mean([v[k] for v in ms]) for k in ms[0]}
            result['failures']=[s for s,v in zip(SEEDS,ms) if not v['passed']]
            result['gain']=interval([metrics(read(s,world)['arms']['local'])['motion']-v['motion'] for s,v in zip(SEEDS,ms)])
            summary[world][arm]=result
            print(world,arm,{k:round(v,5) if not isinstance(v,list) else v for k,v in result.items()})
    (BASE/'diagnostic_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
