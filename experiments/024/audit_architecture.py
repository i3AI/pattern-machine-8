"""Which PM8 implementations does 024 actually execute, including comparisons?"""
import json
import sys
from pathlib import Path
import numpy as np
from run import BASE,DOMAINS,SEEDS,records,path


def trace(seed,d):
    seen={}
    def profile(frame,event,arg):
        name=frame.f_globals.get('__name__','')
        if event=='call' and name.startswith('pm8.') and '<' not in frame.f_code.co_qualname:
            seen.setdefault(name,set()).add(frame.f_code.co_qualname)
    old=sys.getprofile()
    try:
        sys.setprofile(profile)
        result=records(seed,d)
    finally:
        sys.setprofile(old)
    with np.load(path(seed,d)) as archive:
        for key,array in result.items():
            np.testing.assert_array_equal(array,archive[key])
    return {module:sorted(entries) for module,entries in sorted(seen.items())}


if __name__=='__main__':
    # One full lifetime per direction. File import alone does not count.
    seed=SEEDS[0]
    observed={d:trace(seed,d) for d in DOMAINS}
    assert observed['pitch']==observed['motion']
    data=dict(seed=seed,directions=list(DOMAINS),calls_including_controls=observed['pitch'])
    dest=BASE/'architecture.json'
    if '--check' in sys.argv:
        assert json.loads(dest.read_text())==data
    else:
        dest.write_text(json.dumps(data,indent=2)+'\n')
    print('Verified both lifetimes. Observed:',', '.join(observed['pitch']))
