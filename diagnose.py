from verify import raw
from analyze import *
def diagnostics():
    groups={};rows=[]
    for variant in ('drift','static','ordered','forced'):
        q=[stats(raw(seed,variant=variant)) for seed in range(80100,80120)]
        groups[variant]={k:float(np.mean([v[k] for v in q])) for k in q[0] if 'recovery' not in k}
        rows.extend(dict(seed=j,variant=variant,**v) for j,v in enumerate(q,80100))
    export(base/'diagnostics.csv',rows)
    (base/'diagnostics.json').write_text(json.dumps(groups,indent=2))
    return groups
if __name__=='__main__':
    for v,g in diagnostics().items():
        print(v,{k:round(g[k],4) for k in ('stable','uninterrupted','first_future','second_future','third_future','moving_future','late_move_future','late_move_current','late_move_correct0','late_move_correct1','late_move_correct2','late_move_accessible','late_move_refit','all_future')})
    q=stats(raw(80116));print({k:q[k] for k in ['route_future','returning_current','returning_future','returning_refit','returning_accessible']})
def probe_stats():
    a=[json.loads((base/'diagnostic'/f'{i}_probe.json').read_text()) for i in range(80100,80120)]
    out={w:{k:float(np.mean([r[k] for v in a for r in v if s<=r['block']<e])) for k in ('now','future','refit','half')} for w,(s,e) in windows.items()}
    (base/'probe_summary.json').write_text(json.dumps(out,indent=2))
    return out
if __name__=='__main__':print(probe_stats()['late_move'])
