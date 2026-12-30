"""Paired replay and interventions, separate from the confirmatory data."""
import json
import sys
from run import evaluate, BASE
from score import read, WORLDS

if __name__ == '__main__':
    seed = int(sys.argv[1])
    for world in WORLDS:
        data = evaluate(seed,world,diagnostics=True)
        extra = {key:data['arms'].pop(key) for key in ['forced','margin']}
        primary = read(seed,world)
        primary['arms'].pop('routing')
        assert data == primary
        out = BASE/'diagnostics'/f'{seed}_{world}.json'
        out.write_text(json.dumps(extra,allow_nan=False))
        print(seed,world,'matched',flush=True)
