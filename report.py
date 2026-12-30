"""Render Experiment 001 from archived measurements, then refresh the notebook."""
import csv
import json
from html import escape
from pathlib import Path
from statistics import mean
from string import Template

from build_index import build

BASE = Path(__file__).resolve().parent / 'experiments/001'
NAMES = dict(anchor='First + recent', recent='Recent only', aligned='Previous fit',
             naive='No alignment', wire='Wiring only', anchorfreeze='Frozen')
SEEDS = range(80100, 80120)
STEADY = ['pre', 'route', 'changed', 'returning']


def read(name):
    return json.loads((BASE / name).read_text(encoding='utf-8'))


def rows(values):
    return '\n'.join('<tr><th scope="row">' + escape(name) + '</th>' +
                     ''.join(f'<td>{escape(str(v))}</td>' for v in data) + '</tr>'
                     for name, *data in values)


def thumbnail(summary):
    """Plot measured mean errors in four settled windows."""
    marks = []
    for i, (key, title) in enumerate(zip(STEADY, ['Initial', 'Rewired', 'Rotated', 'Returned'])):
        x = 78 + 108*i
        marks.append(f'<text x="{x}" y="233" text-anchor="middle">{title}</text>')
        for arm, shift, color in [('anchor', -26, '#006e6a'), ('recent', 2, '#b84425')]:
            v = summary[arm][key+'_future']
            height = v*69
            marks.append(f'<rect x="{x+shift}" y="{210-height:.2f}" width="24" height="{height:.2f}" fill="{color}"/>')
            if i == 3:
                label_x = x + shift + (4 if arm == "anchor" else 12)
                marks.append(f'<text x="{label_x}" y="{202-height:.2f}" text-anchor="middle" fill="{color}">{v:.3f}</text>')
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 480 252" width="480" height="252" role="img">
<title>Mean forecast error in settled periods. On return, first and recent references score 0.247 versus 1.975 with recent alone.</title>
<rect width="480" height="252" rx="5" fill="#f5f8f6"/>
<g font-family="Helvetica,Arial,sans-serif" font-size="14" fill="#122e38">
<text x="18" y="26" font-weight="bold" font-size="16">Mean forecast error · lower is better</text>
<rect x="18" y="40" width="12" height="12" fill="#006e6a"/><text x="37" y="51">First + recent</text>
<rect x="150" y="40" width="12" height="12" fill="#b84425"/><text x="169" y="51">Recent only</text>
<path d="M28 72H463M28 141H463M28 210H463" stroke="#b8cdc6"/>
<text x="10" y="77">2</text><text x="10" y="146">1</text><text x="10" y="215">0</text>
{''.join(marks)}</g></svg>'''


def measurements():
    # Retain the example at tick 800 of each scored block. Sensor readings and
    # targets are shared across methods. Rounding is for the display copy only.
    def vector(values):
        return [round(x, 6) for x in values]

    streams = {}
    for seed in SEEDS:
        runs = {a: read(f'runs/{seed}_drift_{a}.json') for a in NAMES}
        stream = []
        for j in range(20, 96):
            sensors, _, _, target = runs['anchor'][j]['example']
            models = {}
            for arm, run in runs.items():
                r = run[j]
                x, codes, prediction, truth = r['example']
                assert r['block'] == j and x == sensors and truth == target
                models[arm] = dict(error=round(r['future'], 6),
                                   code=vector(codes[2]), prediction=vector(prediction))
            stream.append(dict(sensors=list(map(vector, sensors)), target=vector(target),
                               models=models, refit=round(runs['anchor'][j]['refit'], 6)))
        streams[seed] = stream
    return streams


def render():
    summary = read('summary.json')
    diag = read('diagnostics.json')
    with (BASE / 'timeline.csv').open() as source:
        timeline = list(csv.DictReader(source))
    averages = {a: [float(r['future']) for r in timeline
                    if r['arm'] == a and int(r['block']) >= 20] for a in NAMES}
    averages['refit'] = [float(r['refit']) for r in timeline
                         if r['arm'] == 'anchor' and int(r['block']) >= 20]
    streams = measurements()
    for method, curve in averages.items():
        assert len(curve) == 76
        for j, point in enumerate(curve):
            measured = mean(s[j]['refit'] if method == 'refit' else s[j]['models'][method]['error']
                            for s in streams.values())
            assert abs(point - measured) < 1e-6

    def errors(arm, windows):
        return [f"{summary[arm][key + '_future']:.3f}" for key in windows]

    steady = rows([name, *errors(a, STEADY), f"{round(summary[a]['stable']*20)}/20"]
                  for a, name in NAMES.items())
    transitions = rows([name, *errors(a, ['first', 'second', 'third', 'all']),
                        f"{round(summary[a]['uninterrupted']*20)}/20"] for a, name in NAMES.items())
    interventions = rows([label, f"{d['late_move_correct2']:.1%}",
                          f"{d['late_move_accessible']:.3f}", f"{d['late_move_future']:.3f}"]
                         for a, label in [('drift', 'Full challenge'), ('static', 'Rewiring alone'),
                                          ('ordered', 'Rotation, fixed wiring order'),
                                          ('forced', 'Rotation, correct upper input supplied')]
                         for d in [diag[a]])
    assert summary['anchor']['failed_seeds'] == [80116]
    assert all(v['uninterrupted'] == 0 for v in summary.values())
    assert all(summary[a]['stable'] == 0 for a in NAMES if a != 'anchor')
    payload = json.dumps(dict(names=NAMES, means=averages, runs=streams),
                         separators=(',', ':'), allow_nan=False)
    template = Template((BASE / 'report.html.in').read_text(encoding='utf-8'))
    html = template.substitute(steady=steady, transitions=transitions,
                               interventions=interventions, data=payload)
    (BASE / 'plots').mkdir(exist_ok=True)
    (BASE / 'plots/thumb.svg').write_text(thumbnail(summary), encoding='utf-8')
    (BASE / 'report.html').write_text(html, encoding='utf-8')
    build()


if __name__ == '__main__':
    render()
