"""Replot the eight manuscript panels from losslessly preserved final data."""
from pathlib import Path
import argparse
import json
import os
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'btsp-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
from .figure1_illustrator import export_panels as export_figure1
from .figure2_illustrator import export_panels as export_figure2

ROOT = Path(__file__).resolve().parents[2] / 'results' / 'binary'


def export_input(lap, config, timestep, output):
    """Same binary example and minimal layout as final Figure_1.ipynb panel E."""
    example = lap[timestep]
    sizes = config['modality_sizes']
    assert example.shape == (sum(sizes),)
    assert np.isin(example.numpy(), [0, 1]).all()
    assert [int(part.sum()) for part in example.split(sizes)] == config['input_active']
    style = {'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
             'svg.fonttype': 'none', 'figure.dpi': 130}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(4., 1.8))
        for y, part, title in zip([.62, .12], example.split(sizes), ['space', 'sensory']):
            ax = fig.add_axes([.035, y, .93, .15])
            values = part.numpy()
            for j in np.flatnonzero(values):
                ax.add_patch(Rectangle((j-.5, 0), 1, 1, facecolor='black', edgecolor='none', antialiased=False))
            ax.add_patch(Rectangle((-.5, 0), len(values), 1, facecolor='none', edgecolor='black', linewidth=.85))
            ax.set(xlim=(-.5, len(values)-.5), ylim=(-.025, 1.025))
            ax.axis('off')
            ax.set_title(title, fontsize=15, fontfamily='DejaVu Sans', color='black', pad=7)
        for ext in ['png', 'svg', 'pdf']:
            fig.savefig(output/f'Figure_1_E.{ext}', dpi=300)
        plt.close(fig)


def run(output=None, data_path=None):
    output = Path(output) if output else ROOT/'Reproduced_panels'
    data_path = Path(data_path) if data_path else ROOT/'panel_data.pt'
    # Protect the supplied, manuscript-matched exports from accidental replacement.
    output = output.resolve()
    if output == ROOT/'Figures' or ROOT/'Figures' in output.parents:
        raise ValueError('Choose a new output directory; keep Figures/ as the reference export.')
    data = torch.load(data_path, map_location='cpu', weights_only=True)
    config = json.loads((ROOT/'configs.json').read_text())
    f1, f2 = output/'Figure_1', output/'Figure_2'
    f1.mkdir(parents=True, exist_ok=True)
    f2.mkdir(parents=True, exist_ok=True)
    assert torch.equal(data['random']['X'], data['encoder']['X'])
    export_input(data['input_lap'], config['random'], config['field']['events'][0][1], f1)
    m1 = export_figure1(data['field'], config['field'], data['random'], config['random'], f1)
    m2 = export_figure2(data['encoder'], data['retention'], f2, config['encoder'])
    checks = dict(
        generated_panels=['1E','1F1','1F2','1G1','1G2','2B','2C','2D'],
        figure1_random_mean=m1['replay_mean'],
        figure1_first_example=m1['reconstruction_cosine'],
        figure1_nonzero_weights=m1['nonzero_weights'], **m2['checks'])
    (output/'checks.json').write_text(json.dumps(checks, indent=2)+'\n')
    print(json.dumps(checks, indent=2))
    print('Panels written to', output)
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='New output directory; defaults to Reproduced_panels/')
    parser.add_argument('--data', type=Path, help='Optional recomputed panel_data.pt')
    args = parser.parse_args()
    run(args.out, args.data)
