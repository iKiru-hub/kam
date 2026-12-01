"""Compact Figure 1 panels using the notebook's saved results, at final print size."""
from pathlib import Path
import json
import hashlib

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle


def export_panels(field, field_config, replay, replay_config, output):
    """Export the four panels; coordinates are points in the existing AI artboard.

    Only layout is adapted. Activity, weights, reconstruction and histogram bins
    are the same saved values used by Figure_1.ipynb's full-size exports.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    activity = field['activity'].numpy()
    rows = field['target_rows'].numpy()
    n_laps, lap_length = activity.shape
    events = field_config['events']
    n_inputs = field_config['net_params']['ca3_size']
    assert n_laps == field_config['n_laps']
    assert np.isin(activity, [0, 1]).all()
    assert rows.shape == (1 + len(events), n_inputs)
    purple, green, orange = '#7754a1', '#27864b', '#e58327'
    positions = dict(F1=[8, -573, 220, 140], F2=[235, -573, 350, 140],
                     G1=[4, -747, 293, 113], G2=[310, -747, 275, 113])
    exports = {}

    def new_figure(panel):
        _, _, width, height = positions[panel]
        return plt.figure(figsize=(width / 72, height / 72))

    def save(fig, panel):
        fig.canvas.draw()
        for ext in ['png', 'svg', 'pdf']:
            path = output / f'Figure_1_{panel}.{ext}'
            fig.savefig(path, dpi=300, facecolor='white')
            exports[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        plt.close(fig)

    style = {'font.family': 'DejaVu Sans', 'font.size': 7,
             'axes.labelsize': 7, 'axes.titlesize': 8,
             'xtick.labelsize': 6.3, 'ytick.labelsize': 6.3,
             'axes.linewidth': .6, 'xtick.major.width': .6,
             'ytick.major.width': .6, 'xtick.major.size': 2,
             'ytick.major.size': 2, 'axes.spines.top': False,
             'axes.spines.right': False, 'svg.fonttype': 'none',
             'pdf.fonttype': 3}
    with plt.rc_context(style):
        fig = new_figure('F1')
        ax = fig.add_axes([.13, .22, .77, .64])
        ax.set_facecolor('#faf9f7')
        # A rectangle per active run is exactly the notebook's binary raster,
        # and remains editable vector artwork when embedded in Illustrator.
        for lap, values in enumerate(activity, 1):
            edges = np.diff(np.r_[0, values, 0])
            for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                ax.add_patch(Rectangle((start-.5, lap-.5), stop-start, 1,
                                       facecolor=purple, edgecolor='none'))
        for i, (lap, time) in enumerate(field_config['events']):
            ax.scatter(time, lap, marker='*', s=45, color='#ed9b2d',
                       edgecolor='#563815', linewidth=.45, zorder=4,
                       label='Imposed IS' if i == 0 else None)
            ax.axvline(time, color='#34303b', ls=':', lw=.5, alpha=.4)
        ax.set(xlim=(-.5, lap_length-.5), ylim=(n_laps+.5, .5),
               xticks=sorted({0, lap_length//2, lap_length-1, *(t for _, t in events)}),
               yticks=sorted({1, n_laps, *(lap for lap, _ in events)}),
               xlabel='Time within lap (timesteps)', ylabel='Lap')
        ax.set_yticks(np.arange(n_laps+1)+.5, minor=True)
        ax.grid(which='minor', axis='y', color='white', lw=.3, alpha=.6)
        ax.tick_params(which='minor', left=False)
        ax.set_title('Receptive-field formation and relocation', loc='left', pad=5, fontsize=7.6)
        ax.legend(loc='upper right', frameon=False, fontsize=6, handlelength=1, borderpad=.2)
        key = fig.add_axes([.935, .35, .022, .30])
        for state, color in enumerate(['#faf9f7', purple]):
            key.add_patch(Rectangle((0, state), 1, 1, facecolor=color, edgecolor='none'))
        key.set(xlim=(0, 1), ylim=(0, 2), xticks=[], yticks=[.5, 1.5], yticklabels=['0', '1'])
        key.yaxis.tick_right()
        key.tick_params(length=0, pad=2)
        for spine in key.spines.values():
            spine.set_visible(True)
        save(fig, 'F1')

        fig = new_figure('F2')
        fig.text(.02, .96, 'Incoming CA3 synaptic weights', fontsize=8, va='top')
        weight_cmap = LinearSegmentedColormap.from_list('figure1_weights', ['#e7e3eb', purple])
        labels = ['Before induction', *(f'After pulse: t={t}' for _, t in events)]
        x = np.arange(n_inputs)
        centre = (n_inputs - 1) / 2
        segments = [[(j, 0), (centre, .72)] for j in x]
        for column, (row, label) in enumerate(zip(rows, labels)):
            ax = fig.add_axes([.025 + column*.32, .31, .29, .48])
            active = np.flatnonzero(row)
            ax.add_collection(LineCollection(segments, colors='#a7a4ad', linewidths=.15, alpha=.18))
            ax.add_collection(LineCollection([segments[j] for j in active],
                colors=weight_cmap(row[active]), linewidths=.18+.55*row[active], zorder=2))
            ax.scatter(x, np.zeros(n_inputs), marker='|', s=4, color='#d1ced5', linewidths=.3, zorder=3)
            ax.scatter(active, np.zeros(len(active)), marker='|', s=10,
                       color=weight_cmap(row[active]), linewidths=.25+.3*row[active], zorder=4)
            ax.scatter(centre, .72, s=330, facecolor='#f1eaf6', edgecolor=purple, linewidth=.8, zorder=5)
            ax.text(centre, .72, f"CA1\n{field_config['neuron']}", ha='center', va='center', fontsize=6.3, zorder=6)
            ax.set(xlim=(-4, n_inputs+3), ylim=(-.08, 1.10), yticks=[], xticks=[0, n_inputs//2, n_inputs-1])
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_position(('data', -.045))
            ax.spines['bottom'].set_color('#aaa5af')
            ax.tick_params(axis='x', labelsize=6, length=2, color='#aaa5af', pad=2)
            ax.set_title(label, fontsize=7, pad=4)
            ax.text(.98, .97, f'{len(active)} nonzero', transform=ax.transAxes,
                    ha='right', va='top', fontsize=5.8, color='#69636e')
        fig.text(.5, .17, 'CA3 neuron index (same order in all snapshots)', fontsize=6.5, ha='center')
        colorbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=weight_cmap),
                               cax=fig.add_axes([.34, .055, .32, .037]),
                               orientation='horizontal', ticks=[0, .5, 1])
        colorbar.solids.set_rasterized(False)
        colorbar.solids.set_edgecolor('face')
        colorbar.ax.tick_params(labelsize=5.8, length=1.5, pad=1)
        fig.text(.30, .0735, 'Weight', fontsize=6.3, ha='right', va='center')
        save(fig, 'F2')

        fig = new_figure('G1')
        space_size, sensory_size = replay_config['modality_sizes']
        size = space_size + sensory_size
        example_values = [replay['X'][0].numpy(), replay['decoded'][0].numpy()]
        assert all(np.isin(value, [0, 1]).all() for value in example_values)
        fig.text(.12, .96, 'Random instruction: input and immediate reconstruction', fontsize=7.5, va='top')
        for y, values, label in zip([.55, .24], example_values, ['EC-in', 'EC-out']):
            ax = fig.add_axes([.12, y, .85, .19])
            for j in np.flatnonzero(values):
                ax.add_patch(Rectangle((j-.5, 0), 1, 1,
                    facecolor=green if j < space_size else orange, edgecolor='none'))
            ax.axvline(space_size-.5, color='#66616b', lw=.6)
            ax.set(xlim=(-.5, size-.5), ylim=(0, 1), yticks=[], ylabel=label)
            ax.yaxis.label.set_rotation(0)
            ax.yaxis.label.set_verticalalignment('center')
            ax.yaxis.set_label_coords(-.075, .5)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color('#b7b2bc')
                spine.set_linewidth(.5)
            if label == 'EC-in':
                ax.set_xticks([])
                for centre, text, color in [((space_size-1)/2, f'Spatial ({space_size})', green),
                                            (space_size+(sensory_size-1)/2, f'Sensory ({sensory_size})', orange)]:
                    ax.text(centre, 1.18, text, transform=ax.get_xaxis_transform(),
                            ha='center', va='bottom', fontsize=7, color=color)
            else:
                ax.set(xticks=[0, space_size//2, space_size, space_size+sensory_size//2, size-1], xlabel='EC neuron index')
                ax.xaxis.labelpad = 2
                ax.tick_params(pad=2)
        fig.text(.12, .485, f'Input-output cosine similarity: {float(replay["cosine_replay"][0]):.3f}', fontsize=6.5)
        save(fig, 'G1')

        fig = new_figure('G2')
        ax = fig.add_axes([.12, .24, .86, .55])
        active_count = sum(replay_config['input_active'])
        bins = (np.arange(active_count+2)-.5)/active_count
        values = [replay['cosine_'+key].numpy() for key in ['replay', 'null_target_k', 'null_output_counts']]
        ax.hist(values[1], bins=bins, density=True, histtype='stepfilled', color='#b9b6be',
                alpha=.35, label=f'Null: target K ({values[1].mean():.3f})', zorder=1)
        ax.hist(values[2], bins=bins, density=True, histtype='step', color='#586777',
                ls='--', lw=.9, label=f'Null: output counts ({values[2].mean():.3f})', zorder=2)
        ax.hist(values[0], bins=bins, density=True, histtype='step', color=purple,
                lw=1.1, label=f'Random IS replay ({values[0].mean():.3f})', zorder=3)
        for scores, color in [(values[0], purple), (values[1], '#88828f')]:
            ax.axvline(scores.mean(), color=color, lw=.55, ls=':', alpha=.8)
        xmax = max(.5, np.ceil(max(v.max() for v in values)*10)/10)
        ax.set(xlim=(0, xmax), xticks=np.arange(0, xmax+.05, .1), xlabel='Input-output cosine similarity', ylabel='Probability density')
        ax.xaxis.labelpad = 2
        ax.yaxis.labelpad = 3
        ax.grid(axis='y', color='#eeebf1', lw=.4, zorder=0)
        ax.tick_params(pad=2)
        ax.legend(frameon=False, fontsize=5.9, loc='upper right', handlelength=1.5,
                  borderpad=.1, labelspacing=.2, handletextpad=.4)
        fig.text(.12, .96, f"Immediate replay: {len(replay['X']):,} sequential writes", fontsize=7.5, va='top')
        save(fig, 'G2')

    manifest = dict(panel_bounds=positions, exports=exports,
                    source_notebook='Figure_1.ipynb', source_run='runs/figure_1_rebuilt',
                    scientific_data_unchanged=True, histogram_bins=bins.tolist(),
                    nonzero_weights=np.count_nonzero(rows, axis=1).tolist(),
                    reconstruction_cosine=float(replay['cosine_replay'][0]),
                    replay_mean=float(values[0].mean()),
                    instruction_events=field_config['events'])
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    return manifest
