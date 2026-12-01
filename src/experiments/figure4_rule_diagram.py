"""Publication-sized schematic of the implemented base and err2 rules.

Solid arrows: CA3-to-CA1 signal. Dashed arrows: signals controlling plasticity.
The comparison node is schematic, not an additional modeled population.
"""
from pathlib import Path
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

OUT = Path(os.environ.get('KAM_PLOTS', Path(__file__).resolve().parents[2]/'runs/plots'))/'figure4plots'
INK, SECONDARY = '#222222', '#606060'
plt.rcParams.update({
    'font.family': ['Arial','DejaVu Sans'], 'font.size': 8,
    'mathtext.fontset': 'dejavusans', 'svg.fonttype': 'none',
    'pdf.fonttype': 42, 'text.color': INK,
})
fig, axes = plt.subplots(1, 2, figsize=(90/25.4, 70/25.4), facecolor='white')
fig.subplots_adjust(left=.025, right=.985, bottom=.08, top=.92, wspace=.12)
fig.text(.016, .97, 'A', fontsize=12, fontweight='bold', va='top')


def box(ax, x, y, width, height, label):
    ax.add_patch(Rectangle((x-width/2, y-height/2), width, height,
                           facecolor='white', edgecolor=INK, linewidth=.75))
    ax.text(x, y, label, ha='center', va='center', fontsize=6.5)


def arrow(ax, start, end, control=False, connection='arc3,rad=0'):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>',
        mutation_scale=8, linewidth=.75, color=SECONDARY if control else INK,
        linestyle=(0, (3, 2)) if control else '-', connectionstyle=connection))


for index, ax in enumerate(axes):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    ax.text(.5, .95, 'Rule 1\nInstruction-driven' if index == 0 else
            'Rule 2\nError-driven', ha='center', va='top', fontsize=6.5)
    box(ax, .5, .74, .56, .16, 'EC instruction  $s_i$')
    box(ax, .14, .23, .23, .18, 'CA3  $x_j$')
    box(ax, .86, .23, .23, .18, 'CA1  $y_i$')
    arrow(ax, (.255, .23), (.745, .23))
    ax.plot(.5, .23, 'o', markersize=3.8, color=INK)
    ax.text(.5, .11, 'Plastic synapse  $w_{ij}$', ha='center', va='top', fontsize=6.5)
    if index == 0:
        arrow(ax, (.5, .66), (.5, .25), control=True)

    else:
        # Computational comparison, not an additional neural population.
        box(ax, .5, .47, .34, .18, 'Instruction\n− response')
        arrow(ax, (.5, .66), (.5, .56), control=True)
        ax.text(.53, .60, '+', fontsize=9, va='center')
        # Orthogonal return path keeps the response distinct from the output.
        ax.plot([.86, .86, .70], [.32, .47, .47],
                color=SECONDARY, linewidth=.75, linestyle=(0, (3, 2)))
        arrow(ax, (.70, .47), (.67, .47), control=True)
        ax.text(.71, .51, '−', fontsize=10, ha='center', va='bottom')
        ax.text(.85, .56, 'Response', color=SECONDARY, fontsize=6.5,
                ha='center', va='bottom')
        arrow(ax, (.5, .38), (.5, .25), control=True)
        ax.text(.53, .355, 'Mismatch', color=INK, fontsize=6.5, va='center')

OUT.mkdir(parents=True, exist_ok=True)
for extension in ['png', 'svg', 'pdf']:
    fig.savefig(OUT / f'plot_a_concept.{extension}', dpi=600, facecolor='white')
plt.close(fig)
