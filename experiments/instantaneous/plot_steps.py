"""Instantaneous and aligned block costs, no temporal smoothing.

Style adapted from Chen Liu figures4papers, scientific-figure-making,
b709de17da7e8f9a72e51a5de5bced924a01eeab, CC BY-NC4.0.
https://github.com/ChenLiu-1996/figures4papers
"""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
BLUE = '#0F4D92'
RED = '#B64342'


def apply_publication_style():
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
                         'font.size': 13, 'axes.titlesize': 13, 'axes.labelsize': 13, 'legend.fontsize': 12,
                         'axes.linewidth': 1.5, 'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none', 'mathtext.fontset': 'dejavusans',
                         'xtick.labelsize': 11, 'ytick.labelsize': 11, 'savefig.facecolor': 'white'})


def finalize_figure(fig, name, rect):
    fig.tight_layout(pad=1.3, rect=rect)
    (ROOT/'generated'/'figures').mkdir(parents=True, exist_ok=True)
    for fmt in ['pdf', 'svg', 'png']:
        fig.savefig(ROOT/'generated'/'figures'/f'{name}.{fmt}',
                    dpi=300, bbox_inches='tight', pad_inches=.07)
    plt.close(fig)


def draw(ax, x, data, mean=True):
    for j, (label, color, style, mark) in enumerate([(r'Replan every step, $h=1$', RED, '--', 's'),
                                                    (r'Execute two actions, $h=2$', BLUE, '-', 'o')]):
        if mean:
            samples = data[:, j]
            m = samples.mean(axis=0)
            half = student_t.ppf(.975, len(samples)-1)*samples.std(axis=0, ddof=1)/np.sqrt(len(samples))
            ax.fill_between(x, m-half, m+half, color=color, alpha=.18, linewidth=0)
        else:
            m = data[:, j]
        ax.plot(x, m, label=label, color=color, ls=style, lw=1.8,
                marker=mark, markersize=2.6, markeredgewidth=0)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(bottom=0)
    ax.grid(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recomputed', action='store_true',
                        help='Plot the full replay produced by analyze_steps.py.')
    args = parser.parse_args()
    data = ROOT / ('generated' if args.recomputed else 'data')
    apply_publication_style()
    datasets = [np.load(data/f'steps_case{i}.npz') for i in range(2)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.0))
    for i, z in enumerate(datasets):
        t = np.arange(60)
        draw(axes[0, i], t, z['stage_cluster_mean'][:, :, :60], mean=True)
        draw(axes[1, i], t, z['example_stage_cost'][:60], mean=False)
        e = ['0', '1/3'][i]
        axes[0, i].set_title('Mean across trials'+r', $e='+e+'$', pad=9)
        axes[1, i].set_title('One paired trajectory'+r', $e='+e+'$', pad=9)
        axes[0, i].set_ylabel('Mean instantaneous cost')
        axes[1, i].set_ylabel('Realized instantaneous cost')
        for row in range(2):
            axes[row, i].set_xlabel(r'Physical step $t$')
            axes[row, i].set_xticks([0, 10, 20, 30, 40, 50])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=2, columnspacing=2)
    finalize_figure(fig, 'instantaneous_cost', rect=(0, 0, 1, .93))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, z in enumerate(datasets):
        # Both controllers are charged over identical two physical steps.
        b = z['example_stage_cost'][:60].reshape(30, 2, 2).mean(axis=1)
        draw(axes[i], np.arange(30), b, mean=False)
        axes[i].set_title('One paired trajectory'+r', $e='+['0', '1/3'][i]+'$', pad=9)
        axes[i].set_xlabel(r'Two step interval $k$')
        axes[i].set_ylabel('Cost per step within interval')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=2, columnspacing=2)
    finalize_figure(fig, 'aligned_interval_cost', rect=(0, 0, 1, .88))


if __name__ == '__main__':
    main()
