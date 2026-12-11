"""Generate the result plots for the user manual.

Runs the solver with the default inputs (and once more with the bow shock
turned off) and saves 300 dpi PNGs to manual/latex/figures/.

Usage (from the project folder or anywhere):
    python manual/make_figures.py            # default step size from Params
    python manual/make_figures.py --h 0.005  # coarser step, faster
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from plot_nozzle import plot_nozzle  # noqa: E402
from solver import Params, solve     # noqa: E402

OUT = Path(__file__).resolve().parent / 'latex' / 'figures'
DPI = 300
PARTICLES = ['D10', 'D50', 'D90']

plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'legend.fontsize': 10,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'lines.linewidth': 1.6,
})


def mark_locations(ax, r):
    """Thin vertical lines at the nozzle exit and the bow shock."""
    ax.axvline(r.x[r.exit_index], color='0.5', ls='--', lw=0.9)
    ax.text(r.x[r.exit_index], 1.01, 'exit', transform=ax.get_xaxis_transform(),
            ha='center', va='bottom', fontsize=9, color='0.35')
    if r.shock_index is not None:
        ax.axvline(r.x[r.shock_index], color='0.5', ls=':', lw=0.9)
        ax.text(r.x[r.shock_index], 1.01, 'shock', transform=ax.get_xaxis_transform(),
                ha='right', va='bottom', fontsize=9, color='0.35')


def new_axes():
    fig, ax = plt.subplots(figsize=(7, 4.2), layout='constrained')
    return fig, ax


def finish(fig, ax, r, ylabel, name, legend=True):
    ax.set_xlabel('Axial position [mm]')
    ax.set_ylabel(ylabel)
    ax.set_xlim(r.x[0], r.x[-1])
    ax.grid(True, alpha=0.3)
    mark_locations(ax, r)
    if legend:
        ax.legend(loc='best', framealpha=0.9)
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)
    print(f'  saved {name}')


def plot_gas_and_particles(r, key_gas, key_par, ylabel, name, zoom_mm=None):
    """zoom_mm: if given, add an inset of the last zoom_mm before the substrate."""
    fig, ax = new_axes()
    curves = [('Gas', key_gas(r), {'color': 'k'})]
    curves += [(f'Particle {n} ({r.particles[n]["dp"] * 1e6:g} µm)',
                r.particles[n][key_par], {}) for n in PARTICLES]
    for label, y, kw in curves:
        ax.plot(r.x, y, label=label, **kw)
    if zoom_mm:
        ins = ax.inset_axes([0.70, 0.07, 0.27, 0.36])
        for label, y, kw in curves:
            ins.plot(r.x, y, **kw)
        ins.set_xlim(r.x[-1] - zoom_mm, r.x[-1])
        ins.set_ylim(0, None)
        ins.set_title(f'last {zoom_mm:g} mm', fontsize=9, pad=3)
        ins.tick_params(labelsize=8)
        ins.grid(True, alpha=0.3)
        if r.shock_index is not None:
            ins.axvline(r.x[r.shock_index], color='0.5', ls=':', lw=0.9)
        ax.indicate_inset_zoom(ins, edgecolor='0.4')
        ax.legend(loc='lower center', bbox_to_anchor=(0.42, 0.02), framealpha=0.9)
        finish(fig, ax, r, ylabel, name, legend=False)
    else:
        finish(fig, ax, r, ylabel, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--h', type=float, default=None,
                    help='step size in mm (default: Params().h)')
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    p = Params() if args.h is None else replace(Params(), h=args.h)
    print(f'Solving with defaults (h = {p.h:g} mm, bow shock on)...')
    r = solve(p, verbose=False)

    # Nozzle geometry (same resolution choice as the app)
    # plot_nozzle draws at true scale; stretch the radius so the shape is visible
    fig, ax = plt.subplots(figsize=(7, 2.8), layout='constrained')
    plot_nozzle(r.nozzle_geometry, max(p.h, (r.x[-1] - r.x[0]) / 2000), ax=ax)
    ax.set_title('')
    ax.axis('on')
    ax.set_aspect('auto')
    ax.set_ylim(-6, 6)
    mark_locations(ax, r)
    ax.set_xlabel('Axial position [mm]')
    ax.set_ylabel('Radius [mm]')
    ax.set_xlim(r.x[0], r.x[-1])
    ax.grid(True, alpha=0.3)
    fig.savefig(OUT / 'nozzle.png', dpi=DPI)
    plt.close(fig)
    print('  saved nozzle.png')

    fig, ax = new_axes()
    ax.plot(r.x, r.M, color='k')
    finish(fig, ax, r, 'Mach number [–]', 'mach.png', legend=False)

    plot_gas_and_particles(r, lambda r: r.v, 'vp', 'Velocity [m/s]', 'velocity.png',
                           zoom_mm=5)
    plot_gas_and_particles(r, lambda r: r.temp, 'Tp', 'Temperature [K]', 'temperature.png')

    fig, ax = new_axes()
    ax.plot(r.x, r.pressure / 1e3, color='k')
    finish(fig, ax, r, 'Static pressure [kPa]', 'pressure.png', legend=False)

    print('Solving without the bow shock...')
    r2 = solve(replace(p, bow_shock=False), verbose=False)
    plot_gas_and_particles(r2, lambda r: r.v, 'vp', 'Velocity [m/s]',
                           'velocity_no_shock.png', zoom_mm=5)

    # Values quoted in the manual text
    for label, res in (('with shock', r), ('no shock', r2)):
        print(f'{label}: exit M = {res.M[res.exit_index]:.3f}, '
              f'exit v = {res.v[res.exit_index]:.1f} m/s, '
              f'shock x = {res.x[res.shock_index] if res.shock_index is not None else None}')
        for n in PARTICLES:
            d = res.particles[n]
            print(f'  {n}: vp = {d["vp"][-1]:.1f} m/s, Tp = {d["Tp"][-1] - 273.15:.1f} C')


if __name__ == '__main__':
    main()
