# THIS PURELY VIBECODED, I HATE FRONTEND

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.ticker import MaxNLocator


# Styling

BG = '#101216'
FG = '#ECEFF4'
MUTED = '#A2ABB9'
GRID = '#414956'
BLUE = '#63B5F6'
TEAL = '#62D6C5'
YELLOW = '#F5D76E'
RED = '#F08383'

STYLE = {
    'figure.facecolor': BG,
    'axes.facecolor': BG,
    'savefig.facecolor': BG,
    'savefig.edgecolor': BG,
    'text.color': FG,
    'axes.labelcolor': FG,
    'axes.edgecolor': GRID,
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'mathtext.fontset': 'stix',
    'axes.titlesize': 17,
    'axes.titlepad': 17,
    'axes.labelpad': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.formatter.use_mathtext': True,
    'grid.color': GRID,
    'grid.alpha': 0.32,
    'legend.frameon': False,
    'legend.labelcolor': FG,
    'figure.dpi': 130,
    'savefig.dpi': 220,
}

MATRIX_CMAP = LinearSegmentedColormap.from_list(
    'coherence',
    ['#E58B79', '#743B43', BG, '#245D76', '#72D9D0']
)

PATH_CMAP = LinearSegmentedColormap.from_list(
    'trajectory', [BLUE, TEAL, YELLOW]
)


# General plotting helpers

def _style_axes(ax, title, xlabel, ylabel):

    ax.set_title(title, loc='left', fontsize=14, pad=10)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis='y', linewidth=0.7)

    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.yaxis.set_major_locator(MaxNLocator(5))

    ax.axhline(
        0, color=MUTED, alpha=0.45,
        lw=0.8, zorder=1
    )


def _axes(title, xlabel, ylabel, figsize=(8.8, 4.3)):

    fig, ax = plt.subplots(
        figsize=figsize,
        layout='constrained'
    )

    _style_axes(ax, title, xlabel, ylabel)

    return fig, ax


# Bloch sphere visualization

def _sphere(title):

    fig = plt.figure(
        figsize=(6.6, 6.4),
        layout='constrained'
    )

    ax = fig.add_subplot(projection='3d')
    ax.set_title(title, loc='left', pad=8)

    u = np.linspace(0, 2*np.pi, 100)
    v = np.linspace(0, np.pi, 60)

    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))

    ax.plot_wireframe(
        x, y, z,
        rstride=10,
        cstride=10,
        color=BLUE,
        alpha=0.17,
        linewidth=0.6
    )

    zero = np.zeros_like(u)

    for a, b, c in [
        (np.cos(u), np.sin(u), zero),
        (np.cos(u), zero, np.sin(u)),
        (zero, np.cos(u), np.sin(u))
    ]:
        ax.plot(
            a, b, c,
            color=MUTED,
            lw=0.8,
            alpha=0.43
        )

    for axis, label in zip(
        np.eye(3), (r'$x$', r'$y$', r'$z$')
    ):

        ax.plot(
            *np.stack((-1.08*axis, 1.08*axis)).T,
            color=MUTED,
            alpha=0.55,
            lw=0.9
        )

        ax.text(
            *(1.17*axis),
            label,
            color=FG,
            fontsize=15,
            ha='center',
            va='center'
        )

    ax.text(
        0, 0, 1.32,
        r'$|0\rangle$',
        color=FG,
        ha='center',
        fontsize=13
    )

    ax.text(
        0, 0, -1.20,
        r'$|1\rangle$',
        color=FG,
        ha='center',
        fontsize=13
    )

    ax.set(
        xlim=(-1.23, 1.23),
        ylim=(-1.23, 1.23),
        zlim=(-1.35, 1.35)
    )

    ax.set_box_aspect((2.46, 2.46, 2.70))
    ax.set_proj_type('ortho')
    ax.view_init(elev=23, azim=-55)
    ax.set_axis_off()

    return fig, ax


def _vector(ax, M, color=YELLOW):

    x, y, z = np.asarray(M).reshape(3).real

    ax.quiver(
        0, 0, 0, x, y, z,
        color=color,
        linewidth=2.5,
        arrow_length_ratio=0.14,
        normalize=False
    )

    ax.scatter(
        x, y, z,
        color=color,
        s=26,
        depthshade=False
    )


def plot_bloch(M, title='Bloch sphere'):

    with plt.rc_context(STYLE):

        fig, ax = _sphere(title)

        _vector(ax, M)

        ax.text2D(
            0.03, 0.04,
            rf'$|\mathbf{{M}}|={np.linalg.norm(M):.4g}$',
            transform=ax.transAxes,
            color=YELLOW,
            fontsize=13
        )

    return fig, ax


def plot_bloch_trajectory(
    trajectory,
    title='Bloch trajectory'
):

    path = np.asarray(trajectory).reshape(-1, 3).real

    with plt.rc_context(STYLE):

        fig, ax = _sphere(title)

        segments = np.stack(
            (path[:-1], path[1:]),
            axis=1
        )

        collection = Line3DCollection(
            segments,
            cmap=PATH_CMAP,
            norm=Normalize(0, 1),
            linewidths=2.4
        )

        collection.set_array(
            np.linspace(0, 1, len(segments))
        )

        ax.add_collection3d(collection)

        ax.scatter(
            *path[0],
            color=BLUE,
            s=38,
            depthshade=False,
            label='Start'
        )

        _vector(ax, path[-1])

        ax.scatter(
            *path[-1],
            color=YELLOW,
            s=38,
            depthshade=False,
            label='End'
        )

        ax.legend(loc='lower left')

    return fig, ax


# Density matrix visualization

def _matrix_panel(
    ax,
    data,
    scale,
    title='',
    show_y=True,
    show_x=True,
    physical=False
):

    d = data.shape[0]
    n = d.bit_length() - 1

    labels = [
        rf'$|{i:0{n}b}\rangle$'
        for i in range(d)
    ]

    im = ax.imshow(
        data,
        cmap=MATRIX_CMAP,
        vmin=-scale,
        vmax=scale,
        interpolation='nearest'
    )

    ax.set_title(title, fontsize=13, pad=9)

    ticks = (
        np.arange(d)
        if d <= 8
        else np.arange(0, d, max(1, d//8))
    )

    ax.set_xticks(
        ticks,
        [labels[i] if show_x else '' for i in ticks]
    )

    ax.set_yticks(
        ticks,
        [labels[i] if show_y else '' for i in ticks]
    )

    ax.tick_params(length=0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    # Leave space for matrix brackets

    ax.set_xlim(-0.92, d-0.08)
    ax.set_ylim(d-0.5, -0.5)

    # Draw left and right matrix brackets

    for x, direction in [
        (-0.74, 1),
        (d-0.26, -1)
    ]:

        ax.plot(
            [
                x+direction*0.17,
                x,
                x,
                x+direction*0.17
            ],
            [
                -0.48,
                -0.48,
                d-0.52,
                d-0.52
            ],
            color=FG,
            lw=1.4,
            solid_capstyle='butt',
            clip_on=False
        )

    # Draw cell borders

    for k in np.arange(0.5, d-0.5):

        ax.plot(
            [k, k],
            [-0.5, d-0.5],
            color=GRID,
            lw=0.45,
            alpha=0.6
        )

        ax.plot(
            [-0.5, d-0.5],
            [k, k],
            color=GRID,
            lw=0.45,
            alpha=0.6
        )

    # Matrix element annotations

    if d <= 8:

        for i in range(d):
            for j in range(d):

                value = data[i, j]

                if abs(value) < 1e-12:
                    label = '0'

                elif physical and i == j:
                    label = f'{value:.7f}'

                elif scale < 1e-3 or (physical and i != j):
                    label = f'{value:.2g}'

                else:
                    label = f'{value:.3g}'

                ax.text(
                    j, i,
                    label,
                    ha='center',
                    va='center',
                    color=(
                        BG if abs(value) > 0.78*scale
                        else FG
                    ),
                    fontsize=7.2 if d <= 4 else 6.5
                )

    return im


def _matrix_colorbar(fig, im, axes):

    cb = fig.colorbar(
        im,
        ax=axes,
        shrink=0.82,
        pad=0.025
    )

    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED)
    cb.set_label('Matrix element')


def plot_density_matrix(
    rho,
    title='Density matrix',
    deviation=False,
    epsilon=None
):

    # Display physical and effective computational matrices

    if epsilon is not None:

        return plot_gate_evolution(
            [('State', rho)],
            title=title,
            epsilon=epsilon
        )

    rho = np.asarray(rho)

    if deviation:

        d = rho.shape[0]
        rho = rho - np.eye(d)/d

    scale = np.max(np.abs(rho)) or 1.0

    with plt.rc_context(STYLE):

        fig, axes = plt.subplots(
            1, 2,
            figsize=(9.5, 4.8),
            layout='constrained'
        )

        fig.suptitle(title, fontsize=17)

        symbol = r'\Delta\rho' if deviation else r'\rho'

        _matrix_panel(
            axes[0],
            rho.real,
            scale,
            rf'$\mathrm{{Re}}({symbol})$',
            physical=not deviation
        )

        im = _matrix_panel(
            axes[1],
            rho.imag,
            scale,
            rf'$\mathrm{{Im}}({symbol})$'
        )

        _matrix_colorbar(fig, im, axes)

    return fig, axes


def plot_gate_evolution(
    states,
    title='Quantum gate evolution',
    deviation=False,
    epsilon=None
):

    states = [
        (label, np.asarray(rho))
        for label, rho in states
    ]

    count = len(states)

    if epsilon is not None:

        # rho_eff = Identity/d + (rho - Identity/d)/epsilon
        # Diagnostic representation only, not a physical state.

        effective = [
            (
                label,
                np.eye(rho.shape[0])/rho.shape[0]
                + (
                    rho - np.eye(rho.shape[0])/rho.shape[0]
                )/epsilon
            )
            for label, rho in states
        ]

        groups = [
            (states, 'Physical', r'\rho'),
            (effective, 'Rescaled', r'\rho_{\mathrm{eff}}')
        ]

    elif deviation:

        deviations = [
            (
                label,
                rho - np.eye(rho.shape[0])/rho.shape[0]
            )
            for label, rho in states
        ]

        groups = [
            (deviations, 'Deviation', r'\Delta\rho')
        ]

    else:

        groups = [
            (states, 'Physical', r'\rho')
        ]

    with plt.rc_context(STYLE):

        fig, axes = plt.subplots(
            2*len(groups),
            count,
            squeeze=False,
            figsize=(
                max(6, 3.75*count+1),
                5.8*len(groups)
            ),
            layout='constrained'
        )

        if epsilon is None:

            fig.suptitle(title, fontsize=15)

        else:

            fig.suptitle(
                f'{title}\n'
                f'Fixed polarization: {epsilon:.3g}'
                ' | Rescaled view is diagnostic only',
                fontsize=15
            )

        for k, (group, name, symbol) in enumerate(groups):

            # Shared scale within each representation

            scale = max(
                np.max(np.abs(rho))
                for _, rho in group
            ) or 1.0

            for j, (label, rho) in enumerate(group):

                if k == 0:
                    heading = label

                elif label == 'Thermal equilibrium':
                    heading = 'TE: reference only'

                else:
                    heading = ''

                _matrix_panel(
                    axes[2*k, j],
                    rho.real,
                    scale,
                    heading,
                    show_y=True,
                    show_x=False,
                    physical=(name == 'Physical')
                )

                im = _matrix_panel(
                    axes[2*k+1, j],
                    rho.imag,
                    scale,
                    show_y=True,
                    show_x=True
                )

            axes[2*k, 0].set_ylabel(
                f'{name}\n$\\mathrm{{Re}}({symbol})$',
                fontsize=11
            )

            axes[2*k+1, 0].set_ylabel(
                f'{name}\n$\\mathrm{{Im}}({symbol})$',
                fontsize=11
            )

            _matrix_colorbar(
                fig,
                im,
                axes[2*k:2*k+2, :]
            )

    return fig, axes


# FID visualization

def _fid_panel(
    ax,
    times,
    s,
    title,
    envelope=True
):

    _style_axes(
        ax, title,
        'Time (s)',
        'Signal (a.u.)'
    )

    ax.plot(
        times,
        s.real,
        color=BLUE,
        lw=1.3,
        label=r'$\mathrm{Re}\,s(t)$'
    )

    ax.plot(
        times,
        s.imag,
        color=TEAL,
        lw=1.3,
        label=r'$\mathrm{Im}\,s(t)$'
    )

    if envelope:

        ax.plot(
            times,
            np.abs(s),
            color=MUTED,
            lw=0.9,
            ls='--',
            alpha=0.75,
            label=r'$|s(t)|$'
        )

        ax.plot(
            times,
            -np.abs(s),
            color=MUTED,
            lw=0.9,
            ls='--',
            alpha=0.75
        )

    ax.legend(
        loc='best',
        ncols=3 if envelope else 2,
        fontsize=9
    )

    ax.margins(x=0)


def plot_fid(
    times,
    fid_signal,
    title='Free induction decay'
):

    with plt.rc_context(STYLE):

        fig, ax = plt.subplots(
            figsize=(8.8, 4.3),
            layout='constrained'
        )

        _fid_panel(
            ax,
            np.asarray(times),
            np.asarray(fid_signal),
            title
        )

    return fig, ax


# Spectrum visualization

def _spectrum_panel(
    ax,
    frequencies,
    spectrum_signal,
    component,
    ppm,
    title,
    xlim
):

    f = np.asarray(frequencies)
    spec = np.asarray(spectrum_signal)

    data, color = {
        'real': (spec.real, TEAL),
        'imag': (spec.imag, BLUE),
        'magnitude': (np.abs(spec), YELLOW)
    }[component]

    order = np.argsort(f)
    f, data = f[order], data[order]

    _style_axes(
        ax,
        title,
        'Chemical shift (ppm)' if ppm
        else 'Frequency offset (Hz)',
        'Intensity (a.u.)'
    )

    ax.plot(
        f, data,
        color=color,
        lw=1.5
    )

    ax.fill_between(
        f, 0, data,
        color=color,
        alpha=0.09,
        linewidth=0
    )

    if xlim is not None:

        lo, hi = sorted(xlim)
        ax.set_xlim(lo, hi)

        visible = data[(f >= lo) & (f <= hi)]

        if visible.size:

            low = min(0, visible.min())
            high = max(0, visible.max())

            pad = 0.07*(high-low) or 1e-12

            ax.set_ylim(low-pad, high+pad)

    else:

        ax.margins(x=0)

    if ppm:
        ax.invert_xaxis()


def plot_spectrum(
    frequencies,
    spectrum_signal,
    component='real',
    ppm=False,
    title='NMR spectrum',
    xlim=None
):

    with plt.rc_context(STYLE):

        fig, ax = plt.subplots(
            figsize=(8.8, 4.3),
            layout='constrained'
        )

        _spectrum_panel(
            ax,
            frequencies,
            spectrum_signal,
            component,
            ppm,
            title,
            xlim
        )

    return fig, ax


# Combined spectroscopy visualization

def plot_spectroscopy(
    times,
    fid_signal,
    frequencies,
    spectrum_signal,
    ppm=False,
    xlim=None,
    fid_window=0.02,
    title='NMR experiment'
):

    times = np.asarray(times)
    s = np.asarray(fid_signal)

    early = times <= fid_window

    with plt.rc_context(STYLE):

        fig = plt.figure(
            figsize=(11, 7.2),
            layout='constrained'
        )

        grid = fig.add_gridspec(
            2, 2,
            height_ratios=(1, 1.45)
        )

        ax_fid = fig.add_subplot(grid[0, 0])
        ax_decay = fig.add_subplot(grid[0, 1])
        ax_spec = fig.add_subplot(grid[1, :])

        fig.suptitle(title, fontsize=17)

        # Early FID oscillations

        _fid_panel(
            ax_fid,
            times[early]*1000,
            s[early],
            'FID | early-time oscillations',
            envelope=False
        )

        ax_fid.set_xlabel('Time (ms)')

        # Full FID decay

        _style_axes(
            ax_decay,
            'FID | full acquisition',
            'Time (s)',
            'Magnitude (a.u.)'
        )

        ax_decay.plot(
            times,
            np.abs(s),
            color=YELLOW,
            lw=1.2
        )

        ax_decay.margins(x=0)
        ax_decay.set_ylim(bottom=0)

        # Fourier transformed spectrum

        _spectrum_panel(
            ax_spec,
            frequencies,
            spectrum_signal,
            'real',
            ppm,
            'Real component of spectrum',
            xlim
        )

    return fig, (ax_fid, ax_decay, ax_spec)