"""Editable starting points; no profiles modify or choose input layers."""

from .i18n import text

DEFAULTS = dict(
    norm=0,
    radius=1,
    tol=15,
    grow_mode=0,
    bg=70,
    filter=0,
    filter_radius=1,
    cell=0,
    sw=70,
    sd=150,
    selected=False,
    mode=3,
    st=300,
    smooth=3,
    simpl=50,
    no_overlap=True,
    neighbor=0,
    holes=0.0,
    islands=0.0,
    brush=False,
    brush_remove=False,
    brush_radius=75,
    live=True,
    classes=8,
    passes=3,
    auto_min=1.0,
    morph_radius=100,
    contact_width=300,
    contact_closed=False,
    sim_threshold=60,
    sim_min=1.0,
    opacity=22,
    show_seeds=False,
)
# Built-in profiles change only the selection mode. Each mode has its own
# session tolerance. Full settings are loaded only by explicit custom
# presets/reset.
MODE_TOLERANCES = {0: 15, 1: 20, 2: 15, 3: 85, 4: 85}


def profile_options():
    return {
        'absolute': (text('Default'), 0),
        'high': (text('High anomaly'), 3),
        'low': (text('Low anomaly'), 4),
        'relative': (text('Relative similarity'), 1),
        'composition': (text('Compositional signature'), 2),
    }
