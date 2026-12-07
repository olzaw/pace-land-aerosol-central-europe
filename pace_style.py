"""Common colours and markers of the three PACE products in all figures.

Okabe-Ito colour-blind-safe palette (contrast >= 3:1 on white); every product also has its own marker,
so that the figures remain readable in greyscale and for readers with colour-vision deficiencies.
"""
COLORS = {"SPEX_RTAP": "#0072B2", "HARP2_MAPOL": "#009E73", "OCI_UAA": "#D55E00"}
MARKERS = {"SPEX_RTAP": "o", "HARP2_MAPOL": "s", "OCI_UAA": "^"}
LABELS = {"SPEX_RTAP": "SPEXone", "HARP2_MAPOL": "HARP2", "OCI_UAA": "OCI"}
# by display name (used by scripts that key on names)
COLORS_BY_NAME = {LABELS[k]: v for k, v in COLORS.items()}
MARKERS_BY_NAME = {LABELS[k]: v for k, v in MARKERS.items()}
# seasons (HARP2 surface figure): Okabe-Ito colours not used for the products, with distinct markers
SEASON_COLORS = {"DJF": "#56B4E9", "MAM": "#999933", "JJA": "#E69F00", "SON": "#CC79A7"}
SEASON_MARKERS = {"DJF": "o", "MAM": "s", "JJA": "^", "SON": "D"}
