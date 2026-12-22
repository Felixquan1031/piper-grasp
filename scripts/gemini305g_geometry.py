"""Shared Gemini 305g collision envelope in the calibrated left RGB frame.

OrbbecSDK_ROS2/v2-main/orbbec_description/urdf/gemini_305_g.urdf.xacro
Left optical frame: x right, y down, z forward. Coordinates include the
FAKRA fitting in the official model. They do not model flexible cables.
"""
from itertools import product

# Bounds of base_link, both RGB modules and FAKRA after the URDF transforms.
# Rounded OUT to 0.05 mm. The 18 mm stereo pair is not centred on the left eye.
CASE_MIN_MM = (-12.00, -21.05, -52.10)
CASE_MAX_MM = (30.05, 21.05, 4.30)
PAD_MM = 3.0
CENTER_M = tuple((a + b) / 2000 for a, b in zip(CASE_MIN_MM, CASE_MAX_MM))
SIZE_M = tuple((b - a + 2 * PAD_MM) / 1000 for a, b in zip(CASE_MIN_MM, CASE_MAX_MM))
HALF_M = tuple(s / 2 for s in SIZE_M)
BOX_CORNERS = tuple(product(*[(-h, h) for h in HALF_M]))
OPTICAL_CORNERS = tuple(tuple(c + x for c, x in zip(CENTER_M, row)) for row in BOX_CORNERS)
