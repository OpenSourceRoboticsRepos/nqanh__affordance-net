# OSRR shim: lib/fast_rcnn/test.py does "import Image" (pre-Pillow PIL)
from PIL.Image import *  # noqa
