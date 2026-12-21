"""The first screen for grains with more than one tube now lives in the package: ``sparsetrack/multi_tube.py``.
This name is kept for the prototype's own scripts (run_real.py, synth_eval.py, sheets.py, ...)."""
from sparsetrack import multi_tube as _m

globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
