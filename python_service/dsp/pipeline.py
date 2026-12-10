"""Master DSP runner.

Order: standardize (always on, all conditions) -> experimental steps (cleanup, timing, acoustics),
each with an on/off flag so ablations are one config each. Baseline = standardize only.

A 'dsp_config' name (e.g. 'none', 'trim', 'trim+tempo', 'full') is part of every output path,
so results from different configurations never overwrite each other. (TODO)
"""
