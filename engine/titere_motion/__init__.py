"""titere_motion: declarative exercise-motion specs (titere.motion/1).

Layers, from least to most authoritative:

    template (extends chain, pinned name@N)  <  spec  <  overlay ops (video < human edit)

`resolve` merges them into one resolved spec where every value knows the layer
it came from; `hashing.motion_key` names the result; `semantic` and `schema`
check it; `skeleton` and `tables` hold the canonical anatomy it is measured on.
"""

__version__ = "0.12.0"
