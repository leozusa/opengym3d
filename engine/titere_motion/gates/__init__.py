"""QA gates on a compiled motion (design section 7). One module per gate family; each
`run(ctx)` returns {"status": PASS|WARN|FAIL, "checks": {...}} with per-frame values and
thresholds read from the versioned tables (gate_thresholds, anatomical_limits,
technique_windows, collision_allowlist, joint_torque_capacity); `targets` judges the spec's
keypose targets a solved motion carries."""

from titere_motion.gates import balance, collision, contact, dynamics, geometry, rom, targets
from titere_motion.gates.common import FAIL, PASS, WARN
from titere_motion.gates.context import Context

GATES = {
    "contact": contact.run,
    "rom": rom.run,
    "geometry": geometry.run,
    "balance": balance.run,
    "collision": collision.run,
    "dynamics": dynamics.run,
    "targets": targets.run,
}

__all__ = ["GATES", "Context", "PASS", "WARN", "FAIL"]
