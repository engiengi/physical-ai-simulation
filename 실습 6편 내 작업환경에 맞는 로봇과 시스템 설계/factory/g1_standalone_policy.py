"""Load Arena's model wrapper without registering unrelated simulation assets.

Arena's policy package registers replay/zero policies on import, which invokes
the complete scene asset catalog (including a remote coffee-machine request).
This process only consumes RGB/joints and produces actions; scenes are built
by a separate simulator. No policy weights, transforms or model calls change.
"""
from contextlib import contextmanager


@contextmanager
def policy_only_registration(registry):
    original = registry.ensure_assets_registered
    registry.ensure_assets_registered = lambda: None
    try:
        yield
    finally:
        registry.ensure_assets_registered = original


def load_policy_classes():
    from isaaclab_arena.assets import asset_registry
    with policy_only_registration(asset_registry):
        from isaaclab_arena_gr00t.policy.gr00t_closedloop_policy import (
            Gr00tClosedloopPolicy, Gr00tClosedloopPolicyArgs)
    return Gr00tClosedloopPolicy, Gr00tClosedloopPolicyArgs
