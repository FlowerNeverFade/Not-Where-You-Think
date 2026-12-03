"""What a benchmark has to provide: one task with exact snapshots.

Both measures run every rollout from a saved simulator state, so an adapter must be able to save a state and restore
it such that the continuation repeats (same physics, same controller state, same random number generators).  See
`nwyt/envs/libero.py` for LIBERO and `nwyt/envs/toy.py` for a dependency-free example; `docs/extend.md` gives the
checklist.

Actions are 7-D: translation (0-2) and rotation (3-5) commands in [-1, 1] and the gripper command (6; > 0 closes).
A benchmark with another action space maps to this layout in its adapter.  A benchmark whose policies command other
units (absolute targets in metres, say) can keep them: it sets `action_clip` and brings the phase rules and the push
that fit its actions (nwyt/benchmarks).
"""
from __future__ import annotations


class EnvAdapter:
    """One task of a benchmark.  An adapter module exposes `build(suite, task_id, render, **options) -> EnvAdapter`."""

    language = ""      # task instruction given to the policy
    n_init = 0         # number of official initial states
    horizon = 0        # episode length limit of the suite (steps)
    priv_names = ()    # names of the privileged state; goal predicates are named "goal:<predicate>"
    action_clip = (-1.0, 1.0)  # range every executed action is clipped to; None: actions are executed as given

    # ---- episodes
    def reset(self, init_id, seed):
        """Start an episode from official initial state `init_id`."""
        raise NotImplementedError

    def sample_init(self, seed):
        """Draw a new initial state from the task's distribution; returns it as an array."""
        raise NotImplementedError

    def reset_to(self, init_state, seed):
        """Start an episode from a state returned by `sample_init`."""
        raise NotImplementedError

    def step(self, action):
        """Execute one action (already clipped to [-1, 1])."""
        raise NotImplementedError

    def success(self):
        raise NotImplementedError

    def ended(self):
        """A text if the simulator cannot continue the episode (its physics became unstable, say), else None.  The
        rollout ends at that step as a failure."""
        return None

    # ---- exact state
    def snapshot(self):
        """Everything the continuation depends on, as a dict of arrays and scalars."""
        raise NotImplementedError

    def restore(self, snapshot):
        raise NotImplementedError

    # ---- what the measures read
    def privileged(self):
        """float32 vector named by `priv_names`: the hand pose first (x, y, z in columns 0-2), every object's
        position relative to the hand, joint positions of articulated fixtures, and the goal predicates (0 / 1)."""
        raise NotImplementedError

    def hand_position(self):
        raise NotImplementedError

    def nearest(self):
        """Distance (m) from the hand to the nearest object, or None if the task has no objects."""
        raise NotImplementedError

    def contact_mask(self):
        """Bit i: the robot touches object i of the privileged state; bit 30: table or floor; bit 29: any other
        fixture.  Return 0 if the simulator does not report contacts."""
        return 0

    # ---- what the policy sees
    def frame(self, drawable=True):
        """A handle on the current state from which `observe` can build the policy's observation later.  With
        `drawable=False` the caller promises not to ask for this frame's images."""
        raise NotImplementedError

    def observe(self, frames):
        """Policy observations (dicts) for the given frames.  The LIBERO convention is in `nwyt/policies/base.py`."""
        raise NotImplementedError

    # ---- interventions between steps (optional; the experiments of nwyt/why)
    def command(self, name, **args):
        """Change something that no action can: "gains" (controller stiffness), "gains_reset", "collisions_off" and
        "collisions_on" (between the fingers and one object), "move_object" (shift an object without a physics step
        and observe again).  Every change except the object's position is undone by the next `restore` or `reset`.
        Returns a dict.  `nwyt/envs/libero_edit.py` has the LIBERO versions."""
        raise NotImplementedError("this adapter has no command %r" % (name,))

    def close(self):
        pass
