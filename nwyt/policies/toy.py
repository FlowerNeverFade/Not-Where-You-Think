"""A scripted closed-loop policy for the toy world (numpy only): the smallest complete policy worker.

It plans a chunk of 8 actions from one observation and is queried again when they are executed.  Like the policies
of the paper it steers the hand back toward its path with a small gain per step, descends once it is roughly above
the block, and closes the gripper when the hand is low enough, without checking that it is aligned.  It sees a block
slightly too far from the table center, so it misses blocks near the edge: these failures do not depend on its
noise, and a correction can fix them.  Its noise is in the seen position and is drawn from the item's seed, so equal
seeds give equal chunks.
"""
from __future__ import annotations

import argparse

import numpy as np

from . import base

CHUNK = 8
STEP = 0.05          # m per action unit (the toy world's controller)
SHARE = 0.265        # share of a commanded step that the hand carries out per step in steady motion
GAIN = 0.17          # commanded correction per step, as a share of the offset, near a block
FAR_GAIN = 0.5       # the same in free motion
NEAR = 0.06          # m
DESCEND_WITHIN = 0.04
CLOSE_BELOW = 0.015
CARRY_HEIGHT = 0.08
SIGHT_NOISE = 0.004  # m, standard deviation of the seen block position (drawn from the item's seed)
SIGHT_BIAS = 0.12    # the policy sees a block this share of its distance from the table center too far out


class Scripted(base.Policy):
    def __init__(self, argv):
        ap = argparse.ArgumentParser()
        ap.add_argument("--suite", default="")
        ap.add_argument("--exec-steps", type=int, default=CHUNK)
        args = ap.parse_args(argv)
        self.exec_steps = int(args.exec_steps)

    def info(self):
        return {"name": "toy_scripted", "chunk": CHUNK, "exec_steps": self.exec_steps, "n_history": 0,
                "history_stride": 0, "stochastic": True,
                "notes": "scripted; noise in the seen block position, seeded per item"}

    @staticmethod
    def _plan(item):
        rng = np.random.default_rng(int(item["seed"]))
        hand = np.asarray(item["hand"], np.float64).copy()
        blocks, targets = np.asarray(item["blocks"], np.float64), np.asarray(item["targets"], np.float64)
        todo = [i for i, done in enumerate(item["placed"]) if not done]
        closed = bool(item["closed"])
        out = np.zeros((CHUNK, 7), np.float32)
        out[:, 6] = 1.0 if closed else -1.0
        if not todo:
            return out
        i = todo[0]
        seen = blocks[i, :2] * (1.0 + SIGHT_BIAS) + rng.normal(0.0, SIGHT_NOISE, 2)
        released = False
        for n in range(CHUNK):
            c = np.zeros(3)
            if released:  # wait for the next look at the scene
                pass
            elif not closed:  # reach for the block
                d = seen - hand[:2]
                c[:2] = (GAIN if np.linalg.norm(d) <= NEAR else FAR_GAIN) * d
                if np.linalg.norm(d) <= DESCEND_WITHIN:
                    c[2] = -0.4 * STEP
                    if hand[2] <= CLOSE_BELOW:
                        closed = True
                else:
                    c[2] = FAR_GAIN * (0.15 - hand[2])
            else:  # carry to the target and let go
                d = targets[i] - hand[:2]
                if np.linalg.norm(d) > 0.01:
                    c[2] = FAR_GAIN * (CARRY_HEIGHT - hand[2])
                    if hand[2] > 0.5 * CARRY_HEIGHT:
                        c[:2] = FAR_GAIN * d
                else:
                    c[:2] = GAIN * d
                    c[2] = -0.4 * STEP
                    if hand[2] <= 0.01:
                        closed, released = False, True
            a = np.clip(c / STEP, -1.0, 1.0)
            out[n, :3], out[n, 6] = a, (1.0 if closed else -1.0)
            hand = hand + SHARE * STEP * a  # where the hand will be, roughly
            hand[2] = max(hand[2], 0.0)
        return out

    def infer(self, items):
        return {"actions": np.stack([self._plan(it) for it in items]), "extras": None}


if __name__ == "__main__":
    base.main(Scripted)
