"""Device-resident economy and training implementation.

CUDA transitions, observations, rewards and synchronous PPO rollouts stay on
device. Training supports PyTorch and an optional JAX learner. Production jobs
use their existing backends until explicitly migrated.
"""
