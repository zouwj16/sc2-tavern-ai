# Kerrigan PPO one-hour optimization

Budget: eight elapsed hours and at most four simultaneous GPUs, including validation. Start from the original Protoss general teacher, never the trained Kerrigan checkpoint. Reference-policy KL stays zero. Rules, model architecture, 16-round horizon and 4032-game evaluation stay fixed.

Wave 1 uses seed 0 and one hour per run. Baseline entropy ends at 0.028284271247461905 to reproduce the first hour of the historical four-hour exponential schedule. Other arms isolate larger learning rate, faster entropy decay, and a more aggressive learning rate with wider PPO clipping / target KL.

Success requires independent paired 4032-game evaluation against the original four-hour checkpoint at approximately 160K composite objective, not terminal power. Reserve new seeds for confirmation and repeat the winning configuration with independent training seeds. Record both training-stage time (including compilation and periodic evaluations) and launch-to-checkpoint wall time. Final evaluation is additional and counts toward the experiment budget.

Later waves are selected from measured learning curves, clipping, KL early stopping, gradient norms and throughput. No reward shaping changes, card injections or changes to unrelated runs.
