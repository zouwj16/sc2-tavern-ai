# Kerrigan PPO one-hour optimization

Budget: eight elapsed hours and at most four simultaneous GPUs, including validation. Start from the original Protoss general teacher, never the trained Kerrigan checkpoint. Reference-policy KL stays zero. Rules, model architecture, 16-round horizon and 4032-game evaluation stay fixed.

Wave 1 uses seed 0 and one hour per run. Baseline entropy ends at 0.028284271247461905 to reproduce the first hour of the historical four-hour exponential schedule. Other arms isolate larger learning rate, faster entropy decay, and a more aggressive learning rate with wider PPO clipping / target KL.

Success requires independent paired 4032-game evaluation against the original four-hour checkpoint at approximately 160K composite objective, not terminal power. Reserve new seeds for confirmation and repeat the winning configuration with independent training seeds. Record both training-stage time (including compilation and periodic evaluations) and launch-to-checkpoint wall time. Final evaluation is additional and counts toward the experiment budget.

Later waves are selected from measured learning curves, clipping, KL early stopping, gradient norms and throughput. No reward shaping changes, card injections or changes to unrelated runs.

The user requested checks every 30 minutes and explicitly authorized stopping unpromising configurations early. The aggressive 3e-4/.3-clip/.06-target-KL arm was stopped through the maintained save-and-stop entry after 1883.5 seconds: closing 4032-game objective 123589.9, still below initialization and substantially below the concurrent baseline. Its GPU was reassigned to a 6e-5 -> 3e-5 arm, with original entropy trajectory and original PPO constraints. This is a censored failed screening run, not a completed one-hour result.

Metric clarification: the screenshot's composite J is `net_objective_statistics.mean` (weighted public power minus low-power penalties), not the checkpoint selector's `statistics.mean`. All acceptance comparisons use J. Preliminary monitoring values above are the selector objective; both are retained in the raw evidence. On independent selection seed 2026110602 (4032 paired games), historical four-hour best J=159846.36, final J=158994.65, initialization J=133680.02. The one-hour 1e-4->3e-5 arm's best J=155235.38 and final J=156054.07; it has not met the target.

User identified the yellow moderate-LR arm by its J=144049 point and requested an otherwise identical one-hour 0.04->0.01 entropy schedule. That comparison runs as #7. #8 tests value coefficient 0.1 at the original 3e-5 LR with one-hour entropy decay; #9 changes only the original baseline entropy horizon to one hour. Original baseline #2 and low-entropy/high-LR #4 had already completed their one-hour budgets when the user requested terminating both green curves; neither is continued.
