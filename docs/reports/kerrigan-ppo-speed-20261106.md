# Kerrigan PPO one-hour optimization

Budget: eight elapsed hours and at most four simultaneous GPUs, including validation. Start from the original Protoss general teacher, never the trained Kerrigan checkpoint. Reference-policy KL stays zero. Rules, model architecture, 16-round horizon and 4032-game evaluation stay fixed.

Wave 1 uses seed 0 and one hour per run. Baseline entropy ends at 0.028284271247461905 to reproduce the first hour of the historical four-hour exponential schedule. Other arms isolate larger learning rate, faster entropy decay, and a more aggressive learning rate with wider PPO clipping / target KL.

Success requires independent paired 4032-game evaluation against the original four-hour checkpoint at approximately 160K composite objective, not terminal power. Reserve new seeds for confirmation and repeat the winning configuration with independent training seeds. Record both training-stage time (including compilation and periodic evaluations) and launch-to-checkpoint wall time. Final evaluation is additional and counts toward the experiment budget.

Later waves are selected from measured learning curves, clipping, KL early stopping, gradient norms and throughput. No reward shaping changes, card injections or changes to unrelated runs.

The user requested checks every 30 minutes and explicitly authorized stopping unpromising configurations early. The aggressive 3e-4/.3-clip/.06-target-KL arm was stopped through the maintained save-and-stop entry after 1883.5 seconds: closing 4032-game objective 123589.9, still below initialization and substantially below the concurrent baseline. Its GPU was reassigned to a 6e-5 -> 3e-5 arm, with original entropy trajectory and original PPO constraints. This is a censored failed screening run, not a completed one-hour result.

Metric clarification: the screenshot's composite J is `net_objective_statistics.mean` (weighted public power minus low-power penalties), not the checkpoint selector's `statistics.mean`. All acceptance comparisons use J. Preliminary monitoring values above are the selector objective; both are retained in the raw evidence. On independent selection seed 2026110602 (4032 paired games), historical four-hour best J=159846.36, final J=158994.65, initialization J=133680.02. The one-hour 1e-4->3e-5 arm's best J=155235.38 and final J=156054.07; it has not met the target.

User identified the yellow moderate-LR arm by its J=144049 point and requested an otherwise identical one-hour 0.04->0.01 entropy schedule. That comparison runs as #7. #8 tests value coefficient 0.1 at the original 3e-5 LR with one-hour entropy decay; #9 changes only the original baseline entropy horizon to one hour. Original baseline #2 and low-entropy/high-LR #4 had already completed their one-hour budgets when the user requested terminating both green curves; neither is continued.

## Interim independent selection results (2026-11-06 05:20 UTC)

All rows below use 4,032 identical case seeds drawn with selection seed 2026110602, deterministic action selection, and the dashboard composite J. This seed is used for configuration selection, not final confirmation. Training seed is 0 throughout these trials. The separate confirmation seed 2026110603 remains unused at this point.

| Run | Main settings | Completed updates | Final checkpoint J | Selector-best checkpoint J |
| --- | --- | ---: | ---: | ---: |
| Historical 4h | LR 3e-5; entropy .04→.01 over 4h | 1917 | 158,995 | 159,846 |
| #3 | LR 1e-4→3e-5; entropy .04→.02828 | 524 | 156,054 | 155,235 |
| #6 | LR 6e-5→3e-5; entropy .04→.02828 | 485 | 154,945 | 154,826 |
| #7 | Same as #6; entropy .04→.01 in 1h | 499 | 152,940 | 151,927 |
| #8 | LR 3e-5; value coefficient .1; entropy .04→.01 | 473 | 153,229 | 152,891 |
| #9 | LR 3e-5; entropy .04→.01 | 468 | 153,862 | 151,896 |
| #10 | LR 6e-5→3e-5; entropy .04→.01; epochs 2 | 311 | 155,323 | 154,841 |
| #13 | LR 6e-5→3e-5; 8192 worlds / minibatch 8192 | 1616 | 155,239 | 154,738 |
| #15 | Same as #13; 4096 worlds / minibatch 4096 | 2479 | 154,989 | 153,008 |
| #16 | Same as #13; 2048 worlds / minibatch 2048 | 3909 | 154,111 | 153,428 |
| #17 | Same as #13; entropy .04→.01 in 1h | 1604 | 154,570 | 154,087 |

Unless stated otherwise, rollout length is 64, one PPO epoch, clip .2, target KL .03, GAE lambda .95, value coefficient .5, gradient norm limit .5. Original large-batch arms use 32768 worlds and minibatch 16384. Small-batch arms retain entropy .04→.02828 unless explicitly changed. All reference KL coefficients are zero.

Reducing the sample batch increases policy update frequency substantially, but the completed 4096- and 2048-world trials have not improved final independent J over 8192 worlds. The leading independently evaluated one-hour final checkpoint remains #3, 3,792 points below the historical best. A paired bootstrap of 5,000 resamples gives a 95% interval of [-5,038, -2,550] for that difference. This interval describes evaluation-case uncertainty for these fixed checkpoints; it does not measure training-seed variability or correct for selecting among many trials.

The maintained selector chooses `best.pt` using raw `statistics.mean`, not composite J; its choice can therefore score below `final.pt` on independent J. Both checkpoints are retained and evaluated. A one-hour time limit is enforced at an update boundary, so final checkpoints can exceed 3600 seconds by one update (approximately 1–7 seconds here). #3's selector-best checkpoint is at 3451.7 seconds, while its final checkpoint is at 3605.7 seconds; neither is a demonstrated strict one-hour 160K result.

Additional screening: #11 increased LR 3e-5→1e-4 and finished poorly (development J about 144K); #12 held LR at 6e-5 (development J about 153K); #14 changed GAE lambda to .99 with 8192 worlds (development J about 153K). These development scores are not independent confirmation results.

Trials now running: #18 uses 2048 worlds with LR 2e-5→1e-5; #19 uses 8192 worlds with the critic gradient detached from shared policy features; #20 uses 4096 worlds with clip .1 and target KL .01; #21 uses 4096 worlds with LR 3e-5→1.5e-5. #18–21 occupy only GPU indices 0–3. Each starts from the same original Protoss teacher, not a previously optimized Kerrigan checkpoint.

Private evidence is retained under `.local/experiments/kerrigan-speed-20261106/`: `plan.json` records launch IDs and the eight-hour deadline, `latest.json` records run state and development evaluations, `independent-evaluations.json` contains checkpoint hashes and paired episode values, and `selection-comparison.json` records paired comparisons. The source teacher SHA-256 is `577b4029204e16c9f655fcabbc596a3b7287053cc72211f1283787c9525d9254`.

## Further screening and replication

#18 (2048 worlds, LR 2e-5→1e-5) completed 3827 updates; independent final J=154755.89, selector-best J=154512.84. #20 (4096 worlds, tighter clip/KL) completed 2678 updates; independent final J=153742.12, selector-best J=153304.72. #21 (4096 worlds, LR 3e-5→1.5e-5) completed 2488 updates; independent final J=155645.45, selector-best J=155026.13. Its last development point was 156536 at 3413 seconds, illustrating why development peaks alone do not establish success.

#19 (critic detachment) was stopped after 1601 seconds, with last development J=129498, below initialization. #23 (8192 worlds, LR 1e-4→3e-5) was stopped after 1884 seconds: its development J fell to 140382 at 1559 seconds and recovered to 149385 by the closing development point, still well behind the moderate-LR small-batch arms. Both are censored screening failures. #22 held entropy at .04 with 8192 worlds and completed one hour, reaching about 154K development J.

Independent training-seed replications: #24 repeats #3 with GPU RNG seed 1; #25 and #27 repeat #21 with seeds 1 and 2. #26 changes only #21's entropy endpoint to .01 within one hour and uses training seed 0. All replications restart from the original Protoss teacher with fresh Adam and episodes.

The remote run audit checked the historical run and #2–26 directly: every recorded initialization has the original teacher hash and `weights_equal=true`, every effective reference KL coefficient is zero, and all `gpu_rule_metadata.json` objects have the same canonical SHA-256, `fdfd169ebbb04625b63a7a00f0176017d9fe866ab6ef38cbe1ee59a6f6959dae`. The audit records effective configurations, live-rule status, launch metadata, process existence and training durations in private `run-audit.json`.

## User-directed scope change: one two-hour wave

The user paused the one-hour search and replaced it with exactly four two-hour experiments, with no further waves or replacements. The old goal is paused, not reported as achieved. At the pause, #27–30 were still training; all four received the maintained save-and-stop command. Their shortened results must not be reported as completed one-hour seed replications. The planned final confirmation campaign had not started and is not claimed as completed.

The new wave restarts from the same original Protoss general teacher, so the two-hour budget does not hide prior Kerrigan training. All four use training seed 0, unchanged rules, reference KL zero, clip .2, target KL .03, one PPO epoch, and 4032-game periodic evaluation. Learning-rate endpoints are reached over two hours. The .04→.02 entropy arms preserve the first two hours of the original four-hour exponential entropy schedule; the .04→.01 arm explicitly reaches .01 in two hours.

| New run | Basis | Worlds / minibatch | LR over 2h | Entropy over 2h |
| --- | --- | --- | --- | --- |
| #31 | #3: best independent one-hour J, 156054 | 32768 / 16384 | 1e-4→3e-5 | .04→.02 |
| #32 | #21: 4096-world low-LR candidate, J=155645 | 4096 / 4096 | 3e-5→1.5e-5 | .04→.02 |
| #33 | #26: faster entropy decay, J=156009 | 4096 / 4096 | 3e-5→1.5e-5 | .04→.01 |
| #34 | #13: 8192-world candidate, J=155239 | 8192 / 8192 | 6e-5→3e-5 | .04→.02 |

Each new run has a 7200-second training-stage limit and automatic restarts disabled. This is the only authorized new wave. The final score remains unproven until these runs and their evaluations complete.
