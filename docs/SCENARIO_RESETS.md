# Scenario reset curriculum

The optional `gpu.scenario_reset` launch profile augments ordinary PPO resets.
`probability` must be in `(0, 0.2]`; the remaining resets start normally at round
one. Resident evaluations never attach the curriculum and always run full games.
This changes the training initial-state distribution, not rewards or game actions.

The bank consists of complete binary `World` snapshots, a schema hash, source
checkpoint identity, source episode IDs and the collection profile. Collection
and probes use `scripts/scenario_curriculum.py` and the existing GPU resource
leases. These files contain private game data and belong under the data root's
ignored `.local` directory. The launch profile pins the bank SHA-256; preparation
copies it into the sealed runtime. A changed schema, pool or incompatible hero
scope is rejected instead of silently restoring incompatible state.

## Storage and reset path

The uncompressed bank is memory-mapped on the host. A bounded cache (default
1,024 rows) and an equally bounded pinned host staging buffer are allocated once.
At each rollout boundary, sample host rows with replacement and copy this cache
on the existing CUDA stream. A completion event protects reuse of staging memory.
There is no filesystem access, decompression, host selection or synchronization
inside an individual environment reset. Cache refresh still costs host gather
and PCIe bandwidth, and must be included in sampling benchmarks.

After the normal terminal transition records its reward and done flag, an optional
kernel restores selected scenes. It copies the complete source state, retains the
destination seed/episode identity, reseeds future randomness, and recomputes the
reward potential under the current rules. Nonterminal environments are untouched.
Reset selection uses a separate RNG so ordinary resets do not consume the world's
game RNG. The ratio is a sampling probability, not a quota per small batch.

The current Kerrigan intervention adds one or two template-76 cards to random empty
reserve slots 9–14. It never replaces an existing card, spends resources, performs
an action or triggers an entrance effect. These are explicitly synthetic extra
copies, not a withdrawal from the original pool. Deployment, sacrifice and fusion
must subsequently happen through legal actions.

Full PPO checkpoints include cache indices, reset counters and the bank hash,
alongside the existing worlds and CPU/CUDA RNG states. Restore reloads those exact
cache rows. Silently dropping or substituting the bank on continuation is rejected.

## Collection and validation

### Prepared growth-card scenes

`scripts/prepare_combo_scenes.py --root <data-root> --checkpoint <mixed-policy.pt>
--output <private-bank-directory> --count 10000 --batch 1008` collects one safe
decision at a uniformly selected round 6, 7 or 8 from each source episode.
It adds one Shadow Army (114, pack 6) or Death Grip (118, pack 7) to a random
empty reserve slot, only when that pack is already enabled. There is no tavern
tier requirement. It preserves the source pack mask, board, resources and pool.
These are synthetic extra copies; normal legal actions must deploy and grow them.

Source episodes are split before balancing, with equal target-card counts in
each bank and no training/validation source overlap. The script validates every
injection, invalid-state rejection, reset restoration, sale masks and a legal
policy rollout. Banks declare `reset_mode=prepared`: restoration adds no further
cards and does not apply the Kerrigan-specific tier-six filter or injection.

`configs/training/ppo_mixed_growth_scenes.json` uses the documented two-hour
annealing schedule, 85% ordinary resets and 15% prepared scenes. Its initial
`banned_card_sales=[114,118]` applies to all training worlds, both board and
reserve. Formal evaluation retains ordinary starts and unrestricted actions.
The private bank hash must match the generated receipt before launch.

### Kerrigan scenes

For the initial experiment, generate 10,000 independent source episodes with the
registered Protoss policy using sampled actions. Choose a round uniformly from
9–15 for each episode and capture one safe decision in that round. Filter to tier
six, no pending choice/target, not frozen or done, at least two reserve vacancies,
and no existing queen. Split by source episode before injecting or resampling;
validation source episodes are never placed in the training bank.

The benchmark checks zero-probability identity, nonterminal gating, one/two-card
injection without replacement, preserved source round/board, finite observations
and rewards, and deterministic future-state replay after checkpoint-equivalent
restoration. It measures normal/mixed reset, cache refill, a legal end-turn stress
case and warmed policy rollouts. The end-turn stress results include the much more
complex late-game boards and must not be called pure reset overhead.

Probe results separate natural games from one-card/two-card conditioned states,
and argmax from sampled actions. Count a successful formation only when a live
template-76 card has subtype 1, QUEEN behavior and a real KerriganChar unit. Report
positive sacrifice health separately. Save initial state, action history and first
queen state for a bounded set of successes. Repeated probes from a held-out bank
are not the same as that many independent source episodes.

The 2026-11-09 pilot uses 85% ordinary / 15% scene reset, the two-hour PPO settings,
all supported heroes and `reference_kl_coef=0`. It does not replace the registered
teacher automatically. Final strength is measured using ordinary full-game
evaluation; conditional fusion frequency alone is not evidence of natural mastery.
