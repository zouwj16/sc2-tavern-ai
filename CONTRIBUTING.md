# Contributing

Issues and pull requests are welcome.

- Run `python -m pytest` before sending a change. Changes to `sc2shop/gpu` should
  also pass the GPU parity tests (`python -m pytest tests/test_*.py`, see
  [docs/TRAINING.md](docs/TRAINING.md#tests)).
- A rule change must change the Python reference (`sc2shop/native`) and the CUDA
  environment together, with a parity test that covers it.
- Do not edit `sc2shop/native/data` by hand; regenerate it as described in
  [docs/RULE_DATA.md](docs/RULE_DATA.md).
- Never commit map files, data extracted from them, or StarCraft II game files.
- Report a new result with the command that produced it and the evaluation
  protocol of [docs/RESULTS.md](docs/RESULTS.md).
