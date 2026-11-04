# Security

Please report security problems privately through the repository's GitHub
security advisories ("Report a vulnerability"), not in public issues.

Model checkpoints are loaded with `torch.load`. Only load checkpoints you trust,
and check the released ones with `sha256sum -c models/SHA256SUMS`.
