"""Direct Python economy components; formal training still uses the old backend.

No component in this package executes Galaxy or interprets effect strings.
The legacy environment remains the default until training migration is requested.
"""
from .rules import Rules, default_packs, load_rules
from .pool import CardPool

__all__ = ['Rules', 'default_packs', 'load_rules', 'CardPool']
