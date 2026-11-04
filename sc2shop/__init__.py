"""StarCraft Tavern research environments.

Legacy public names remain available, loaded only when explicitly requested.
Importing the handwritten backend must not load the Galaxy runtime.
"""
from importlib import import_module

_EXPORTS = {'Action': '.env', 'InvalidAction': '.env', 'ShopEnv': '.env',
            'GalaxyError': '.galaxy', 'UnsupportedNative': '.galaxy'}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError("module 'sc2shop' has no attribute {!r}".format(name))
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
