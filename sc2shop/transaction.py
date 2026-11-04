"""Undo journal: failed actions and legality queries never alter the episode."""
from contextlib import contextmanager
from contextvars import ContextVar

_journal=ContextVar('sc2shop_journal',default=None)


def setitem(container,key,value):
    journal=_journal.get()
    if journal is not None:
        journal.append((container,key,key in container,container.get(key)))
    container[key]=value


def popitem(container,key):
    journal=_journal.get()
    if journal is not None:
        journal.append((container,key,key in container,container.get(key)))
    container.pop(key,None)


def touch_list(container):
    journal=_journal.get()
    if journal is not None:journal.append((container,None,True,list(container)))


@contextmanager
def transaction(host,rollback=False):
    parent=_journal.get()
    changes=[];token=_journal.set(changes)
    rng=host.rng.getstate()
    failed=False
    try:
        yield
    except BaseException:
        failed=True
        raise
    finally:
        _journal.reset(token)
        if failed or rollback:
            for container,key,exists,value in reversed(changes):
                if isinstance(container,list):container[:]=value
                elif exists:container[key]=value
                else:container.pop(key,None)
            host.rng.setstate(rng)
        elif parent is not None:parent.extend(changes)
