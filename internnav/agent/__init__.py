"""Load simulator-specific agents only when requested."""
from importlib import import_module

from internnav.agent.base import Agent

_BUILTINS = {
    'cma': ('cma_agent', 'CmaAgent'),
    'dialog': ('dialog_agent', 'DialogAgent'),
    'internvla_n1': ('internvla_n1_agent', 'InternVLAN1Agent'),
    'rdp': ('rdp_agent', 'RdpAgent'),
    'seq2seq': ('seq2seq_agent', 'Seq2SeqAgent'),
}
__all__ = ['Agent', *[symbol for _, symbol in _BUILTINS.values()]]


def load_agent(name):
    module, symbol = _BUILTINS[name]
    return getattr(import_module(f'.{module}', __name__), symbol)


def __getattr__(name):
    for key, (_, symbol) in _BUILTINS.items():
        if name == symbol:
            return load_agent(key)
    raise AttributeError(name)
