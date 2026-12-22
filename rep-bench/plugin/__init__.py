"""Plug-in interface of the benchmark: a mechanism is one object (score, optional admit, optional purchasables),
it sees a restricted read-only View, and a black-box attacker prices it. See plugin/README.md."""
from .api import Mechanism, View, Purchasables, Stake, Delegation, register, unregister, names, info, make
from . import mechanisms  # registers the mechanisms of the paper
