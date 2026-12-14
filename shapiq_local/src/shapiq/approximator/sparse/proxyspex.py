"""Backwards-compatibility shim for the old ProxySPEX import path.

Upstream 1.5.x moved ``ProxySPEX`` from ``shapiq.approximator.sparse.proxyspex`` to
``shapiq.approximator.proxy.proxyspex`` (and rewrote it as an ``Approximator`` subclass).
This module re-exports it so existing project imports keep working::

    from shapiq.approximator.sparse.proxyspex import ProxySPEX
"""

from __future__ import annotations

from shapiq.approximator.proxy.proxyspex import ProxySPEX

__all__ = ["ProxySPEX"]
