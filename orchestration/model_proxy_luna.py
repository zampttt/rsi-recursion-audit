"""Metering proxy for the Luna study.

codex_backend_luna must be imported before model_proxy, which binds
`complete` and `MODEL` from codex_backend at import time.
"""
import codex_backend_luna  # noqa: F401
import model_proxy

if model_proxy.MODEL != codex_backend_luna.MODEL:
    raise RuntimeError('Luna model settings were not applied to the proxy')

if __name__ == '__main__':
    model_proxy.main()
