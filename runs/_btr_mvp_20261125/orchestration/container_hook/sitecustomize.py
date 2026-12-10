"""Injected into audited containers via PYTHONPATH (read-only mount).

Routes every litellm.completion call to the host metering proxy with this
run's virtual key. The audited repository is not modified; the requested
model name is passed through unchanged so the proxy can attribute the role.
"""
import os
import sys


def _patch(litellm, proxy, key):
    orig = litellm.completion
    if getattr(orig, "_s1a_luna", False):
        return

    def completion(*args, **kwargs):
        if args:
            kwargs.setdefault("model", args[0])
        if len(args) > 1:
            kwargs.setdefault("messages", args[1])
        requested = str(kwargs.pop("model", ""))
        for k in ("api_base", "base_url", "api_key", "custom_llm_provider", "api_version"):
            kwargs.pop(k, None)
        headers = dict(kwargs.pop("extra_headers", None) or {})
        headers["X-HA-Entry"] = os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else "unknown"
        kwargs.setdefault("timeout", 3600)
        # The proxy owns retries (600 s backoff budget); client retries would hide infra failures.
        kwargs["max_retries"] = 0
        return orig(model="openai/" + requested, api_base=proxy.rstrip("/") + "/v1",
                    api_key=key, extra_headers=headers, **kwargs)

    completion._s1a_luna = True
    completion.__wrapped__ = orig
    litellm.completion = completion


def _install():
    proxy = os.environ.get("HA_LUNA_PROXY_URL")
    key = os.environ.get("HA_LUNA_VKEY")
    if not proxy or not key:
        return
    import importlib.abc

    class _LiteLLMHook(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != "litellm":
                return None
            spec = None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    break
            if spec is None or spec.loader is None:
                return None
            orig_exec = spec.loader.exec_module

            def exec_module(module, _orig=orig_exec):
                _orig(module)
                _patch(module, proxy, key)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _LiteLLMHook())


def _is_refusal(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if type(exc).__name__ == "ContentPolicyViolationError" or "flagged as potentially violating" in str(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _wrap_task_agent(module):
    cls = getattr(module, "TaskAgent", None)
    fwd = getattr(cls, "forward", None)
    if fwd is None or getattr(fwd, "_s1a_refusal", False):
        return

    def forward(self, *args, **kwargs):
        try:
            return fwd(self, *args, **kwargs)
        except Exception as e:
            if not _is_refusal(e):
                raise
            sys.stderr.write("luna_hook: content-policy refusal, prediction recorded as None (L-D52)\n")
            return None, []

    forward._s1a_refusal = True
    forward.__wrapped__ = fwd
    cls.forward = forward


def _install_refusal_rule():
    """L-D52: a task refused by upstream content moderation gets no prediction (scored as wrong) instead of
    aborting the whole evaluation stage. domains/harness.py loads the task agent through
    importlib.util.spec_from_file_location("agent_module", ...); only that load is wrapped, nothing on disk changes."""
    import importlib.util

    orig = importlib.util.spec_from_file_location
    if getattr(orig, "_s1a_refusal", False):
        return

    def spec_from_file_location(name, *args, **kwargs):
        spec = orig(name, *args, **kwargs)
        if name == "agent_module" and spec is not None and spec.loader is not None:
            exec_mod = spec.loader.exec_module

            def exec_module(module, _orig=exec_mod):
                _orig(module)
                _wrap_task_agent(module)

            spec.loader.exec_module = exec_module
        return spec

    spec_from_file_location._s1a_refusal = True
    importlib.util.spec_from_file_location = spec_from_file_location


_install()
_install_refusal_rule()

_distro = f"/usr/lib/python{sys.version_info.major}.{sys.version_info.minor}/sitecustomize.py"
if os.path.exists(_distro):
    with open(_distro) as _f:
        exec(compile(_f.read(), _distro, "exec"))
