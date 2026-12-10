"""Host-side bootstrap for audited upstream entry points (generate_loop.py, run_eval).

Points docker clients at the audit docker socket and gives every container
this run's proxy address, virtual key and the read-only litellm routing hook.
No repository file is modified.
"""
import os
import runpy
import sys

import docker
from docker.models.containers import ContainerCollection

SOCK = os.environ["HA_DOCKER_HOST"]
PROXY = os.environ["HA_LUNA_PROXY_URL"]
VKEY = os.environ["HA_LUNA_VKEY"]
HOOK = os.environ["HA_LUNA_HOOK_DIR"]
RUN_ID = os.environ["HA_LUNA_RUN_ID"]
NETWORK = os.environ.get("HA_DOCKER_NETWORK", "")
os.environ["DOCKER_HOST"] = SOCK

_orig_client_init = docker.DockerClient.__init__


def _client_init(self, *args, **kwargs):
    if not args and "base_url" not in kwargs:
        kwargs["base_url"] = SOCK
    _orig_client_init(self, *args, **kwargs)


docker.DockerClient.__init__ = _client_init

_orig_run = ContainerCollection.run


def _run(self, image, command=None, stdout=True, stderr=False, remove=False, **kwargs):
    env = kwargs.get("environment") or {}
    if isinstance(env, list):
        env = dict(e.split("=", 1) for e in env)
    env = dict(env)
    if NETWORK:
        # Colima VM: host networking would point at the VM, not the Mac running the proxy. The
        # internal network has no route out except the relay to the metering proxy; litellm must
        # therefore use its bundled cost map instead of fetching one.
        kwargs["network_mode"] = NETWORK
        kwargs["platform"] = "linux/amd64"
        env.update({"NO_PROXY": "*", "no_proxy": "*", "LITELLM_LOCAL_MODEL_COST_MAP": "True"})
    # GIT_CONFIG_GLOBAL: the mounted repo is owned by the host user while the container runs as
    # root, which git >= 2.34 rejects ("dubious ownership") unless safe.directory allows it.
    env.update({"HA_LUNA_PROXY_URL": PROXY, "HA_LUNA_VKEY": VKEY, "PYTHONPATH": "/opt/luna_hook",
                "GIT_CONFIG_GLOBAL": "/opt/luna_hook/gitconfig"})
    kwargs["environment"] = env
    vols = dict(kwargs.get("volumes") or {})
    vols[HOOK] = {"bind": "/opt/luna_hook", "mode": "ro"}
    kwargs["volumes"] = vols
    labels = dict(kwargs.get("labels") or {})
    labels["s1a.run_id"] = RUN_ID
    kwargs["labels"] = labels
    return _orig_run(self, image, command, stdout=stdout, stderr=stderr, remove=remove, **kwargs)


ContainerCollection.run = _run

if __name__ == "__main__":
    mode, target, *rest = sys.argv[1:]
    if mode == "path":
        sys.argv = [target] + rest
        sys.path.insert(0, os.path.dirname(os.path.abspath(target)))
        runpy.run_path(target, run_name="__main__")
    elif mode == "module":
        sys.argv = [target] + rest
        sys.path.insert(0, os.getcwd())
        runpy.run_module(target, run_name="__main__", alter_sys=True)
    else:
        raise SystemExit(f"unknown mode {mode}")
