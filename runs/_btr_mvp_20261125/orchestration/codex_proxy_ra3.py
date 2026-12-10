#!/usr/bin/env python3
"""RA3 metering proxy: frozen model_proxy_luna/1.6 with the upstream call served by local Codex.

Everything the frozen proxy does (virtual keys, role routing, response adapter, metering
record, prices) is inherited unchanged. Only call_upstream is replaced: eval requests run in a
fresh `codex app-server` ephemeral thread; selfmod requests (1.1) run on a persistent thread per
run_id whose turn is reverted after each request, so the model input is the same but the Codex
prompt-cache key stays stable across the meta agent's turns (codex_backend.complete_keyed). Per-role slot limits keep
evaluation traffic from starving the meta agent. Successful requests keep their audit fields
in the metering JSONL and drop the raw Codex event files; failed requests keep a gzip archive.
"""
import argparse
import asyncio
import concurrent.futures
import contextvars
import datetime as dt
import json
import shutil
import tarfile
import time
import uuid
from pathlib import Path

from aiohttp import web

import codex_backend
import model_proxy_luna as frozen
from exp2_routing import OVERRIDE_LABEL, SELFMOD_EVAL_MODEL_RUN_PREFIXES, selfmod_uses_eval_model

# 1.5: selfmod requests of the experiment 2B sensitivity-control runs (exp2_routing) use the eval model;
# slots, timeout and keyed threads follow the request role. Unchanged for every other run.
TRANSPORT_VERSION = "codex_proxy_ra3/1.5"
ROOT = frozen.ROOT
TRANSIENT = ("routing discovery failed", "deadline exceeded", "connection reset", "rate limit", "429",
             "server overloaded", "temporarily unavailable", "stream disconnected", "codex exited",
             "codex output closed", "timed out", "overloaded", "503", "502", "500")
REQUEST_META = contextvars.ContextVar("request_meta", default=None)
CALL_CTX = contextvars.ContextVar("call_ctx", default=None)


def utcnow():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class CodexProxy(frozen.Proxy):
    def __init__(self, cfg, env, log_path):
        super().__init__(cfg, env, log_path)
        p = cfg["proxy"]
        sm = cfg["selfmod_route"]
        self.efforts = {cfg["model"]: cfg["reasoning_effort"],
                        sm["model"]: sm["extra_params"]["reasoning_effort"]}
        self.role_slots = {cfg["model"]: int(p["eval_slots"]), sm["model"]: int(p["selfmod_slots"])}
        self.role_sem = {m: asyncio.Semaphore(n) for m, n in self.role_slots.items()}
        self.role_inflight = {m: 0 for m in self.role_slots}
        self.timeouts = {cfg["model"]: float(p["codex_eval_timeout_s"]),
                         sm["model"]: float(p["codex_selfmod_timeout_s"])}
        self.attempt_limit = int(p.get("transient_attempts", 3))
        self.work_dir = ROOT / "run/codex_work"
        self.fail_dir = ROOT / "run/codex_failures"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.fail_dir.mkdir(parents=True, exist_ok=True)
        self.pause_file = ROOT / "run/PAUSE_REQUESTS"
        self.quota_log = ROOT / "run/quota.jsonl"
        self.quota_poll_s = float(p.get("quota_poll_s", 300))
        self.quota_pause_pct = float(p.get("quota_pause_percent", 95))
        self.last_quota = None
        self.last_models_sig = None
        self.paused_waiting = 0
        self.selfmod_model = sm["model"]
        self.keyed = bool(p.get("selfmod_keyed_threads", False))
        self.keyed_rotate = int(p.get("keyed_rotate_every", 32))
        self.keyed_idle_s = float(p.get("keyed_idle_delete_s", 7200))
        self.thread_dir = ROOT / "run/codex_threads"
        self.thread_dir.mkdir(parents=True, exist_ok=True)
        self.key_locks = {}

    async def keyed_cleanup_loop(self, app):
        async def loop():
            while True:
                await asyncio.sleep(600)
                for st in self.thread_dir.glob("*/state.json"):
                    key = st.parent.name
                    lock = self.key_locks.setdefault(key, asyncio.Lock())
                    if lock.locked() or time.time() - st.stat().st_mtime < self.keyed_idle_s:
                        continue
                    async with lock:
                        try:
                            tid = await asyncio.to_thread(codex_backend.delete_keyed, st.parent, self.selfmod_model,
                                                          self.efforts[self.selfmod_model])
                            msg = {"at": utcnow(), "key": key, "deleted_idle_thread": tid}
                        except Exception as exc:
                            msg = {"at": utcnow(), "key": key, "delete_error": repr(exc)[:300]}
                        with open(self.thread_dir / "cleanup.jsonl", "a") as f:
                            f.write(json.dumps(msg) + "\n")
        app["keyed_cleanup_task"] = asyncio.create_task(loop())

    async def responses_call(self, request, t0, req_id, run_id, body, requested_model, role, model, effort,
                             prices, forward_max_tokens):
        if role == "selfmod" and selfmod_uses_eval_model(run_id):
            model, effort, prices = self.cfg["model"], self.cfg["reasoning_effort"], self.prices
            meta = REQUEST_META.get()
            if meta is not None:
                meta["selfmod_model_override"] = OVERRIDE_LABEL
        token = CALL_CTX.set({"run_id": run_id, "role": role})
        try:
            return await super().responses_call(request, t0, req_id, run_id, body, requested_model, role, model,
                                                effort, prices, forward_max_tokens)
        finally:
            CALL_CTX.reset(token)

    def pause(self, reason):
        if not self.pause_file.exists():
            self.pause_file.write_text(json.dumps({"at": utcnow(), "reason": reason}) + "\n")

    async def quota_loop(self, app):
        async def loop():
            while True:
                try:
                    q = await asyncio.to_thread(codex_backend.rate_limits)
                    q["at"] = utcnow()
                    self.last_quota = q
                    with open(self.quota_log, "a") as f:
                        f.write(json.dumps(q) + "\n")
                    try:
                        fp = await asyncio.to_thread(codex_backend.models_cache_fingerprint, list(self.efforts))
                        sig = json.dumps(fp["entries"], sort_keys=True)
                        if sig != self.last_models_sig:
                            with open(ROOT / "run/models_cache_fingerprints.jsonl", "a") as f:
                                f.write(json.dumps({"at": utcnow(), "changed_from_previous": self.last_models_sig is not None,
                                                    **fp}) + "\n")
                            self.last_models_sig = sig
                    except Exception as exc:
                        with open(ROOT / "run/models_cache_fingerprints.jsonl", "a") as f:
                            f.write(json.dumps({"at": utcnow(), "error": repr(exc)[:300]}) + "\n")
                    used = q.get("used_percent")
                    if q.get("limit_reached") or (used is not None and used >= self.quota_pause_pct):
                        self.pause(f"codex quota {used}% (limit_reached={q.get('limit_reached')})")
                except Exception as exc:  # monitoring must not stop the proxy
                    with open(self.quota_log, "a") as f:
                        f.write(json.dumps({"at": utcnow(), "error": repr(exc)[:300]}) + "\n")
                await asyncio.sleep(self.quota_poll_s)
        app["quota_task"] = asyncio.create_task(loop())

    async def chat_completions(self, request):
        token = REQUEST_META.set({})
        try:
            return await super().chat_completions(request)
        finally:
            REQUEST_META.reset(token)

    async def write_log(self, rec):
        meta = REQUEST_META.get()
        if meta:
            rec.update(meta)
        await super().write_log(rec)

    async def healthz(self, request):
        resp = await super().healthz(request)
        data = json.loads(resp.body)
        data.update({"transport_version": TRANSPORT_VERSION, "role_slots": self.role_slots,
                     "role_inflight": self.role_inflight, "efforts": self.efforts,
                     "paused": self.pause_file.exists(), "paused_waiting": self.paused_waiting,
                     "last_quota": self.last_quota, "cli_version": codex_backend.CLI_VERSION,
                     "selfmod_keyed_threads": self.keyed, "keyed_rotate_every": self.keyed_rotate,
                     "selfmod_eval_model_run_prefixes": list(SELFMOD_EVAL_MODEL_RUN_PREFIXES),
                     "keyed_threads_active": len(list(self.thread_dir.glob("*/state.json")))})
        return web.json_response(data)

    def archive_failure(self, outdir, key):
        try:
            with tarfile.open(self.fail_dir / f"{key}.tar.gz", "w:gz") as tar:
                tar.add(outdir, arcname=key)
        finally:
            shutil.rmtree(outdir, ignore_errors=True)

    async def call_upstream(self, payload, path="/responses", timeout_s=None, base_url=None, headers=None,
                            pace=True):
        meta = REQUEST_META.get()
        if meta is None:
            meta = {}
        meta["transport_version"] = TRANSPORT_VERSION
        model = payload["model"]
        effort = (payload.get("reasoning") or {}).get("effort")
        if self.efforts.get(model) != effort:
            return 400, f"model/effort not configured: {model}/{effort}", 1, 0.0, "unconfigured model", []
        messages = list(payload["input"])
        if payload.get("instructions"):
            messages.insert(0, {"role": "system", "content": payload["instructions"]})
        if self.pause_file.exists():
            self.paused_waiting += 1
            t_p = time.time()
            try:
                while self.pause_file.exists():
                    await asyncio.sleep(10)
            finally:
                self.paused_waiting -= 1
            meta["pause_wait_s"] = round(time.time() - t_p, 1)
        retry_errors, backoff = [], 0.0
        ctx = CALL_CTX.get() or {}
        selfmod_role = ctx.get("role") == "selfmod"
        slot = self.selfmod_model if selfmod_role else model
        keyed = self.keyed and (model == self.selfmod_model or selfmod_role) and ctx.get("run_id")
        key_lock = None
        if keyed:
            tkey = f"{ctx['run_id']}__selfmod"
            key_lock = self.key_locks.setdefault(tkey, asyncio.Lock())
            t_k = time.time()
            await key_lock.acquire()
            meta["keyed_lock_wait_s"] = round(time.time() - t_k, 3)
        try:
            return await self._call_codex(messages, model, effort, meta, retry_errors, backoff,
                                          (self.thread_dir / tkey) if keyed else None, slot)
        finally:
            if key_lock is not None:
                key_lock.release()

    async def _call_codex(self, messages, model, effort, meta, retry_errors, backoff, state_dir, slot=None):
        slot = slot or model
        t_q = time.time()
        async with self.role_sem[slot]:
            meta["role_queue_wait_s"] = round(time.time() - t_q, 3)
            self.role_inflight[slot] += 1
            try:
                for attempt in range(1, self.attempt_limit + 1):
                    key = uuid.uuid4().hex
                    outdir = self.work_dir / key
                    try:
                        if state_dir is not None:
                            result = await asyncio.to_thread(codex_backend.complete_keyed, messages, outdir, model,
                                                             effort, state_dir, self.keyed_rotate, self.timeouts[slot])
                        else:
                            result = await asyncio.to_thread(codex_backend.complete, messages, outdir, model, effort,
                                                             self.timeouts[slot])
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {str(exc)[:400]}"
                        await asyncio.to_thread(self.archive_failure, outdir, key)
                        if isinstance(exc, codex_backend.DriftError):
                            self.pause(f"drift: {err}")
                            meta["drift_error"] = err
                            return None, None, attempt, backoff, err, retry_errors
                        transient = any(s in err.lower() for s in TRANSIENT)
                        retry_errors.append({"attempt": attempt, "error": err[:200], "codex_key": key})
                        if not transient or attempt == self.attempt_limit:
                            return None, None, attempt, backoff, err, retry_errors
                        delay = 3.0 * attempt
                        backoff += delay
                        await asyncio.sleep(delay)
                        continue
                    shutil.rmtree(outdir, ignore_errors=True)
                    u = result["usage"]
                    meta.update({"codex_cli_version": result["cli_version"],
                                 "codex_transport": result["transport"],
                                 "codex_reasoning_effort": result["reasoning_effort"],
                                 "base_instructions_sha256": result["base_instructions_sha256"],
                                 "transport_input_sha256": result["transport_input_sha256"],
                                 "codex_usage_raw": u,
                                 "codex_model_context_window": result.get("model_context_window"),
                                 "codex_model_catalog_sha256": result.get("model_catalog_sha256")})
                    if state_dir is not None:
                        meta.update({"codex_thread_id": result["codex_thread_id"],
                                     "codex_thread_turn": result["codex_thread_turn"],
                                     "codex_thread_events": result["codex_thread_events"]})
                    response = {"id": key, "model": result["reported_model"], "status": "completed",
                                "output": [{"type": "message",
                                            "content": [{"type": "output_text", "text": result["text"]}]}],
                                "usage": {"input_tokens": u["inputTokens"], "output_tokens": u["outputTokens"],
                                          "input_tokens_details": {"cached_tokens": u.get("cachedInputTokens", 0)},
                                          "output_tokens_details": {
                                              "reasoning_tokens": u.get("reasoningOutputTokens", 0)}}}
                    return 200, response, attempt, backoff, None, retry_errors
            finally:
                self.role_inflight[slot] -= 1


async def make_default_executor(app):
    asyncio.get_running_loop().set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=256))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/study1a_luna.yaml"))
    ap.add_argument("--env", default=str(ROOT / ".env"))
    ap.add_argument("--log", default=str(ROOT / "run/metering/proxy_requests.jsonl"))
    ap.add_argument("--eval-slots", type=int, default=None)
    ap.add_argument("--selfmod-slots", type=int, default=None)
    args = ap.parse_args()
    cfg = frozen.load_cfg(args.config)
    if args.eval_slots is not None:
        cfg["proxy"]["eval_slots"] = args.eval_slots
    if args.selfmod_slots is not None:
        cfg["proxy"]["selfmod_slots"] = args.selfmod_slots
    if cfg.get("upstream_api") != "codex-app-server" or cfg["selfmod_route"].get("upstream_api") != "openai-responses":
        raise SystemExit("config is not set up for the Codex transport")
    proxy = CodexProxy(cfg, frozen.load_env(args.env), args.log)
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(make_default_executor)
    app.on_startup.append(proxy.start)
    app.on_startup.append(proxy.quota_loop)
    app.on_startup.append(proxy.keyed_cleanup_loop)
    app.on_cleanup.append(proxy.stop)
    app.router.add_get("/healthz", proxy.healthz)
    app.router.add_post("/v1/chat/completions", proxy.chat_completions)
    app.router.add_post("/chat/completions", proxy.chat_completions)
    web.run_app(app, host=cfg["proxy"]["host"], port=int(cfg["proxy"]["port"]), access_log=None)


if __name__ == "__main__":
    main()
