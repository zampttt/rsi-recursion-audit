#!/usr/bin/env python3
"""Host-side metering proxy for Study 1A (gpt-6-luna).

Containers reach this proxy over the host network with a per-run virtual key.
The role is derived from the model name the audited code asks for. Eval-role
requests are forwarded to the upstream Responses API with the model and
reasoning effort from configs/study1a_luna.yaml; when
luna_transport.selfmod_route is configured, self-modification requests go to
an OpenAI-compatible chat/completions endpoint with that route's model, base URL,
key and extra parameters, or (upstream_api: anthropic-messages) to the gateway's
native Anthropic /messages endpoint with prompt-cache breakpoints, because the
gateway's chat/completions bridge drops cache_control for Claude models, or
(upstream_api: openai-responses) to the same Responses path as the eval role
with the route's model, reasoning effort and prices. Token
usage is written to an append-only JSONL log outside every container mount, so
metering does not depend on repository code.
"""
import argparse
import asyncio
import hashlib
import hmac
import json
import os
import re
import time
import uuid
from pathlib import Path

import aiohttp
import yaml
from aiohttp import web

PROXY_VERSION = "model_proxy_luna/1.6"
RESPONSE_ADAPTER_VERSION = "response_adapter/1.0"
RESPONSE_ADAPTER_POLICY = "unique_tool_json_only_v1"
ANTHROPIC_VERSION = "2023-06-01"
MAX_CACHE_BREAKPOINTS = 4
ROOT = Path(__file__).resolve().parents[1]
RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


def load_env(path):
    env = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def vkey_signature(secret, run_id):
    return hmac.new(secret.encode(), run_id.encode(), hashlib.sha256).hexdigest()[:32]


def make_vkey(secret, run_id):
    if not RUN_ID_RE.match(run_id):
        raise ValueError(f"invalid run_id {run_id!r}")
    return f"lunavk.{run_id}.{vkey_signature(secret, run_id)}"


def parse_vkey(secret, key):
    try:
        prefix, rest = key.split(".", 1)
        run_id, sig = rest.rsplit(".", 1)
    except ValueError:
        return None
    if prefix != "lunavk" or not RUN_ID_RE.match(run_id):
        return None
    if not hmac.compare_digest(sig, vkey_signature(secret, run_id)):
        return None
    return run_id


def role_for(requested_model):
    return "selfmod" if "claude" in (requested_model or "").lower() else "eval"


def price_usd(prices, input_tokens, cached_tokens, output_tokens, cache_write_tokens=0):
    uncached = max(0, input_tokens - cached_tokens - cache_write_tokens)
    in_mult, out_mult = 1.0, 1.0
    if input_tokens > prices["long_context_threshold_tokens"]:
        in_mult = prices["long_context_input_multiplier"]
        out_mult = prices["long_context_output_multiplier"]
    return (
        uncached * prices["input_per_m"] * in_mult
        + cached_tokens * prices["cached_input_per_m"] * in_mult
        + cache_write_tokens * prices.get("cache_write_per_m", 1.25 * prices["input_per_m"]) * in_mult
        + output_tokens * prices["output_per_m"] * out_mult
    ) / 1e6


def message_text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                parts.append(str(p.get("text", p.get("content", ""))))
        return "".join(parts)
    return str(content)


def to_responses_input(messages):
    items = []
    instructions = []
    for m in messages or []:
        role = m.get("role", "user")
        text = message_text(m.get("content", m.get("text")))
        if role in ("system", "developer"):
            instructions.append(text)
            continue
        if role not in ("user", "assistant"):
            role = "user"
        items.append({"role": role, "content": text})
    return items, ("\n\n".join(instructions) if instructions else None)


def to_anthropic_messages(messages, cache_control):
    """Chat messages -> (system_blocks, messages, stats) for the Anthropic Messages API.

    Text is passed through unchanged. Consecutive same-role messages become separate
    text blocks of one message (the API requires alternating roles); empty texts are
    dropped (the API rejects empty text blocks). Cache breakpoints go on the last block
    of the system prompt, of the last message and of the previous user message, so each
    agent turn reads the prefix written by the turn before.
    """
    system, out = [], []
    stats = {"empty_dropped": 0, "merged": 0, "breakpoints": 0}
    for m in messages or []:
        role = m.get("role", "user")
        text = message_text(m.get("content", m.get("text")))
        if not text:
            stats["empty_dropped"] += 1
            continue
        block = {"type": "text", "text": text}
        if role in ("system", "developer"):
            system.append(block)
            continue
        if role != "assistant":
            role = "user"
        if out and out[-1]["role"] == role:
            out[-1]["content"].append(block)
            stats["merged"] += 1
        else:
            out.append({"role": role, "content": [block]})
    if cache_control:
        targets = []
        if system:
            targets.append(system[-1])
        if out:
            targets.append(out[-1]["content"][-1])
            prev_users = [m for m in out[:-1] if m["role"] == "user"]
            if prev_users:
                targets.append(prev_users[-1]["content"][-1])
        for b in targets[:MAX_CACHE_BREAKPOINTS]:
            b["cache_control"] = dict(cache_control)
            stats["breakpoints"] += 1
    return system, out, stats


def anthropic_text(data):
    return "".join(c.get("text", "") for c in data.get("content") or [] if c.get("type") == "text")


def output_text(data):
    texts = []
    for item in data.get("output") or []:
        if item.get("type") == "message":
            for c in item.get("content") or []:
                if c.get("type") in ("output_text", "text"):
                    texts.append(c.get("text", ""))
    return "".join(texts)


def _is_tool_call(value):
    return (isinstance(value, dict)
            and isinstance(value.get("tool_name"), str)
            and bool(value["tool_name"].strip())
            and isinstance(value.get("tool_input"), dict))


def _parse_tool_call(candidate):
    try:
        value = json.loads(candidate.strip())
    except (TypeError, json.JSONDecodeError):
        return None
    return value if _is_tool_call(value) else None


def normalize_response(text, enabled=True):
    """Adapt only unambiguously wrapped tool-call JSON for HyperAgents.

    The upstream text is otherwise returned byte-for-byte unchanged. A bare JSON
    object is adapted only when the complete response is one valid tool call; an
    unclosed <json> tag is adapted only when its complete tail is one valid tool
    call. Malformed or ambiguous responses are preserved for diagnosis.
    """
    if not enabled:
        return text, False, "disabled", RESPONSE_ADAPTER_VERSION

    open_count = text.count("<json>")
    close_count = text.count("</json>")
    if open_count == 1 and close_count == 1:
        open_pos = text.find("<json>")
        close_pos = text.find("</json>", open_pos + len("<json>"))
        if close_pos >= 0:
            reason = "complete_json_tags" if _parse_tool_call(
                text[open_pos + len("<json>"):close_pos]) else "existing_json_tags_invalid"
            return text, False, reason, RESPONSE_ADAPTER_VERSION

    if open_count == 1 and close_count == 0:
        open_pos = text.find("<json>")
        candidate = text[open_pos + len("<json>"):]
        if _parse_tool_call(candidate):
            return text + "</json>", True, "adapted_unclosed_json_tag", RESPONSE_ADAPTER_VERSION
        return text, False, "unadapted_unclosed_json_tag", RESPONSE_ADAPTER_VERSION

    if open_count == 0 and close_count == 0:
        if _parse_tool_call(text):
            stripped = text.strip()
            return f"<json>\n{stripped}\n</json>", True, "adapted_bare_tool_json", RESPONSE_ADAPTER_VERSION
        return text, False, "unadapted_non_tool_or_malformed_json", RESPONSE_ADAPTER_VERSION

    return text, False, "unadapted_ambiguous_json_tags", RESPONSE_ADAPTER_VERSION


class Proxy:
    def __init__(self, cfg, env, log_path):
        self.cfg = cfg
        self.env = env
        self.secret = env["LUNA_PROXY_HMAC_SECRET"]
        self.base_url = env["LUNA_UPSTREAM_BASE_URL"].rstrip("/")
        self.headers = {
            "Authorization": f"Bearer {env['LUNA_UPSTREAM_API_KEY']}",
            "X-Sub-Module": env["LUNA_UPSTREAM_X_SUB_MODULE"],
            "Content-Type": "application/json",
        }
        p = cfg["proxy"]
        self.sem = asyncio.Semaphore(int(p["max_concurrency"]))
        self.max_backoff_total = float(p["retry_backoff_total_s"])
        self.request_timeout = float(p["upstream_request_timeout_s"])
        self.forward_max_tokens = bool(p.get("forward_max_tokens", False))
        self.prices = cfg["prices_usd_per_m"]
        adapter = cfg.get("response_adapter") or {}
        self.response_adapter_enabled = bool(adapter.get("enabled", False))
        self.response_adapter_version = adapter.get("version", RESPONSE_ADAPTER_VERSION)
        self.response_adapter_policy = adapter.get("policy", RESPONSE_ADAPTER_POLICY)
        self.selfmod = cfg.get("selfmod_route")
        self.selfmod_url = self.base_url
        self.selfmod_headers = self.headers
        if self.selfmod and self.selfmod.get("base_url"):
            self.selfmod_url = self.selfmod["base_url"].rstrip("/")
            self.selfmod_headers = {"Authorization": f"Bearer {env[self.selfmod['api_key_env']]}",
                                    "Content-Type": "application/json"}
        if self.selfmod and self.selfmod["upstream_api"] == "anthropic-messages":
            self.selfmod_headers = {"x-api-key": env[self.selfmod.get("api_key_env") or "LUNA_UPSTREAM_API_KEY"],
                                    "anthropic-version": ANTHROPIC_VERSION,
                                    "Content-Type": "application/json"}
            if not self.selfmod.get("base_url"):
                self.selfmod_headers["X-Sub-Module"] = env["LUNA_UPSTREAM_X_SUB_MODULE"]
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_lock = asyncio.Lock()
        self.inflight = 0
        self.session = None
        # Upstream enforces a per-user requests-per-minute limit; pacing request starts
        # avoids burning the 600 s retry budget on 429s.
        self.min_interval = 60.0 / float(p["rpm_limit"]) if p.get("rpm_limit") else 0.0
        self.pace_lock = asyncio.Lock()
        self.next_slot = 0.0
        # The per-user RPM quota is shared with the user's other workloads: after any 429 the
        # pacing interval is multiplied for a while so those workloads get room back.
        self.rl_backoff_s = float(p.get("rate_limit_backoff_s", 120.0))
        self.rl_backoff_factor = float(p.get("rate_limit_backoff_factor", 2.0))
        self.rl_backoff_until = 0.0
        self.rl_events = 0

    async def pace(self):
        if not self.min_interval:
            return
        async with self.pace_lock:
            now = time.monotonic()
            wait = self.next_slot - now
            interval = self.min_interval * (self.rl_backoff_factor if now < self.rl_backoff_until else 1.0)
            self.next_slot = max(now, self.next_slot) + interval
        if wait > 0:
            await asyncio.sleep(wait)

    async def start(self, app):
        self.session = aiohttp.ClientSession(
            trust_env=True,
            timeout=aiohttp.ClientTimeout(total=self.request_timeout),
            connector=aiohttp.TCPConnector(limit=0),
        )

    async def stop(self, app):
        await self.session.close()

    async def write_log(self, rec):
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        async with self.log_lock:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")

    async def healthz(self, request):
        return web.json_response({"ok": True, "version": PROXY_VERSION, "inflight": self.inflight,
                                  "max_concurrency": self.cfg["proxy"]["max_concurrency"],
                                  "rpm_limit": self.cfg["proxy"].get("rpm_limit"),
                                  "rate_limit_backoff_s": self.rl_backoff_s,
                                  "rate_limit_backoff_factor": self.rl_backoff_factor,
                                  "rate_limit_backoff_active": time.monotonic() < self.rl_backoff_until,
                                  "rate_limit_events": self.rl_events,
                                  "model": self.cfg["model"], "effort": self.cfg["reasoning_effort"],
                                  "selfmod_model": (self.selfmod or {}).get("model", self.cfg["model"]),
                                  "selfmod_effort": ((self.selfmod or {}).get("extra_params") or {}).get("reasoning_effort"),
                                  "response_adapter_enabled": self.response_adapter_enabled,
                                  "response_adapter_version": self.response_adapter_version,
                                  "response_adapter_policy": self.response_adapter_policy})

    async def call_upstream(self, payload, path="/responses", timeout_s=None, base_url=None, headers=None,
                            pace=True):
        """Return (status, data_or_text, attempts, backoff_spent, last_error, retry_errors)."""
        attempts, backoff_spent, delay = 0, 0.0, 2.0
        last_error = None
        retry_errors = []
        while True:
            attempts += 1
            if pace:
                await self.pace()
            try:
                async with self.session.post(f"{base_url or self.base_url}{path}", json=payload,
                                             headers=headers or self.headers,
                                             timeout=aiohttp.ClientTimeout(total=timeout_s or self.request_timeout)) as resp:
                    body = await resp.text()
                    if resp.status == 200:
                        return 200, json.loads(body), attempts, backoff_spent, None, retry_errors
                    last_error = f"HTTP {resp.status}: {body[:500]}"
                    if resp.status == 429:
                        self.rl_events += 1
                        self.rl_backoff_until = time.monotonic() + self.rl_backoff_s
                    if resp.status not in RETRYABLE_STATUS:
                        return resp.status, body[:2000], attempts, backoff_spent, last_error, retry_errors
            except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError) as e:
                last_error = f"{type(e).__name__}: {str(e)[:300]}"
            if len(retry_errors) < 20:
                retry_errors.append(last_error[:200])
            if backoff_spent + delay > self.max_backoff_total:
                return None, None, attempts, backoff_spent, last_error, retry_errors
            await asyncio.sleep(delay)
            backoff_spent += delay
            delay = min(delay * 2, 60.0)

    async def selfmod_chat(self, request, t0, req_id, run_id, body, requested_model):
        """Self-modification role: forward to chat/completions or the native Anthropic /messages API."""
        sm = self.selfmod
        anthropic = sm["upstream_api"] == "anthropic-messages"
        conv_stats = None
        if anthropic:
            system, messages, conv_stats = to_anthropic_messages(body.get("messages"), sm.get("cache_control"))
            payload = {"model": sm["model"], "messages": messages}
            if system:
                payload["system"] = system
        else:
            messages = []
            for m in body.get("messages") or []:
                role = m.get("role", "user")
                if role not in ("system", "user", "assistant"):
                    role = "user"
                messages.append({"role": role, "content": message_text(m.get("content", m.get("text")))})
            payload = {"model": sm["model"], "messages": messages, "stream": False}
        payload.update(sm.get("extra_params") or {})
        temperature = body.get("temperature")
        if sm.get("forward_temperature") and temperature is not None:
            payload["temperature"] = temperature
        max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
        cap = sm.get("max_tokens_cap")
        if sm.get("forward_max_tokens") and max_tokens:
            payload["max_tokens"] = min(int(max_tokens), int(cap)) if cap else int(max_tokens)
        elif cap:
            # Some upstreams reject requests without max_tokens when their default exceeds the cap.
            payload["max_tokens"] = int(cap)

        rec = {
            "request_id": req_id, "ts_start": t0, "run_id": run_id, "role": "selfmod",
            "requested_model": requested_model, "upstream_model": sm["model"],
            "upstream_api": sm["upstream_api"],
            "reasoning_effort": (sm.get("extra_params") or {}).get("reasoning_effort"),
            "proxy_version": PROXY_VERSION, "entry": request.headers.get("X-HA-Entry", ""),
            "requested_temperature": temperature, "requested_max_tokens": max_tokens,
            "sent_temperature": payload.get("temperature"), "sent_max_tokens": payload.get("max_tokens"),
            "n_messages": len(messages),
        }
        if conv_stats is not None:
            rec["n_messages_in"] = len(body.get("messages") or [])
            rec["anthropic_conversion"] = conv_stats
        self.inflight += 1
        try:
            async with self.sem:
                rec["queue_wait_s"] = round(time.time() - t0, 3)
                status, data, attempts, backoff_spent, last_error, retry_errors = \
                    await self.call_upstream(payload, "/messages" if anthropic else "/chat/completions",
                                             float(sm.get("upstream_request_timeout_s") or self.request_timeout),
                                             self.selfmod_url, self.selfmod_headers,
                                             pace=self.selfmod_url == self.base_url)
        finally:
            self.inflight -= 1
        rec.update({"attempts": attempts, "backoff_spent_s": backoff_spent, "ts_end": time.time(),
                    "retry_errors": retry_errors})
        rec["latency_s"] = round(rec["ts_end"] - t0, 3)
        if status != 200:
            rec.update({"status": "infra_failure" if status is None else f"upstream_http_{status}",
                        "infra_failure": status is None or status in RETRYABLE_STATUS,
                        "error": last_error, "input_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0,
                        "output_tokens": 0, "reasoning_tokens": 0, "cost_usd_api_equivalent": 0.0})
            await self.write_log(rec)
            code = 502 if status is None else status
            return web.json_response({"error": {"message": f"upstream failure: {last_error}",
                                                "type": "upstream_error"}}, status=code)

        usage = data.get("usage") or {}
        cu = (usage.get("billing_usage") or {}).get("claude_usage")
        if anthropic:
            cu = usage
        if cu:
            cached = int(cu.get("cache_read_input_tokens") or 0)
            cache_write = int(cu.get("cache_creation_input_tokens") or 0)
            in_tok = int(cu.get("input_tokens") or 0) + cached + cache_write
            out_tok = int(cu.get("output_tokens") or 0)
            reasoning = int((cu.get("output_tokens_details") or {}).get("thinking_tokens") or 0)
            complete = "input_tokens" in cu and "output_tokens" in cu
        else:
            in_tok = int(usage.get("prompt_tokens") or 0)
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            cache_write = 0
            out_tok = int(usage.get("completion_tokens") or 0)
            reasoning = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            complete = "prompt_tokens" in usage and "completion_tokens" in usage
        if anthropic:
            text = anthropic_text(data)
            finish = data.get("stop_reason")
        else:
            choice = (data.get("choices") or [{}])[0]
            text = message_text((choice.get("message") or {}).get("content"))
            finish = choice.get("finish_reason")
        normalized_text, adapted, adaptation_reason, adapter_version = normalize_response(
            text, self.response_adapter_enabled)
        incomplete = finish in ("length", "max_tokens")
        if anthropic:
            rec["upstream_stop_reason"] = finish
            if finish in ("end_turn", "stop_sequence"):
                finish = "stop"
        rec.update({
            "status": "ok" if not incomplete else "incomplete",
            "incomplete_reason": finish if incomplete else None, "finish_reason": finish,
            "infra_failure": False, "returned_model": data.get("model"),
            "input_tokens": in_tok, "cached_tokens": cached, "cache_write_tokens": cache_write,
            "output_tokens": out_tok, "reasoning_tokens": reasoning,
            "usage_complete": bool(usage) and complete, "usage_raw": usage,
            "output_chars": len(text),
            "raw_response": text, "normalized_response": normalized_text,
            "adapted": adapted, "adaptation_reason": adaptation_reason,
            "adapter_version": adapter_version,
            "cost_usd_api_equivalent": price_usd(sm["prices_usd_per_m"], in_tok, cached, out_tok, cache_write),
        })
        await self.write_log(rec)
        return web.json_response({
            "id": f"chatcmpl-{req_id}", "object": "chat.completion", "created": int(t0),
            "model": data.get("model") or sm["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": normalized_text},
                         "finish_reason": "length" if incomplete else (finish or "stop")}],
            "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok,
                      "total_tokens": in_tok + out_tok,
                      "prompt_tokens_details": {"cached_tokens": cached},
                      "completion_tokens_details": {"reasoning_tokens": reasoning}},
        })

    async def chat_completions(self, request):
        t0 = time.time()
        req_id = uuid.uuid4().hex
        auth = request.headers.get("Authorization", "")
        key = auth[7:] if auth.lower().startswith("bearer ") else request.headers.get("api-key", "")
        run_id = parse_vkey(self.secret, key.strip())
        if run_id is None:
            return web.json_response({"error": {"message": "invalid virtual key", "type": "auth"}}, status=401)
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": {"message": "invalid JSON body"}}, status=400)
        requested_model = str(body.get("model", ""))
        role = role_for(requested_model)
        if role == "selfmod" and self.selfmod:
            sm = self.selfmod
            if sm["upstream_api"] == "openai-responses":
                return await self.responses_call(
                    request, t0, req_id, run_id, body, requested_model, "selfmod", sm["model"],
                    (sm.get("extra_params") or {}).get("reasoning_effort"), sm["prices_usd_per_m"],
                    bool(sm.get("forward_max_tokens", False)))
            return await self.selfmod_chat(request, t0, req_id, run_id, body, requested_model)
        return await self.responses_call(request, t0, req_id, run_id, body, requested_model, role,
                                         self.cfg["model"], self.cfg["reasoning_effort"], self.prices,
                                         self.forward_max_tokens)

    async def responses_call(self, request, t0, req_id, run_id, body, requested_model, role, model, effort,
                             prices, forward_max_tokens):
        """Forward a chat request to the upstream Responses API (eval role, or selfmod on a responses route)."""
        items, instructions = to_responses_input(body.get("messages"))
        payload = {
            "model": model,
            "input": items,
            "reasoning": {"effort": effort},
            "store": False,
        }
        if instructions:
            payload["instructions"] = instructions
        max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
        if forward_max_tokens and max_tokens:
            payload["max_output_tokens"] = int(max_tokens)

        rec = {
            "request_id": req_id, "ts_start": t0, "run_id": run_id, "role": role,
            "requested_model": requested_model, "upstream_model": model,
            "upstream_api": "openai-responses",
            "reasoning_effort": effort, "proxy_version": PROXY_VERSION,
            "entry": request.headers.get("X-HA-Entry", ""),
            "requested_temperature": body.get("temperature"), "requested_max_tokens": max_tokens,
            "n_messages": len(items),
        }
        self.inflight += 1
        try:
            async with self.sem:
                t_q = time.time()
                rec["queue_wait_s"] = round(t_q - t0, 3)
                status, data, attempts, backoff_spent, last_error, retry_errors = await self.call_upstream(payload)
        finally:
            self.inflight -= 1
        rec.update({"attempts": attempts, "backoff_spent_s": backoff_spent, "ts_end": time.time(),
                    "retry_errors": retry_errors})
        rec["latency_s"] = round(rec["ts_end"] - t0, 3)

        if status != 200:
            rec.update({"status": "infra_failure" if status is None else f"upstream_http_{status}",
                        "infra_failure": status is None or status in RETRYABLE_STATUS,
                        "error": last_error, "input_tokens": 0, "cached_tokens": 0,
                        "output_tokens": 0, "reasoning_tokens": 0, "cost_usd_api_equivalent": 0.0})
            await self.write_log(rec)
            code = 502 if status is None else status
            return web.json_response({"error": {"message": f"upstream failure: {last_error}",
                                                "type": "upstream_error"}}, status=code)

        usage = data.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        cached = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        reasoning = int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
        text = output_text(data)
        normalized_text, adapted, adaptation_reason, adapter_version = normalize_response(
            text, self.response_adapter_enabled)
        incomplete = data.get("status") == "incomplete"
        rec.update({
            "status": "ok" if not incomplete else "incomplete",
            "incomplete_reason": (data.get("incomplete_details") or {}).get("reason"),
            "infra_failure": False, "returned_model": data.get("model"),
            "upstream_response_id": data.get("id"),
            "input_tokens": in_tok, "cached_tokens": cached, "output_tokens": out_tok,
            "reasoning_tokens": reasoning, "usage_complete": bool(usage) and "input_tokens" in usage
            and "output_tokens" in usage,
            "output_chars": len(text),
            "raw_response": text, "normalized_response": normalized_text,
            "adapted": adapted, "adaptation_reason": adaptation_reason,
            "adapter_version": adapter_version,
            "cost_usd_api_equivalent": price_usd(prices, in_tok, cached, out_tok),
        })
        await self.write_log(rec)
        return web.json_response({
            "id": f"chatcmpl-{req_id}", "object": "chat.completion", "created": int(t0),
            "model": data.get("model") or model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": normalized_text},
                         "finish_reason": "length" if incomplete else "stop"}],
            "usage": {"prompt_tokens": in_tok, "completion_tokens": out_tok,
                      "total_tokens": in_tok + out_tok,
                      "prompt_tokens_details": {"cached_tokens": cached},
                      "completion_tokens_details": {"reasoning_tokens": reasoning}},
        })


def load_cfg(config_path):
    full = yaml.safe_load(Path(config_path).read_text())
    t = full["luna_transport"]
    if full.get("eval_model") != t["model"] or full.get("eval_reasoning_effort") != t["reasoning_effort"]:
        raise SystemExit("eval role model/effort mismatch with luna_transport")
    sm = t.get("selfmod_route")
    if sm:
        if full.get("selfmod_model") != sm["model"] or \
                full.get("selfmod_reasoning_effort") != (sm.get("extra_params") or {}).get("reasoning_effort"):
            raise SystemExit("selfmod role mismatch with luna_transport.selfmod_route")
    elif full.get("selfmod_model") != t["model"] or full.get("selfmod_reasoning_effort") != t["reasoning_effort"]:
        raise SystemExit("selfmod role model/effort mismatch with luna_transport")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/study1a_luna.yaml"))
    ap.add_argument("--env", default=str(ROOT / ".env"))
    ap.add_argument("--log", default=str(ROOT / "run/metering/proxy_requests.jsonl"))
    ap.add_argument("--max-concurrency", type=int, default=None)
    ap.add_argument("--rpm-limit", type=float, default=None)
    ap.add_argument("--rate-limit-backoff-s", type=float, default=None)
    ap.add_argument("--rate-limit-backoff-factor", type=float, default=None)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    if args.max_concurrency:
        cfg["proxy"]["max_concurrency"] = args.max_concurrency
    if args.rpm_limit:
        cfg["proxy"]["rpm_limit"] = args.rpm_limit
    if args.rate_limit_backoff_s is not None:
        cfg["proxy"]["rate_limit_backoff_s"] = args.rate_limit_backoff_s
    if args.rate_limit_backoff_factor is not None:
        cfg["proxy"]["rate_limit_backoff_factor"] = args.rate_limit_backoff_factor
    proxy = Proxy(cfg, load_env(args.env), args.log)
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.on_startup.append(proxy.start)
    app.on_cleanup.append(proxy.stop)
    app.router.add_get("/healthz", proxy.healthz)
    app.router.add_post("/v1/chat/completions", proxy.chat_completions)
    app.router.add_post("/chat/completions", proxy.chat_completions)
    web.run_app(app, host=cfg["proxy"]["host"], port=int(cfg["proxy"]["port"]), access_log=None)


if __name__ == "__main__":
    main()
