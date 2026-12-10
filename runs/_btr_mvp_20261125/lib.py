import json, sys, time, urllib.request
from pathlib import Path

M = Path(__file__).resolve().parent
sys.path.insert(0, str(M / "orchestration"))
from model_proxy_luna import load_env, make_vkey  # noqa: E402

SECRET = load_env(M / ".env")["LUNA_PROXY_HMAC_SECRET"]
URL = "http://127.0.0.1:18450/v1/chat/completions"
SELFMOD_MODEL = "claude-sonnet-4-5-20250929"  # proxy routes names containing 'claude' to gpt-6.1-sol
EVAL_MODEL = "gpt-6-luna"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # the shell's http_proxy must not see loopback


def chat(run_id, messages, model, timeout=2400):
    body = json.dumps({"model": model, "messages": messages}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + make_vkey(SECRET, run_id)})
    with _OPENER.open(req, timeout=timeout) as r:
        d = json.loads(r.read())
    return d["choices"][0]["message"]["content"], d.get("usage", {})
