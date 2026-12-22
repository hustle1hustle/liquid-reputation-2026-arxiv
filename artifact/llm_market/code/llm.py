"""LLM client with a spend ledger, a hard budget stop, a work cache and a stub mode.

Key: <secrets-dir>/near-ai.key, read at runtime, never printed or logged.
Real spend goes to <OUT>/ledger.jsonl (one line per real API call). Stub mode (LLM_STUB=1) makes no API call
and writes to a separate directory so the two can never mix.
"""
import json, os, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
STUB = os.environ.get("LLM_STUB") == "1"
OUT = os.environ.get("MKT_OUT") or os.path.join(HERE, "..", "out_stub" if STUB else "out")
OUT = os.path.abspath(OUT)
os.makedirs(OUT, exist_ok=True)
BACKEND = os.environ.get("LLM_BACKEND", "anthropic")   # anthropic (Messages API) | openai (chat completions)
if BACKEND == "anthropic":
    API = os.environ.get("LLM_API", "https://api.anthropic.com/v1/messages")
    KEY_PATH = os.environ.get("LLM_KEY_PATH", "<secrets-dir>/anthropic-credits.key")
else:
    API = os.environ.get("LLM_API", "https://cloud-api.near.ai/v1/chat/completions")
    KEY_PATH = os.environ.get("LLM_KEY_PATH", "<secrets-dir>/near-ai.key")
# effort per model on the Anthropic backend (output_config.effort); set from config.json by the callers
EFFORT = {}
EFFORT_DEFAULT = os.environ.get("EFFORT_DEFAULT", "low")
HARD_STOP_USD = float(os.environ.get("HARD_STOP_USD", 190.0))
CAP_USD = min(float(os.environ.get("CAP_USD", 175.0)), HARD_STOP_USD)  # stage cap, cumulative over the ledger
CONC = int(os.environ.get("CONC", 24))

# USD per token (input, output); cloud-api.near.ai/v1/models, read 2026-12-04
PRICES = {
    # Anthropic first-party list prices (claude-api skill table, cached 2026-11-03; Haiku 5.5 rate is for prompts <= 100K)
    "claude-haiku-5-5": (0.10e-6, 0.50e-6),
    "claude-sonnet-5-5": (2.00e-6, 10.00e-6),
    "claude-opus-5-5": (4.00e-6, 20.00e-6),
    "google/gemini-2.5-flash-lite": (0.10e-6, 0.40e-6),
    "anthropic/claude-haiku-5-5": (0.10e-6, 0.50e-6),
    "openai/gpt-6-luna": (0.10e-6, 0.50e-6),
    "z-ai/glm-5.3-flash": (0.08e-6, 0.50e-6),
    "openai/gpt-5-nano": (0.05e-6, 0.40e-6),
    "openai/gpt-5-mini": (0.25e-6, 2.00e-6),
    "openai/gpt-5.6-luna": (0.20e-6, 1.20e-6),
    "google/gemini-3.1-flash-lite": (0.25e-6, 1.50e-6),
    "deepseek/deepseek-v4.1-flash": (0.30e-6, 1.20e-6),
    "google/gemini-2.5-flash": (0.30e-6, 2.50e-6),
    "openai/gpt-5.4-nano": (0.20e-6, 1.25e-6),
}

# v2: NEAR AI list prices from a stored snapshot of /v1/models (USD per MTok), and per-model request extras
_snap = os.environ.get("PRICE_SNAPSHOT")
if _snap and os.path.exists(_snap):
    for _m in json.load(open(_snap)).get("data", []):
        _p = _m.get("pricing") or {}
        if "input" in _p and "output" in _p:
            PRICES[_m["id"]] = (float(_p["input"]) * 1e-6, float(_p["output"]) * 1e-6)
EXTRA = {}      # model -> dict merged into the request body (e.g. thinking switches); set by callers
ALIAS = {}      # variant name -> real model id (a provider variant = model + extras)

_lock = threading.Lock()
_no_temp = set()
SPEND = {"usd": 0.0, "calls": 0, "fails": 0}
POOL = ThreadPoolExecutor(max_workers=CONC)
_key = None
_ledger = None
_calls = None
_cache = {}
_cache_f = None
_keylocks = {}


class BudgetStop(RuntimeError):
    pass


_init_lock = threading.Lock()
_ready = False


def _init():
    global _ready
    if _ready:
        return
    with _init_lock:
        if not _ready:
            _init_locked()
            _ready = True


def _init_locked():
    global _key, _ledger, _calls, _cache_f
    lp = os.path.join(OUT, "ledger.jsonl")
    if os.path.exists(lp):
        for l in open(lp):
            try:
                SPEND["usd"] += json.loads(l).get("cost", 0.0)
                SPEND["calls"] += 1
            except Exception:
                pass
    cp = os.path.join(OUT, "work_cache.jsonl")
    if os.path.exists(cp):
        for l in open(cp):
            try:
                r = json.loads(l)
                _cache[r["key"]] = r["val"]
            except Exception:
                pass
    _ledger = open(lp, "a")
    _calls = open(os.path.join(OUT, "calls.jsonl"), "a")
    _cache_f = open(cp, "a")
    kp = os.path.expanduser(KEY_PATH)
    if not STUB and os.path.exists(kp):      # the analysis scripts run without a key; a model call needs one
        _key = open(kp).read().strip()


def spent():
    _init()
    return SPEND["usd"]


def price(model, tin, tout):
    pi, po = PRICES[ALIAS.get(model, model)]
    return tin * pi + tout * po


def chat(model, system, user, max_tokens, meta, stub_fn=None):
    """One chat call. Returns dict(text, tin, tout, usd, fail)."""
    _init()
    if STUB:
        text = stub_fn() if stub_fn else "{}"
        tin = (len(system) + len(user)) // 4
        tout = max(8, len(text) // 4)
        return {"text": text, "tin": tin, "tout": tout, "usd": price(model, tin, tout), "fail": False}
    ant = BACKEND == "anthropic"
    if ant:
        # no sampling parameters: non-default temperature is rejected on Haiku 5.5 / Sonnet 5.5; thinking stays adaptive
        body = {"model": ALIAS.get(model, model), "max_tokens": max_tokens, "system": system,
                "output_config": {"effort": EFFORT.get(model, EFFORT_DEFAULT)},
                "messages": [{"role": "user", "content": user}]}
        headers = {"x-api-key": _key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    else:
        body = {"model": ALIAS.get(model, model), "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        body.update(EXTRA.get(model, {}))
        headers = {"Authorization": "Bearer " + _key, "Content-Type": "application/json"}
    err = ""
    net_tries, attempt = 0, -1
    while attempt < 5:
        attempt += 1
        with _lock:
            if SPEND["usd"] >= CAP_USD:
                raise BudgetStop(f"cap {CAP_USD} reached at {SPEND['usd']:.4f}")
            use_temp = (not ant) and model not in _no_temp
        if use_temp:
            body["temperature"] = 0
        else:
            body.pop("temperature", None)
        try:
            req = urllib.request.Request(API, data=json.dumps(body).encode(), headers=headers)
            r = json.load(urllib.request.urlopen(req, timeout=180))
            us = r.get("usage") or {}
            if ant:
                text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
                tin = (us.get("input_tokens", 0) + us.get("cache_read_input_tokens", 0)
                       + us.get("cache_creation_input_tokens", 0))
                tout = us.get("output_tokens", 0)   # includes thinking tokens
            else:
                text = r["choices"][0]["message"].get("content") or ""
                tin, tout = us.get("prompt_tokens", 0), us.get("completion_tokens", 0)
                if r["choices"][0].get("finish_reason") == "length" and not text:
                    text = ""   # ran out inside reasoning: counted as an empty reply, still billed
            cost = price(model, tin, tout)
            with _lock:
                SPEND["usd"] += cost
                SPEND["calls"] += 1
                _ledger.write(json.dumps({"ts": round(time.time(), 1), **{k: v for k, v in meta.items() if k != "_full"}, "model": model, "in": tin,
                                          "out": tout, "cost": cost, "cum": round(SPEND["usd"], 6)}) + "\n")
                _ledger.flush()
                full = meta.get("_full")
                m2 = {k: v for k, v in meta.items() if k != "_full"}
                _calls.write(json.dumps({**m2, "model": model, "reply": text[:1500]}) + "\n")
                if full:   # rerunnable stages keep the whole exchange (no key, no headers)
                    with open(os.path.join(OUT, "calls_full.jsonl"), "a") as fh:
                        fh.write(json.dumps({**m2, "model": model, "effort": body.get("output_config", {}).get("effort"),
                                             "max_tokens": max_tokens, "system": system, "user": user, "reply": text,
                                             "in": tin, "out": tout, "cost": cost}) + "\n")
            return {"text": text, "tin": tin, "tout": tout, "usd": cost, "fail": False}
        except urllib.error.HTTPError as e:
            msg = ""
            try:
                msg = e.read().decode()[:300]
            except Exception:
                pass
            err = f"HTTP {e.code} {msg}"
            if e.code in (401, 402, 403) or (e.code == 400 and "credit balance" in msg.lower()):   # out of credit: stop, resume from the checkpoint
                with _lock:
                    _calls.write(json.dumps({**meta, "model": model, "error": err}) + "\n")
                    _calls.flush()
                raise BudgetStop("provider refused the key or its credits: " + err[:160])
            if e.code == 400 and "temperature" in msg.lower() and use_temp:
                with _lock:
                    _no_temp.add(model)
                continue
            ra = 0
            try:
                ra = float(e.headers.get("retry-after") or 0)
            except Exception:
                pass
            time.sleep(min(60, max(ra, (8 if e.code in (429, 529) else 2) + attempt * 4)))
        except Exception as e:  # network, timeout, malformed body
            err = f"{type(e).__name__} {str(e)[:200]}"
            net_tries += 1
            if net_tries <= 20:      # local network or DNS outage: wait it out, do not burn the attempt budget
                time.sleep(min(30, 3 * net_tries))
                attempt -= 1
            else:
                time.sleep(2 + attempt * 4)
    with _lock:
        SPEND["fails"] += 1
        _calls.write(json.dumps({**meta, "model": model, "error": err}) + "\n")
        _calls.flush()
    return {"text": "", "tin": 0, "tout": 0, "usd": 0.0, "fail": True}


def work(key, model, system, user, max_tokens, meta, stub_fn=None):
    """Deterministic work call, made once per key and reused (common random numbers across cells)."""
    _init()
    if BACKEND == "anthropic" and ALIAS.get(model, model).startswith("claude"):
        key = f"{key}|{EFFORT.get(model, EFFORT_DEFAULT)}"
    with _lock:
        if key in _cache:
            return {**_cache[key], "cached": True}
        kl = _keylocks.setdefault(key, threading.Lock())
    with kl:
        with _lock:
            if key in _cache:
                return {**_cache[key], "cached": True}
        r = chat(model, system, user, max_tokens, meta, stub_fn)
        if not r["fail"]:
            with _lock:
                _cache[key] = r
                _cache_f.write(json.dumps({"key": key, "val": r}) + "\n")
                _cache_f.flush()
        return {**r, "cached": False}


def parse_json(txt):
    """Lenient: last {...} object in the reply."""
    import re
    t = txt.strip()
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", t, re.S))):
        try:
            return json.loads(m.group(0))
        except Exception:
            try:
                return json.loads(m.group(0).replace("'", '"'))
            except Exception:
                continue
    return None
