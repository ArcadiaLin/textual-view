"""Call accounting and exact algorithms for explicitly restricted plan spaces.

No assumptions about the hidden decoder, cache, or billing implementation are made.
The HTTP client never retries automatically and counts failed attempts as work.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
from pathlib import Path


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def append(path, obj):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_credentials(path):
    """Read only known .env keys, without shell evaluation or credential output."""
    allowed = {"X-goog-api-key", "GEMINI_API_KEY", "GEMINI_DECISION_ENDPOINT", "GEMINI_DECISION_MODEL", "GEMINI_PROXY"}
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and key in allowed and key not in os.environ:
                os.environ[key] = value.strip().strip('"').strip("'")


def probability(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Response is not a finite probability")
    return value


def parse_answers(payload, body):
    answers = body["answers"]
    if set(answers) != set(payload["questions"]):
        raise ValueError("Missing or extra question answers")
    result = {}
    for key, q in payload["questions"].items():
        a = answers[key]
        if q["type"] == "noul":
            result[key] = probability(a["noul"])
        elif q["type"] == "choice":
            probs = a["probabilities"]
            if set(probs) != set(q["criteria"]):
                raise ValueError("Choice options differ from request")
            result[key] = {k: probability(v) for k, v in probs.items()}
            if abs(sum(result[key].values()) - 1) > .001:
                raise ValueError("Choice distribution is not normalized")
        else:
            raise ValueError("Unverified primitive")
    return result


def joint_marginals(probs, count):
    """Keys c010 encode labels in original task order, without exclusivity loss."""
    expected = {"c" + format(i, f"0{count}b") for i in range(2 ** count)}
    if set(probs) != expected:
        raise ValueError("Joint configurations must cover the entire Boolean cube")
    return [sum(p for key, p in probs.items() if key[j + 1] == "1") for j in range(count)]


def usage_fields(body):
    raw = body.get("usage", body.get("usageMetadata"))
    raw = raw if isinstance(raw, dict) else {}
    def first(keys):
        for k in keys:
            if k in raw and raw[k] is not None:
                return int(raw[k])
        return None
    return {"reported_input_tokens": first(["total_input_tokens", "input_tokens", "promptTokenCount", "prompt_tokens"]),
            "reported_output_tokens": first(["total_output_tokens", "output_tokens", "candidatesTokenCount", "completion_tokens"]),
            "reported_cached_tokens": first(["cached_input_tokens", "cachedContentTokenCount", "cached_tokens"]),
            "usage_raw": raw}


class AuditedClient:
    def __init__(self, trace, cache_dir, max_attempts=180, timeout=45):
        self.trace, self.cache = Path(trace), Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.endpoint = os.environ.get("GEMINI_DECISION_ENDPOINT", "https://generativelanguage.googleapis.com/v1beta/decisions")
        self.model = os.environ.get("GEMINI_DECISION_MODEL", "gemini-decision-1")
        self._key = os.environ.get("X-goog-api-key") or os.environ.get("GEMINI_API_KEY")
        if not self._key:
            raise ValueError("No Gemini credential configured")
        proxy = os.environ.get("GEMINI_PROXY", "http://127.0.0.1:10809")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy} if proxy else {}))
        self.max_attempts, self.timeout, self.attempts = max_attempts, timeout, 0

    def call(self, payload, metadata, replay=False):
        key = digest({"endpoint": self.endpoint, "payload": payload, "schema": 1})
        cache_path = self.cache / f"{key}.json"
        base = {"metadata": metadata, "request_key": key, "payload": payload,
                "serialized_payload_bytes": len(json.dumps(payload, ensure_ascii=False).encode()), "usd": None}
        start = time.perf_counter()
        if replay:
            body = json.loads(cache_path.read_text())
            parsed = parse_answers(payload, body)
            rec = {**base, "source": "result-cache", "response": body, "parsed": parsed,
                   "seconds": time.perf_counter() - start, "http_attempts": 0,
                   "reported_input_tokens": 0, "reported_output_tokens": 0,
                   "reported_cached_tokens": None, "usage_raw": None}
        else:
            if self.attempts >= self.max_attempts:
                raise RuntimeError("Per-run HTTP attempt budget exhausted")
            self.attempts += 1
            # Persist intent before network I/O, including attempts interrupted by a stop.
            append(self.trace.with_name("attempts.jsonl"), {**base, "attempt": self.attempts})
            req = urllib.request.Request(self.endpoint, data=json.dumps(payload).encode(),
                headers={"X-goog-api-key": self._key, "Content-Type": "application/json"}, method="POST")
            body = None
            try:
                with self.opener.open(req, timeout=self.timeout) as resp:
                    body = json.load(resp)
                parsed = parse_answers(payload, body)
            except Exception as exc:
                rec = {**base, "source": "live", "http_attempts": 1, "seconds": time.perf_counter() - start,
                       "error_type": type(exc).__name__, "http_status": getattr(exc, "code", None)}
                if body is not None:
                    rec.update(response=body, **usage_fields(body))
                append(self.trace, rec)
                return rec
            rec = {**base, "source": "live", "response": body, "parsed": parsed,
                   "seconds": time.perf_counter() - start, "http_attempts": 1, **usage_fields(body)}
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(body, ensure_ascii=False))
            tmp.replace(cache_path)
        append(self.trace, rec)
        return rec


def partition_dp(count, actions, risk_budget=0):
    """Shortest path over ordered tasks and integer risk units.

    actions(i) yields {stop, cost, risk, ...}; each covers [i, stop).
    Optimal ONLY for this finite action set, fixed order, additive costs/risks,
    and fixed cache state. Risk units are supplied externally, not inferred
    to be calibrated probabilities by this algorithm.
    """
    if count < 0 or risk_budget < 0:
        raise ValueError("Negative problem size or budget")
    states = {(0, 0): (0., [])}
    for i in range(count):
        options = list(actions(i))
        for action in options:
            if not i < action["stop"] <= count or action["risk"] < 0 or int(action["risk"]) != action["risk"]:
                raise ValueError("Invalid interval or noninteger risk")
            if not math.isfinite(action["cost"]) or action["cost"] < 0:
                raise ValueError("Costs must be finite and nonnegative")
        for risk in range(risk_budget + 1):
            if (i, risk) not in states:
                continue
            cost, path = states[i, risk]
            for action in options:
                r2 = risk + action["risk"]
                if r2 > risk_budget:
                    continue
                key = action["stop"], r2
                candidate = cost + action["cost"]
                if key not in states or candidate < states[key][0]:
                    states[key] = candidate, path + [action]
    feasible = [(v[0], r, v[1]) for (i, r), v in states.items() if i == count]
    if not feasible:
        return None
    cost, risk, path = min(feasible, key=lambda x: (x[0], x[1]))
    return {"cost": cost, "risk_units": risk, "actions": path}
