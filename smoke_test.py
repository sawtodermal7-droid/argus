#!/usr/bin/env python3
"""Smoke test for a RUNNING Argus server. Standard library only, works on
Windows, Mac and Linux.

Examples:
  python smoke_test.py --secret YOUR_WEBHOOK_SECRET
  python smoke_test.py --secret YOUR_WEBHOOK_SECRET --api-key YOUR_API_KEY --check-auth
  python smoke_test.py --secret YOUR_WEBHOOK_SECRET --no-worker     (stage 3+)

Use --no-worker from stage 3 onwards: the fake repo used here does not exist on
GitHub, so the real worker cannot finish a review for it.
"""
import argparse
import hashlib
import hmac
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

PASS, FAIL = 0, 0


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def http(method, url, body=None, headers=None):
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, _parse(r.read())
    except urllib.error.HTTPError as e:
        return e.code, _parse(e.read())
    except Exception as e:  # connection refused, timeout, ...
        return 0, str(e)


def _parse(raw: bytes):
    try:
        return json.loads(raw)
    except Exception:
        return raw.decode(errors="replace")


def check(name: str, ok: bool, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        print(f"  FAIL  {name}   -> {detail}")


def pr_payload(action="opened", sha=None, number=7, repo=None):
    return {
        "action": action,
        "repository": {"full_name": repo},
        "pull_request": {"number": number, "head": {"sha": sha}},
        "installation": {"id": 1},
    }


def post(base, secret, payload, event="pull_request", delivery=None, signature=None, raw=None):
    body = raw if raw is not None else json.dumps(payload).encode()
    headers = {
        "Content-Type": "application/json",
        "X-GitHub-Event": event,
        "X-GitHub-Delivery": delivery or uuid.uuid4().hex,
    }
    sig = signature if signature is not None else sign(secret, body)
    if sig != "":
        headers["X-Hub-Signature-256"] = sig
    return http("POST", f"{base}/webhooks/github", body, headers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--secret", required=True, help="GITHUB_WEBHOOK_SECRET from your .env")
    ap.add_argument("--api-key", default="", help="API_KEY (stage 3+), sent as X-API-Key")
    ap.add_argument("--check-auth", action="store_true", help="also test that /runs rejects missing/wrong key")
    ap.add_argument("--no-worker", action="store_true", help="skip waiting for the worker to finish the run")
    ap.add_argument("--wait", type=int, default=30, help="seconds to wait for the worker")
    ap.add_argument("--send-one", action="store_true", help="send a single signed 'opened PR' webhook and print the response (for failure tests)")
    a = ap.parse_args()
    base, secret = a.base.rstrip("/"), a.secret
    auth = {"X-API-Key": a.api_key} if a.api_key else {}

    if a.send_one:
        one = pr_payload(sha=uuid.uuid4().hex + "00000000", repo=f"smoke/{uuid.uuid4().hex[:8]}")
        one["pull_request"]["head"]["sha"] = one["pull_request"]["head"]["sha"][:40]
        print(post(base, secret, one))
        return

    repo = f"smoke/{uuid.uuid4().hex[:8]}"          # unique each run, so reruns never collide
    sha1, sha2 = uuid.uuid4().hex + "00000000", uuid.uuid4().hex + "11111111"
    sha1, sha2 = sha1[:40], sha2[:40]

    print("\n[Health]")
    s, b = http("GET", f"{base}/health")
    check("GET /health returns 200", s == 200, (s, b))
    if s == 0:
        print("\nServer not reachable. Is `docker compose up` running?")
        sys.exit(2)
    db_ok = isinstance(b, dict) and (b.get("db") == "ok" or b.get("database") in ("ok", "connected"))
    check("health reports database ok", db_ok, b)

    print("\n[Signature and security]")
    s, _ = post(base, secret, pr_payload(sha=sha1, repo=repo), signature="sha256=" + "0" * 64)
    check("wrong signature -> 401", s == 401, s)
    s, _ = post(base, secret, pr_payload(sha=sha1, repo=repo), signature="")
    check("missing signature -> 401", s == 401, s)
    s, _ = post(base, secret, pr_payload(sha=sha1, repo=repo), signature="sha1=abc")
    check("wrong signature prefix -> 401", s == 401, s)
    s, _ = post(base, "a-different-secret", pr_payload(sha=sha1, repo=repo))
    check("signed with a different secret -> 401", s == 401, s)

    print("\n[Event filtering]")
    s, b = post(base, secret, {"zen": "hi"}, event="ping")
    check("ping -> 200", s == 200, (s, b))
    s, b = post(base, secret, {"ref": "main"}, event="push")
    check("push event ignored (200, status ignored)", s == 200 and isinstance(b, dict) and b.get("status") == "ignored", (s, b))
    s, b = post(base, secret, pr_payload(action="closed", sha=sha1, repo=repo))
    check("PR closed ignored", s == 200 and isinstance(b, dict) and b.get("status") == "ignored", (s, b))
    s, b = post(base, secret, pr_payload(action="labeled", sha=sha1, repo=repo))
    check("PR labeled ignored", s == 200 and isinstance(b, dict) and b.get("status") == "ignored", (s, b))
    s, b = post(base, secret, {"action": "opened"})
    check("malformed payload (valid signature) -> 400", s == 400, (s, b))
    s, b = post(base, secret, None, raw=b"this is not json")
    check("non-JSON body (valid signature) -> 400", s == 400, (s, b))

    print("\n[Queueing and idempotency]")
    d1 = uuid.uuid4().hex
    s, b = post(base, secret, pr_payload(sha=sha1, repo=repo), delivery=d1)
    check("opened PR -> 202 queued", s == 202 and isinstance(b, dict) and b.get("status") == "queued", (s, b))
    run1 = b.get("run_id") if isinstance(b, dict) else None
    s, b = post(base, secret, pr_payload(sha=sha1, repo=repo), delivery=d1)
    check("same delivery again -> duplicate_delivery", s == 200 and isinstance(b, dict) and b.get("status") == "duplicate_delivery", (s, b))
    s, b = post(base, secret, pr_payload(action="synchronize", sha=sha1, repo=repo))
    check("same commit, new delivery -> duplicate_commit", s == 200 and isinstance(b, dict) and b.get("status") == "duplicate_commit", (s, b))
    s, b = post(base, secret, pr_payload(action="synchronize", sha=sha2, repo=repo))
    check("new commit on same PR -> 202 queued", s == 202 and isinstance(b, dict) and b.get("status") == "queued", (s, b))
    run2 = b.get("run_id") if isinstance(b, dict) else None
    check("two different commits give two different runs", run1 and run2 and run1 != run2, (run1, run2))

    print("\n[Concurrency: duplicates arriving at the same moment]")
    same_delivery = uuid.uuid4().hex
    p = pr_payload(sha=uuid.uuid4().hex[:32] + "22222222", repo=repo, number=8)
    with ThreadPoolExecutor(10) as ex:
        results = list(ex.map(lambda _: post(base, secret, p, delivery=same_delivery), range(10)))
    codes = [r[0] for r in results]
    check("10 identical deliveries in parallel: exactly one 202", codes.count(202) == 1, codes)
    check("10 identical deliveries in parallel: no 5xx errors", all(c < 500 and c != 0 for c in codes), codes)

    p2 = pr_payload(action="synchronize", sha=uuid.uuid4().hex[:32] + "33333333", repo=repo, number=9)
    with ThreadPoolExecutor(10) as ex:
        results = list(ex.map(lambda _: post(base, secret, p2), range(10)))   # new delivery id each time
    codes = [r[0] for r in results]
    check("10 different deliveries, same commit, in parallel: exactly one 202", codes.count(202) == 1, codes)
    check("same, no 5xx errors", all(c < 500 and c != 0 for c in codes), codes)

    print("\n[Run status endpoints]")
    if run1:
        s, b = http("GET", f"{base}/runs/{run1}", headers=auth)
        got_repo = b.get("repo") or b.get("repo_full_name") if isinstance(b, dict) else None
        check("GET /runs/{id} -> 200 with fields", s == 200 and got_repo == repo and b.get("head_sha") == sha1, (s, b))
    s, b = http("GET", f"{base}/runs", headers=auth)
    check("GET /runs -> 200 list", s == 200 and isinstance(b, list), (s, str(b)[:200]))
    if isinstance(b, list):
        mine = [r for r in b if (r.get("repo") or r.get("repo_full_name")) == repo]
        check("GET /runs includes my runs", len(mine) >= 1, f"{len(mine)} found in the latest {len(b)}")
        stamps = [r.get("created_at", "") for r in b]
        check("GET /runs is sorted newest first", stamps == sorted(stamps, reverse=True), stamps[:3])
    s, _ = http("GET", f"{base}/runs/999999999", headers=auth)
    s2, _ = http("GET", f"{base}/runs/{uuid.uuid4()}", headers=auth)
    check("unknown run id -> 404 (integer id, or UUID id)", s == 404 or s2 == 404, f"integer id gave {s}, uuid gave {s2}")
    s, _ = http("GET", f"{base}/runs/not-an-id", headers=auth)
    check("invalid run id -> 422", s == 422, s)

    if a.check_auth:
        print("\n[API key protection (stage 3+)]")
        s, _ = http("GET", f"{base}/runs")
        check("/runs without key -> 401", s == 401, s)
        s, _ = http("GET", f"{base}/runs", headers={"X-API-Key": "wrong-key"})
        check("/runs with wrong key -> 401", s == 401, s)
        s, _ = http("GET", f"{base}/health")
        check("/health stays open -> 200", s == 200, s)

    if not a.no_worker and run1:
        print(f"\n[Worker] waiting up to {a.wait}s for run {run1[:8]} ...")
        status, deadline = None, time.time() + a.wait
        while time.time() < deadline:
            s, b = http("GET", f"{base}/runs/{run1}", headers=auth)
            status = b.get("status") if isinstance(b, dict) else None
            if status in ("completed", "failed"):
                break
            time.sleep(1)
        check("worker finished the run as 'completed'", status == "completed", f"last status: {status} (is the worker container running?)")

    print(f"\nResult: {PASS} passed, {FAIL} failed")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
