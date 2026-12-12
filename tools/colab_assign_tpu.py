#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""TPU v6e-1 / v5e-1 provisioner, v1beta/runtimes LRO client, and browser-session adopter.

3-step acquisition sequence for true TPU v6e-1 (Trillium) and TPU v5e-1:
  1. Adopt any live runtime first (0 wait): queries BOTH
     GET https://colab.research.google.com/tun/m/assignments AND
     GET https://colaboratory.googleapis.com/v1beta/runtimes, registering any active
     matching accelerator directly into ~/.config/colab-cli/sessions.json.
  2. Official Colab Public REST API (https://colaboratory.googleapis.com/v1beta/runtimes):
     queries runtimespecs.list for VARIANT_TPU / V6E1 eligibility, calls
     POST /v1beta/runtimes?requestId=<UUID4>&runtimeId=<name>, and polls the async
     Long-Running Operation (GET /v1/{op["name"]}) with AIP-155 idempotency (zero 240s 502).
  3. Same-hash legacy /tun/m/assign reconciler fallback (discussion #141): holds ONE fixed
     notebook_hash UUID across POST + 150s GET/list_assignments polling window.
"""

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

os.environ.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "300")

from colab_cli.auth import AuthProvider
from colab_cli.client import (
    Accelerator,
    Assignment,
    ColabRequestError,
    PostAssignmentResponse,
    Variant,
    resolve_assign_shape,
)
from colab_cli.common import State
from colab_cli.state import SessionState
from colab_cli.utils import get_status_code

PUBLIC_API_BASE = "https://colaboratory.googleapis.com"
TPU_MAP = {
    "v6e1": Accelerator.V6E1,
    "v5e1": Accelerator.V5E1,
}


def parse_rfc3339(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def register_tunnel_assignment(state: State, session_name: str, res, accel: Accelerator) -> SessionState:
    rpi = getattr(res, "runtime_proxy_info", None)
    token = rpi.token if rpi is not None else getattr(res, "runtime_proxy_token", "")
    url = rpi.url if rpi is not None else ""
    exp = rpi.expires_at() if rpi is not None else None
    endpoint = res.endpoint
    mshape = getattr(res, "shape", None) or "STANDARD"
    if hasattr(mshape, "value"):
        mshape = mshape.value
    s = SessionState(
        name=session_name,
        token=token,
        url=url,
        endpoint=endpoint,
        token_expires_at=exp,
        variant=Variant.TPU.value,
        accelerator=accel.value,
        machine_shape=str(mshape),
    )
    state.store.add(s)
    return s


def register_public_runtime(state: State, session_name: str, rt: dict, accel: Accelerator) -> SessionState:
    conn = rt.get("connectionInfo") or rt.get("runtimeProxyInfo") or {}
    token = conn.get("token", "")
    url = conn.get("url", "")
    exp = parse_rfc3339(conn.get("expireTime"))
    if exp is None and conn.get("tokenExpiresInSeconds"):
        exp = datetime.now(timezone.utc) + timedelta(seconds=int(conn["tokenExpiresInSeconds"]))
    endpoint = rt.get("name") or rt.get("endpoint") or session_name
    spec = rt.get("runtimeSpec") or {}
    mshape = spec.get("machineShape") or "STANDARD"
    s = SessionState(
        name=session_name,
        token=token,
        url=url,
        endpoint=endpoint,
        token_expires_at=exp,
        variant=Variant.TPU.value,
        accelerator=accel.value,
        machine_shape=str(mshape),
    )
    state.store.add(s)
    return s


def assignment_matches_accel(obj, accel: Accelerator) -> bool:
    want = accel.value.upper()
    a_acc = str(getattr(obj, "accelerator", "") or "").upper()
    ep = str(getattr(obj, "endpoint", "") or "").lower()
    if want == "V6E1":
        if "V6E" in a_acc or "v6e" in ep:
            return True
        if a_acc and "V6E" not in a_acc:
            return False
        if ep and ("v5e" in ep or "tpu-v2" in ep or "gpu" in ep or "cpu" in ep):
            return False
        return "v6e" in ep
    if want == "V5E1":
        if "V5E" in a_acc or "v5e" in ep:
            return True
        if a_acc and "V5E" not in a_acc:
            return False
        return "v5e" in ep
    return want in a_acc or want.lower() in ep


def find_matching_tunnel(assignments, accel: Accelerator, ignore_endpoints: set[str]):
    for a in assignments:
        if a.endpoint in ignore_endpoints:
            continue
        if assignment_matches_accel(a, accel):
            return a
    return None


def find_matching_public(runtimes: list[dict], accel: Accelerator):
    want = accel.value.upper()
    for rt in runtimes:
        spec = rt.get("runtimeSpec") or {}
        acc = str(spec.get("accelerator", "")).upper()
        var = str(spec.get("variant", "")).upper()
        if want in acc or (want == "V6E1" and "V6E" in acc) or (want == "V5E1" and "V5E" in acc):
            if "TPU" in var or want in acc:
                return rt
    return None


def public_headers(quota_project: Optional[str]) -> dict[str, str]:
    h = {"Accept": "application/json", "Content-Type": "application/json"}
    if quota_project:
        h["x-goog-user-project"] = quota_project
    return h


def log_google_error(prefix: str, resp: requests.Response) -> None:
    try:
        j = resp.json()
        err = j.get("error", {})
        msg = err.get("message", resp.text[:400])
        print(f"{prefix} HTTP {resp.status_code}: {msg}", file=sys.stderr, flush=True)
        for d in err.get("details", []):
            if d.get("@type", "").endswith("ErrorInfo"):
                print(
                    f"{prefix} ErrorInfo reason={d.get('reason')} domain={d.get('domain')} metadata={d.get('metadata')}",
                    file=sys.stderr,
                    flush=True,
                )
    except Exception:
        print(f"{prefix} HTTP {resp.status_code}: {resp.text[:400]}", file=sys.stderr, flush=True)


def list_public_runtimes(sess, quota_project: Optional[str]) -> tuple[Optional[list[dict]], int]:
    r = sess.get(f"{PUBLIC_API_BASE}/v1beta/runtimes", headers=public_headers(quota_project), timeout=30)
    if not r.ok:
        log_google_error("[public-api GET /v1beta/runtimes]", r)
        return None, r.status_code
    data = r.json()
    return data.get("runtimes", []), r.status_code


def provision_via_public_api(
    state: State,
    session_name: str,
    accel: Accelerator,
    quota_project: Optional[str],
    lro_timeout_s: int,
) -> tuple[bool, Optional[str]]:
    sess = state.client.session
    hdrs = public_headers(quota_project)
    r_specs = sess.get(f"{PUBLIC_API_BASE}/v1beta/runtimespecs", headers=hdrs, timeout=30)
    if not r_specs.ok:
        log_google_error("[public-api GET /v1beta/runtimespecs]", r_specs)
        return False, f"runtimespecs_http_{r_specs.status_code}"

    specs = r_specs.json().get("runtimeSpecs", [])
    want_acc = accel.value.upper()
    chosen_key = None
    for sp in specs:
        key = sp.get("key") or {}
        if str(key.get("variant", "")).upper() == "VARIANT_TPU" and str(key.get("accelerator", "")).upper() == want_acc:
            print(
                f"[public-api] Found RuntimeSpec key={key} eligible={sp.get('eligible')} status={sp.get('status')}",
                flush=True,
            )
            if sp.get("eligible", True):
                chosen_key = key
                break
    if chosen_key is None:
        return False, f"no_eligible_spec_{want_acc}"

    req_id = str(uuid.uuid4())
    runtime_id = session_name
    create_url = f"{PUBLIC_API_BASE}/v1beta/runtimes"
    params = {"requestId": req_id, "runtimeId": runtime_id}
    body = {"runtimeSpec": chosen_key}

    for attempt in range(1, 3):
        print(f"[public-api] POST /v1beta/runtimes attempt {attempt} runtimeId={runtime_id} requestId={req_id}", flush=True)
        r_create = sess.post(create_url, headers=hdrs, params=params, data=json.dumps(body), timeout=60)
        if not r_create.ok:
            log_google_error("[public-api POST /v1beta/runtimes]", r_create)
            return False, f"create_http_{r_create.status_code}"

        op = r_create.json()
        op_name = op.get("name", "")
        if op.get("done") and op.get("response"):
            rt = op["response"]
            s = register_public_runtime(state, session_name, rt, accel)
            print(f"[public-api] READY immediately: '{s.name}' -> {s.endpoint}", flush=True)
            return True, None

        t0 = time.monotonic()
        while time.monotonic() - t0 < lro_timeout_s:
            time.sleep(5)
            r_op = sess.get(f"{PUBLIC_API_BASE}/v1/{op_name}", headers=hdrs, timeout=30)
            if not r_op.ok:
                log_google_error("[public-api GET LRO]", r_op)
                continue
            op = r_op.json()
            if not op.get("done"):
                elapsed = int(time.monotonic() - t0)
                print(f"[public-api] LRO {op_name} running ({elapsed}s)...", flush=True)
                continue
            if "error" in op:
                err = op["error"]
                status_str = str(err.get("status", ""))
                print(f"[public-api] LRO error: {json.dumps(err)}", file=sys.stderr, flush=True)
                if "DEADLINE_EXCEEDED" in status_str and attempt < 2:
                    break
                return False, f"lro_error_{err.get('code')}_{status_str}"
            rt = op.get("response") or {}
            if not (rt.get("connectionInfo") or rt.get("runtimeProxyInfo")):
                r_get = sess.get(f"{PUBLIC_API_BASE}/v1beta/runtimes/{runtime_id}", headers=hdrs, timeout=30)
                if r_get.ok:
                    rt = r_get.json()
            s = register_public_runtime(state, session_name, rt, accel)
            print(f"[public-api] READY via LRO in {time.monotonic() - t0:.1f}s: '{s.name}' -> {s.endpoint}", flush=True)
            return True, None

    return False, "lro_timeout"


def main() -> int:
    ap = argparse.ArgumentParser(description="TPU v6e-1 / v5e-1 Public API + same-hash reconciler & browser adopter")
    ap.add_argument("-s", "--session", default="ernie55-v6e1", help="Local session name")
    ap.add_argument("--config", default="", help="Optional isolated sessions.json config path")
    ap.add_argument("--tpu", default="v6e1", choices=sorted(TPU_MAP.keys()), help="TPU accelerator")
    ap.add_argument("--adopt-only", action="store_true", help="Only adopt an existing active assignment")
    ap.add_argument("--skip-public-api", action="store_true", help="Skip /v1beta/runtimes and go straight to /tun/m/assign")
    ap.add_argument("--skip-tunnel", action="store_true", help="Skip legacy /tun/m/assign fallback")
    ap.add_argument("--quota-project", default=os.getenv("COLAB_QUOTA_PROJECT", ""), help="Optional GCP quota project for v1beta")
    ap.add_argument("--cycles", type=int, default=1, help="Max tunnel POST+reconcile cycles on the same UUID")
    ap.add_argument("--poll-seconds", type=int, default=150, help="Tunnel reconciliation window after 502/timeout")
    ap.add_argument("--poll-interval", type=int, default=10, help="Seconds between tunnel reconciliation polls")
    ap.add_argument("--lro-timeout", type=int, default=420, help="Max seconds to wait on v1beta LRO")
    ap.add_argument("--unassign-on-abort", action="store_true", help="Clean up newly created orphans on abort")
    ap.add_argument("--json-out", default="", help="Write JSON status receipt")
    args = ap.parse_args()

    accel = TPU_MAP[args.tpu.lower()]
    shape = resolve_assign_shape(accel, high_mem=False)
    quota_proj = args.quota_project.strip() or None

    state = State()
    if args.config:
        state.config_path = args.config
    state.auth_provider = AuthProvider.OAUTH2
    client = state.client
    receipt = {"session": args.session, "accelerator": accel.value, "adopted": False, "source": None, "ok": False}

    def emit_receipt():
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(receipt, f, indent=2)
                f.write("\n")

    # Step 1: Adopt any active matching runtime from BOTH /tun/m/assignments and /v1beta/runtimes (0 wait).
    existing_tunnel = client.list_assignments()
    pre_endpoints = {a.endpoint for a in existing_tunnel}
    m_tun = find_matching_tunnel(existing_tunnel, accel, set())
    if m_tun is not None:
        s = register_tunnel_assignment(state, args.session, m_tun, accel)
        receipt.update({"ok": True, "adopted": True, "source": "tunnel_adopt", "endpoint": s.endpoint})
        emit_receipt()
        print(f"[colab-assign] Adopted live tunnel {accel.value} session '{s.name}' -> {s.endpoint}", flush=True)
        return 0

    if not args.skip_public_api:
        pub_rts, _ = list_public_runtimes(client.session, quota_proj)
        if pub_rts:
            m_pub = find_matching_public(pub_rts, accel)
            if m_pub is not None:
                s = register_public_runtime(state, args.session, m_pub, accel)
                receipt.update({"ok": True, "adopted": True, "source": "v1beta_adopt", "endpoint": s.endpoint})
                emit_receipt()
                print(f"[colab-assign] Adopted live v1beta {accel.value} session '{s.name}' -> {s.endpoint}", flush=True)
                return 0

    if args.adopt_only:
        receipt["error"] = f"no_active_{accel.value}_to_adopt"
        emit_receipt()
        print(f"[colab-assign] No active {accel.value} assignment found to adopt.", file=sys.stderr, flush=True)
        return 2

    # Step 2: Provision via official Colab Public REST API (/v1beta/runtimes LRO).
    if not args.skip_public_api:
        ok_pub, pub_err = provision_via_public_api(state, args.session, accel, quota_proj, args.lro_timeout)
        if ok_pub:
            s = state.store.get(args.session)
            receipt.update({"ok": True, "adopted": False, "source": "v1beta_create", "endpoint": s.endpoint if s else ""})
            emit_receipt()
            return 0
        receipt["v1beta_error"] = pub_err

    if args.skip_tunnel:
        emit_receipt()
        return 1

    def cleanup_new_orphans(keep_endpoint: Optional[str] = None) -> None:
        if not args.unassign_on_abort:
            return
        try:
            for a in client.list_assignments():
                if a.endpoint in pre_endpoints:
                    continue
                if keep_endpoint and a.endpoint == keep_endpoint:
                    continue
                print(
                    f"[colab-assign] Unassigning orphan/mismatched assignment {a.endpoint} "
                    f"(accel={getattr(a, 'accelerator', '')})",
                    file=sys.stderr,
                    flush=True,
                )
                try:
                    client.unassign(a.endpoint)
                except Exception as ue:
                    print(f"[colab-assign] Unassign warning for {a.endpoint}: {ue}", file=sys.stderr, flush=True)
        except Exception as le:
            print(f"[colab-assign] Cleanup list_assignments warning: {le}", file=sys.stderr, flush=True)

    # Step 3: Fallback to fixed-UUID same-hash /tun/m/assign + reconciliation.
    nbh = uuid.uuid4()
    print(f"[colab-assign] Falling back to same-hash tunnel assign ({accel.value}) nbh={nbh}", flush=True)

    for cycle in range(1, args.cycles + 1):
        t0 = time.monotonic()
        try:
            g = client._get_assignment(nbh, Variant.TPU, accel, shape)
            if isinstance(g, Assignment):
                if not assignment_matches_accel(g, accel):
                    print(
                        f"[colab-assign] Mismatched GET assignment {g.endpoint} "
                        f"(want {accel.value}, got {getattr(g, 'accelerator', '')}) — unassigning immediately",
                        file=sys.stderr,
                        flush=True,
                    )
                    try:
                        client.unassign(g.endpoint)
                    except Exception:
                        pass
                    cleanup_new_orphans()
                    receipt["tunnel_error"] = "mismatched_accelerator"
                    emit_receipt()
                    return 4
                s = register_tunnel_assignment(state, args.session, g, accel)
                cleanup_new_orphans(keep_endpoint=s.endpoint)
                receipt.update({"ok": True, "adopted": False, "source": "tunnel_get", "endpoint": s.endpoint})
                emit_receipt()
                print(f"[colab-assign] Reconciled via GET on cycle {cycle}: '{s.name}' -> {s.endpoint}", flush=True)
                return 0
            print(f"[colab-assign] Cycle {cycle}/{args.cycles}: issuing POST /tun/m/assign ({accel.value})...", flush=True)
            res = client._post_assignment(nbh, g.token, Variant.TPU, accel, shape)
            if isinstance(res, (PostAssignmentResponse, Assignment)):
                if not assignment_matches_accel(res, accel):
                    print(
                        f"[colab-assign] Mismatched POST assignment {res.endpoint} "
                        f"(want {accel.value}, got {getattr(res, 'accelerator', '')}) — unassigning immediately",
                        file=sys.stderr,
                        flush=True,
                    )
                    try:
                        client.unassign(res.endpoint)
                    except Exception:
                        pass
                    cleanup_new_orphans()
                    receipt["tunnel_error"] = "mismatched_accelerator"
                    emit_receipt()
                    return 4
                s = register_tunnel_assignment(state, args.session, res, accel)
                cleanup_new_orphans(keep_endpoint=s.endpoint)
                receipt.update({"ok": True, "adopted": False, "source": "tunnel_post", "endpoint": s.endpoint})
                emit_receipt()
                print(f"[colab-assign] READY in {time.monotonic() - t0:.1f}s: '{s.name}' -> {s.endpoint}", flush=True)
                return 0
        except (ColabRequestError, requests.exceptions.ReadTimeout) as e:
            dt = time.monotonic() - t0
            status = get_status_code(e) if isinstance(e, ColabRequestError) else None
            print(f"[colab-assign] Cycle {cycle} POST ended after {dt:.1f}s (status={status}): {e}", file=sys.stderr, flush=True)
            receipt["tunnel_error"] = f"status_{status}"
            if status in (400, 401, 403, 412):
                cleanup_new_orphans()
                emit_receipt()
                return 3
            if status is not None and status not in (502, 503, 504):
                cleanup_new_orphans()
                emit_receipt()
                raise

            polls = max(1, args.poll_seconds // max(1, args.poll_interval))
            for p in range(1, polls + 1):
                time.sleep(args.poll_interval)
                try:
                    g2 = client._get_assignment(nbh, Variant.TPU, accel, shape)
                    if isinstance(g2, Assignment):
                        if not assignment_matches_accel(g2, accel):
                            try:
                                client.unassign(g2.endpoint)
                            except Exception:
                                pass
                            continue
                        s = register_tunnel_assignment(state, args.session, g2, accel)
                        cleanup_new_orphans(keep_endpoint=s.endpoint)
                        receipt.update({"ok": True, "adopted": False, "source": "tunnel_reconcile_get", "endpoint": s.endpoint})
                        emit_receipt()
                        print(f"[colab-assign] Reconciled via GET poll {p}/{polls}: '{s.name}' -> {s.endpoint}", flush=True)
                        return 0
                except Exception as ge:
                    print(f"[colab-assign] GET poll {p}/{polls} warning: {ge}", file=sys.stderr, flush=True)
                try:
                    cur_list = client.list_assignments()
                    m = find_matching_tunnel(cur_list, accel, pre_endpoints)
                    if m is not None:
                        s = register_tunnel_assignment(state, args.session, m, accel)
                        cleanup_new_orphans(keep_endpoint=s.endpoint)
                        receipt.update({"ok": True, "adopted": False, "source": "tunnel_reconcile_list", "endpoint": s.endpoint})
                        emit_receipt()
                        print(f"[colab-assign] Reconciled via list poll {p}/{polls}: '{s.name}' -> {s.endpoint}", flush=True)
                        return 0
                except Exception as le:
                    print(f"[colab-assign] list poll {p}/{polls} warning: {le}", file=sys.stderr, flush=True)
                print(f"[colab-assign] Poll {p}/{polls} ({p * args.poll_interval}s/{args.poll_seconds}s): still booting...", flush=True)

    cleanup_new_orphans()
    emit_receipt()
    print(f"[colab-assign] Failed to acquire {accel.value}.", file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
