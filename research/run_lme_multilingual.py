#!/usr/bin/env python3
"""
Stratified 60-Tenant LongMemEval-S Evaluation (Standard EN, Cross-Lingual UK->EN / Cyrillic->EN, Paraphrase EN)
with top_buckets ablation (96 vs 256), per-category breakdown across all 6 LongMemEval-S categories,
and offline asymmetric RRF weight sweep.

Uses live ACL hot-reload and ephemeral scopes (`drop_scope` + byte-exact ACL restore in `finally:`).
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional, Tuple


def _atomic_write_bytes(path: Path, raw: bytes, mode: int = 0o600) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp_{os.getpid()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def http_req(
    url: str,
    method: str = "GET",
    payload: Optional[dict[str, Any]] = None,
    token: Optional[str] = None,
    timeout: float = 300.0,
) -> Tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}
    r1 = sum(1 for r in records if r["rank"] <= 1)
    r3 = sum(1 for r in records if r["rank"] <= 3)
    r5 = sum(1 for r in records if r["rank"] <= 5)
    r10 = sum(1 for r in records if r["rank"] <= 10)
    ans5 = sum(1 for r in records if r["ans_in_top5"])
    mrr = sum((1.0 / r["rank"] if r["rank"] < 99 else 0.0) for r in records) / n
    avg_ms = sum(r["recall_ms"] for r in records) / n
    return {
        "n": n,
        "r1": r1, "r1_pct": round(100.0 * r1 / n, 2),
        "r3": r3, "r3_pct": round(100.0 * r3 / n, 2),
        "r5": r5, "r5_pct": round(100.0 * r5 / n, 2),
        "r10": r10, "r10_pct": round(100.0 * r10 / n, 2),
        "ans5": ans5, "ans5_pct": round(100.0 * ans5 / n, 2),
        "mrr": round(mrr, 4),
        "avg_ms": round(avg_ms, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8082")
    ap.add_argument("--acl", default=str(Path.home() / ".hermes" / "lsa_acl.json"))
    ap.add_argument("--memory-dir", default=str(Path.home() / ".hermes" / "lsa-memory"))
    ap.add_argument("--data", default=str(Path.home() / "LongMemEval" / "data" / "longmemeval_s_cleaned.json"))
    ap.add_argument("--queries", default=str(Path.home() / "bench" / "lme60_queries.json"))
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    base_url = args.url.rstrip("/")
    acl_path = Path(args.acl).expanduser().resolve()
    memory_dir = Path(args.memory_dir).expanduser().resolve()
    orig_mode = acl_path.stat().st_mode & 0o777
    orig_raw = acl_path.read_bytes()
    orig_acl = json.loads(orig_raw.decode("utf-8"))
    orig_principal_count = len(orig_acl.get("principals", {}))

    st_h0, health0 = http_req(f"{base_url}/health")
    assert st_h0 == 200 and health0.get("lsa_auth_enabled"), f"/health unexpected: {st_h0} {health0}"
    pre_dirs = sorted(p.name for p in memory_dir.iterdir()) if memory_dir.is_dir() else []

    raw_data = json.loads(Path(args.data).read_text(encoding="utf-8"))
    by_qid = {d["question_id"]: d for d in raw_data}
    qset = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    instances = [by_qid[q["question_id"]] for q in qset]
    qmeta = {q["question_id"]: q for q in qset}

    run_id = secrets.token_hex(4)
    aug_acl = json.loads(orig_raw.decode("utf-8"))
    principals = aug_acl.setdefault("principals", {})
    bench_tokens: dict[str, Tuple[str, str]] = {}

    for inst in instances:
        qid = inst["question_id"]
        pid = f"lme_bench_{run_id}_{qid}"
        scope = f"private:{pid}"
        tok = f"lme_ephem_{secrets.token_hex(20)}"
        principals[pid] = {
            "token": tok,
            "write_scope": scope,
            "read_scopes": [scope],
            "ephemeral": True,
        }
        bench_tokens[qid] = (scope, tok)

    print("=" * 90, flush=True)
    print(f"STRATIFIED 60-TENANT LONGMEMEVAL-S + CROSS-LINGUAL/PARAPHRASE EVAL (run_id={run_id})", flush=True)
    print(f"  Server version: {health0.get('version')}, pre-run principals: {orig_principal_count}", flush=True)
    print("=" * 90, flush=True)

    results_out: dict[str, Any] = {
        "run_id": run_id,
        "server_version": health0.get("version"),
        "n_instances": len(instances),
        "categories": sorted(list({q["question_type"] for q in qset})),
        "ingest": {},
        "eval": {},
        "rrf_weight_sweep": {},
        "cleanup": {},
    }

    try:
        aug_raw = (json.dumps(aug_acl, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        _atomic_write_bytes(acl_path, aug_raw, mode=orig_mode or 0o600)
        admin_tok = next(p["token"] for p in principals.values() if p.get("admin") is True and p.get("token"))
        st_rel, rel = http_req(f"{base_url}/v1/memory/reload_acl", "POST", {}, token=admin_tok)
        assert st_rel == 200 and rel.get("reloaded") is True, f"reload_acl failed: {st_rel} {rel}"
        print(f"  [ok] Hot-reloaded ACL: principals {orig_principal_count} -> {rel['principals']} (gen={rel['generation']})", flush=True)

        # Preflight isolation check
        st_unauth, _ = http_req(f"{base_url}/v1/memory/stats", "GET")
        assert st_unauth == 401
        first_scope, first_tok = bench_tokens[instances[0]["question_id"]]
        second_scope, _ = bench_tokens[instances[1]["question_id"]]
        st_cw, _ = http_req(f"{base_url}/v1/memory/ingest", "POST", {"episode_id": "x", "scope": second_scope, "text": "x"}, token=first_tok)
        st_cr, _ = http_req(f"{base_url}/v1/memory/recall", "POST", {"query": "x", "scopes": [second_scope]}, token=first_tok)
        st_cd, _ = http_req(f"{base_url}/v1/memory/drop_scope", "POST", {"scope": second_scope}, token=first_tok)
        assert st_cw == 403 and st_cr == 403 and st_cd == 403
        print("  [ok] Isolation preflight: 401 unauth + 403 cross-tenant write/read/drop verified", flush=True)

        # 1. Ingest all 60 tenants
        t_ing0 = time.perf_counter()
        total_sessions = 0
        total_tokens = 0
        per_inst_ingest = []
        for idx, inst in enumerate(instances):
            qid = inst["question_id"]
            scope, tok = bench_tokens[qid]
            t_i0 = time.perf_counter()
            inst_toks = 0
            last_buckets = 0
            for s_i, (sid, sdate, sturns) in enumerate(
                zip(inst["haystack_session_ids"], inst["haystack_dates"], inst["haystack_sessions"])
            ):
                text = "\n".join(f"{t.get('role', 'user')}: {t.get('content', '')}" for t in sturns)
                st, r = http_req(
                    f"{base_url}/v1/memory/ingest",
                    "POST",
                    {
                        "episode_id": f"{qid}::{s_i}::{sid}",
                        "timestamp": sdate,
                        "text": text,
                        "use_photon": True,
                        "metadata": {"session_id": sid},
                    },
                    token=tok,
                )
                assert st == 200 and r.get("scope") == scope, f"Ingest failed {qid}/{sid}: {st} {r}"
                inst_toks += int(r["n_tokens"])
                last_buckets = int(r.get("total_scope_buckets", 0))
                total_sessions += 1
            dt = time.perf_counter() - t_i0
            total_tokens += inst_toks
            tps = inst_toks / max(dt, 0.01)
            per_inst_ingest.append({"qid": qid, "cat": qmeta[qid]["question_type"], "sessions": len(inst["haystack_sessions"]), "tokens": inst_toks, "sec": round(dt, 2), "tok_s": round(tps, 1), "buckets": last_buckets})
            print(f"  [{idx+1:2d}/{len(instances)}] {qid:15s} ({qmeta[qid]['question_type']:25s}): {len(inst['haystack_sessions']):2d} sess, {inst_toks:7,d} tok in {dt:5.1f}s ({tps:5.0f} tok/s)", flush=True)

        total_ingest_s = time.perf_counter() - t_ing0
        t_c0 = time.perf_counter()
        for qid, (scope, tok) in bench_tokens.items():
            st_c, rc = http_req(f"{base_url}/v1/memory/compact", "POST", {}, token=tok)
            assert st_c == 200 and rc.get("compacted") is True
        compact_ms = (time.perf_counter() - t_c0) * 1000.0
        steady_tps = sum(x["tokens"] for x in per_inst_ingest[15:]) / max(sum(x["sec"] for x in per_inst_ingest[15:]), 0.01)

        results_out["ingest"] = {
            "total_sessions": total_sessions,
            "total_tokens": total_tokens,
            "total_seconds": round(total_ingest_s, 2),
            "overall_tok_s": round(total_tokens / max(total_ingest_s, 0.01), 1),
            "steady_state_tok_s": round(steady_tps, 1),
            "compact_ms": round(compact_ms, 1),
        }
        print(f"\n  Total Ingest: {total_sessions} sessions, {total_tokens:,} tok in {total_ingest_s:.1f}s ({total_tokens/total_ingest_s:.0f} tok/s overall, {steady_tps:.0f} tok/s steady-state)", flush=True)
        print(f"  Compacted {len(instances)} scopes in {compact_ms:.0f}ms\n", flush=True)

        # 2. Evaluate all 3 query conditions x 2 top_buckets x 3 modes
        # Also save top-50 lsa & bm25 session_ids for exact offline asymmetric RRF sweep!
        xling_key = "uk_xling" if "uk_xling" in qset[0] else "ru_xling"
        conds = ["en_orig", xling_key, "en_para"]
        cross_tenant_leaks = 0
        raw_lists: dict[str, dict[str, dict[str, list[str]]]] = {}

        for cond in conds:
            results_out["eval"][cond] = {}
            print(f"================ CONDITION: {cond} ================", flush=True)
            for tb in [96, 256]:
                tb_key = f"tb{tb}"
                results_out["eval"][cond][tb_key] = {}
                raw_lists.setdefault(f"{cond}_{tb_key}", {})
                for mode in ["lsa", "bm25", "hybrid"]:
                    recs = []
                    for inst in instances:
                        qid = inst["question_id"]
                        expected_scope, tok = bench_tokens[qid]
                        gold = set(inst["answer_session_ids"])
                        ans_str = str(inst["answer"]).lower()
                        kw = [w for w in ans_str.split() if len(w) > 2]

                        # Request top_k=50 for lsa/bm25 so offline RRF sweep has full ranked lists
                        req_k = 50 if mode in ("lsa", "bm25") else 10
                        st, rec = http_req(
                            f"{base_url}/v1/memory/recall",
                            "POST",
                            {
                                "query": qmeta[qid][cond],
                                "top_k": req_k,
                                "top_buckets": tb,
                                "include_text": True,
                                "mode": mode,
                            },
                            token=tok,
                        )
                        assert st == 200, f"Recall failed {cond}/{tb}/{mode}/{qid}: {st} {rec}"
                        for h in rec["results"]:
                            if h["scope"] != expected_scope:
                                cross_tenant_leaks += 1
                                raise AssertionError(f"CROSS-TENANT LEAK: {h['scope']} != {expected_scope}")
                        sids = [h["metadata"]["session_id"] for h in rec["results"]]
                        if mode in ("lsa", "bm25"):
                            raw_lists[f"{cond}_{tb_key}"].setdefault(qid, {})[mode] = sids
                        rank = next((i + 1 for i, s in enumerate(sids[:10]) if s in gold), 99)
                        top5_txt = " ".join(h.get("text", "") for h in rec["results"][:5]).lower()
                        ans5 = bool(ans_str in top5_txt or (len(kw) > 0 and sum(w in top5_txt for w in kw) / len(kw) >= 0.7))
                        recs.append({
                            "qid": qid,
                            "cat": qmeta[qid]["question_type"],
                            "rank": rank,
                            "ans_in_top5": ans5,
                            "recall_ms": float(rec["recall_ms"]),
                            "gold_n": len(gold),
                            "hits_in_top5": sum(1 for s in sids[:5] if s in gold),
                        })

                    overall = summarize_records(recs)
                    by_cat = {}
                    for cat in results_out["categories"]:
                        by_cat[cat] = summarize_records([r for r in recs if r["cat"] == cat])
                    results_out["eval"][cond][tb_key][mode] = {
                        "overall": overall,
                        "by_category": by_cat,
                        "ranks": [r["rank"] for r in recs],
                    }
                    print(
                        f"  tb={tb:3d} MODE={mode:<6} | R@1={overall['r1']:2d}/60 ({overall['r1_pct']:5.1f}%) "
                        f"| R@3={overall['r3']:2d}/60 ({overall['r3_pct']:5.1f}%) "
                        f"| R@5={overall['r5']:2d}/60 ({overall['r5_pct']:5.1f}%) "
                        f"| R@10={overall['r10']:2d}/60 ({overall['r10_pct']:5.1f}%) "
                        f"| Ans@5={overall['ans5']:2d}/60 ({overall['ans5_pct']:5.1f}%) "
                        f"| MRR={overall['mrr']:.3f} | avg={overall['avg_ms']:5.1f}ms",
                        flush=True,
                    )
            print("", flush=True)

        # 3. Offline asymmetric RRF weight sweep across all 3 conditions (tb=256)
        print("================ OFFLINE ASYMMETRIC RRF WEIGHT SWEEP (tb=256, k_rrf=10) ================", flush=True)
        for w_bm25, w_lsa in [(1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (0.5, 1.0)]:
            w_key = f"bm25_{w_bm25}_lsa_{w_lsa}"
            results_out["rrf_weight_sweep"][w_key] = {}
            for cond in conds:
                r1 = r3 = r5 = r10 = 0
                mrr_sum = 0.0
                for inst in instances:
                    qid = inst["question_id"]
                    gold = set(inst["answer_session_ids"])
                    l_list = raw_lists[f"{cond}_tb256"][qid]["lsa"]
                    b_list = raw_lists[f"{cond}_tb256"][qid]["bm25"]
                    scores: dict[str, float] = {}
                    for rk, sid in enumerate(l_list, 1):
                        scores[sid] = scores.get(sid, 0.0) + w_lsa / (10.0 + rk)
                    for rk, sid in enumerate(b_list, 1):
                        scores[sid] = scores.get(sid, 0.0) + w_bm25 / (10.0 + rk)
                    ranked = [s for s, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]
                    rk_gold = next((i + 1 for i, s in enumerate(ranked[:10]) if s in gold), 99)
                    r1 += int(rk_gold <= 1)
                    r3 += int(rk_gold <= 3)
                    r5 += int(rk_gold <= 5)
                    r10 += int(rk_gold <= 10)
                    mrr_sum += (1.0 / rk_gold if rk_gold < 99 else 0.0)
                n = len(instances)
                results_out["rrf_weight_sweep"][w_key][cond] = {
                    "r1_pct": round(100.0 * r1 / n, 2),
                    "r3_pct": round(100.0 * r3 / n, 2),
                    "r5_pct": round(100.0 * r5 / n, 2),
                    "r10_pct": round(100.0 * r10 / n, 2),
                    "mrr": round(mrr_sum / n, 4),
                }
            eo = results_out["rrf_weight_sweep"][w_key]["en_orig"]
            rx = results_out["rrf_weight_sweep"][w_key][xling_key]
            ep = results_out["rrf_weight_sweep"][w_key]["en_para"]
            print(
                f"  w=({w_bm25:.1f} BM25 : {w_lsa:.1f} LSA) | "
                f"EN_ORIG R@1={eo['r1_pct']:5.1f}% R@5={eo['r5_pct']:5.1f}% MRR={eo['mrr']:.3f} | "
                f"{xling_key.upper()} R@5={rx['r5_pct']:5.1f}% R@10={rx['r10_pct']:5.1f}% | "
                f"EN_PARA R@1={ep['r1_pct']:5.1f}% R@5={ep['r5_pct']:5.1f}% MRR={ep['mrr']:.3f}",
                flush=True,
            )

        results_out["cross_tenant_leaks"] = cross_tenant_leaks

    finally:
        print("\n--- Cleanup & Teardown ---", flush=True)
        dropped = 0
        for qid, (scope, tok) in bench_tokens.items():
            st_d, resp_d = http_req(f"{base_url}/v1/memory/drop_scope", "POST", {"scope": scope}, token=tok)
            if st_d == 200 and resp_d.get("dropped"):
                dropped += 1
        _atomic_write_bytes(acl_path, orig_raw, mode=orig_mode or 0o600)
        _, sample_tok = next(iter(bench_tokens.values()))
        st_rev, _ = http_req(f"{base_url}/v1/memory/stats", "GET", token=sample_tok)
        st_hf, hf = http_req(f"{base_url}/health")
        post_dirs = sorted(p.name for p in memory_dir.iterdir()) if memory_dir.is_dir() else []
        leaked_dirs = [d for d in post_dirs if "lme_bench" in d]
        results_out["cleanup"] = {
            "dropped": dropped,
            "total_scopes": len(bench_tokens),
            "restored_principals": hf.get("lsa_auth_principals"),
            "acl_generation": hf.get("lsa_auth_generation"),
            "revoked_token_http": st_rev,
            "leaked_dirs": leaked_dirs,
        }
        Path(args.out_json).write_text(json.dumps(results_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  [ok] Dropped ephemeral scopes: {dropped}/{len(bench_tokens)}", flush=True)
        print(f"  [ok] Restored ACL: principals={hf.get('lsa_auth_principals')} (gen={hf.get('lsa_auth_generation')}), revoked_http={st_rev}", flush=True)
        print(f"  [ok] Leaked dirs: {leaked_dirs}", flush=True)
        print(f"  [ok] Saved JSON: {args.out_json}", flush=True)
        assert dropped == len(bench_tokens)
        assert not leaked_dirs
        assert st_rev == 401
        assert st_hf == 200 and hf.get("lsa_auth_principals") == orig_principal_count

    print("\nALL STRATIFIED 60-TENANT MULTILINGUAL/PARAPHRASE TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
