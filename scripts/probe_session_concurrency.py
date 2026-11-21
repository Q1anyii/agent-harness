"""同会话并发互斥实测探针：验证「8 并发仅 1 个 200、其余 409」。

背景：验证存储层 CAS 互斥（devlog 11-13 SQLite 并发修复）在真实并发下的行为，
把「同会话 8 并发仅首个请求放行」从单测断言补充为可复现的端到端实测留档。

两种模式：
- http（默认）：起真实 uvicorn 服务，8 个线程各持一条**预热好的** HTTP 连接，
  threading.Barrier 对齐后同一瞬间齐发 POST /api/sessions/{sid}/messages，
  断言恰好 1 个 200 + 7 个 409，且历史只新增 1 组 user/assistant。
  **后端必须用 deepseek（默认）**：409 只在「持锁请求于临界区内 await 挂起」时
  可观测——真实 LLM 的网络等待提供了这个窗口。MockLLM 的 async_generate 是
  纯同步规则计算、临界区（acquire→release）内没有任何 await 挂起点，单事件循环
  下 8 个请求会各自在一步内完整跑完临界区再轮到下一个，busy 态永远观测不到，
  表现为 8×200 的**合法串行**（历史 16 条无丢失），不是互斥失效。
  mock 结果会被判为 SEQ 并提示换后端，不计入通过。
- inline：不起服务，直接对 SQLiteSessionStore + AgentRuntime 注入一个
  「临界区内 asyncio.sleep(0.3s)」的慢 LLM，asyncio.gather 齐发 8 个 async_run，
  断言恰好 1 个成功 + 7 个 SessionBusyError。**零 token、确定性**，
  用于无网络/不烧 token 时回归存储层 CAS 本身。

实测口径说明：http 模式下只有抢到锁的请求会调用 LLM（409 在 acquire 处即被拒），
每轮 token 成本 ≈ 1 次对话 + 1 次记忆提取，与并发数无关。

用法（项目根目录，venv 解释器）：
    .venv\\Scripts\\python.exe scripts\\probe_session_concurrency.py --rounds 5
    .venv\\Scripts\\python.exe scripts\\probe_session_concurrency.py --mode inline --rounds 5

仅用标准库；不修改任何应用代码。报告写入 docs/measurements/。
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTENT = "你好"  # 不命中 MockLLM 工具触发词，走单轮纯文本路径


def pick_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_health(port: int, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    last_err = ""
    while time.monotonic() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/api/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return
            last_err = f"health status={resp.status}"
        except Exception as e:  # noqa: BLE001 - 启动期连接拒绝属预期，重试
            last_err = str(e)
        time.sleep(0.3)
    raise RuntimeError(f"服务 {timeout}s 内未就绪：{last_err}")


def http_json(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    payload = json.dumps(body) if body is not None else None
    headers = {"Content-Type": "application/json"} if payload else {}
    conn.request(method, path, body=payload, headers=headers)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    try:
        data = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        data = {"raw": raw.decode("utf-8", "replace")}
    return resp.status, data


def run_http_round(port: int, n: int, backend: str) -> dict:
    """一轮 HTTP 实测：新会话 + n 个预热连接 Barrier 对齐齐发。"""
    status, sess = http_json(port, "POST", "/api/sessions")
    if status != 201:
        raise RuntimeError(f"创建会话失败：{status} {sess}")
    sid = sess["session_id"]

    barrier = threading.Barrier(n)
    records: list[dict | None] = [None] * n
    errors: list[str] = []

    def worker(i: int) -> None:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            # 预热：先走一次完整请求建立 TCP 连接，排除建连开销造成的到达偏斜
            conn.request("GET", "/api/health")
            conn.getresponse().read()
            barrier.wait(timeout=15)
            t_send = time.perf_counter()
            conn.request(
                "POST", f"/api/sessions/{sid}/messages",
                body=json.dumps({"content": CONTENT}),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            resp.read()
            t_end = time.perf_counter()
            conn.close()
            records[i] = {
                "worker": i, "status": resp.status,
                "t_send": t_send, "t_end": t_end,
                "elapsed_ms": round((t_end - t_send) * 1000, 2),
            }
        except Exception as e:  # noqa: BLE001 - 单线程失败不拖死整轮，记录后判定
            errors.append(f"worker{i}: {type(e).__name__}: {e}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)

    if errors or any(r is None for r in records):
        return {"session_id": sid, "verdict": "ERROR", "errors": errors}

    epoch = min(r["t_send"] for r in records)
    for r in records:
        r["send_offset_ms"] = round((r["t_send"] - epoch) * 1000, 2)
        r["end_offset_ms"] = round((r["t_end"] - epoch) * 1000, 2)
        del r["t_send"], r["t_end"]

    ok200 = [r for r in records if r["status"] == 200]
    busy409 = [r for r in records if r["status"] == 409]
    others = [r for r in records if r["status"] not in (200, 409)]
    skew = max(r["send_offset_ms"] for r in records)

    # 历史核对：每个 200 应恰好新增 1 组 user/assistant（2 条）
    _, hist = http_json(port, "GET", f"/api/sessions/{sid}/messages")
    msg_count = len(hist.get("messages", []))

    verdict = "PASS"
    note = ""
    if others:
        verdict, note = "FAIL", f"出现非 200/409 状态：{[r['status'] for r in others]}"
    elif len(ok200) == 1 and len(busy409) == n - 1:
        if msg_count != 2:
            verdict, note = "FAIL", f"历史应恰为 2 条（1 组 QA），实际 {msg_count}"
    elif len(ok200) == n and msg_count == 2 * n and backend == "mock":
        verdict = "SEQ"
        note = ("mock 后端临界区无 await 挂起点，busy 态不可观测，8 请求合法串行"
                "（历史完整无丢失）；互斥验证请用 --backend deepseek 或 --mode inline")
    elif len(ok200) > 1:
        # 区分互斥失效与迟到顺序到达：第 2 个 200 的发送时刻是否晚于首个 200 的完成
        first_end = min(r["end_offset_ms"] for r in ok200)
        late = [r for r in ok200 if r["send_offset_ms"] >= first_end]
        if len(late) == len(ok200) - 1 and msg_count == 2 * len(ok200):
            verdict = "SKEW"
            note = (f"{len(ok200)} 个 200，但其余均为首个请求完成后才到达"
                    f"（合法串行，非互斥失效）；到达偏斜 {skew}ms")
        else:
            verdict, note = "FAIL", f"互斥失效：{len(ok200)} 个 200 存在重叠窗口"
    else:
        verdict, note = "FAIL", f"无 200：{[r['status'] for r in records]}"

    return {
        "session_id": sid,
        "statuses": {"200": len(ok200), "409": len(busy409),
                     "other": len(others)},
        "send_skew_ms": skew,
        "winner_elapsed_ms": ok200[0]["elapsed_ms"] if ok200 else None,
        "history_message_count": msg_count,
        "requests": records,
        "verdict": verdict,
        "note": note,
    }


def run_inline_rounds(n: int, rounds: int, tmp: str) -> list[dict]:
    """inline 模式：慢 LLM 制造确定性的临界区挂起窗口，直接验证存储层 CAS。"""
    import asyncio

    sys.path.insert(0, str(ROOT / "src"))
    from agent.llm import LLMClient, LLMResponse
    from agent.runtime import AgentRuntime
    from agent.session import SessionBusyError, SQLiteSessionStore

    class SlowLLM(LLMClient):
        """临界区内挂起 0.3s 的假 LLM：等价于真实 LLM 的网络等待窗口。"""

        def init(self) -> None:
            pass

        def generate(self, messages: list[dict]) -> LLMResponse:
            return LLMResponse(content="ok", tool_calls=None, reasoning="inline")

        async def async_generate(self, messages: list[dict]) -> LLMResponse:
            await asyncio.sleep(0.3)
            return LLMResponse(content="ok", tool_calls=None, reasoning="inline-slow")

    store = SQLiteSessionStore(str(Path(tmp) / "inline.db"))
    runtime = AgentRuntime(llm=SlowLLM(), sessions=store)

    out = []
    for i in range(rounds):
        s = store.create()

        async def one(idx: int):
            sess = store.get(s.session_id)  # 与 HTTP endpoint 一致：每请求重建会话对象
            try:
                await runtime.async_run(sess, CONTENT)
                return ("ok", idx)
            except SessionBusyError:
                return ("busy", idx)

        async def go():
            return await asyncio.gather(*(one(k) for k in range(n)))

        t0 = time.perf_counter()
        outcomes = asyncio.run(go())
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        ok = sum(1 for kind, _ in outcomes if kind == "ok")
        busy = sum(1 for kind, _ in outcomes if kind == "busy")
        msg_count = len(store.get(s.session_id).messages)
        passed = ok == 1 and busy == n - 1 and msg_count == 2
        out.append({
            "round": i + 1,
            "session_id": s.session_id,
            "statuses": {"ok": ok, "busy": busy},
            "history_message_count": msg_count,
            "elapsed_ms": elapsed,
            "verdict": "PASS" if passed else "FAIL",
            "note": "" if passed else f"ok={ok} busy={busy} history={msg_count}",
        })
        print(f"[inline round {i + 1}] {'PASS' if passed else 'FAIL'} "
              f"ok={ok} busy={busy} history={msg_count} elapsed={elapsed}ms")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="同会话并发互斥实测探针")
    ap.add_argument("--mode", choices=["http", "inline"], default="http",
                    help="http=真实服务齐发（默认）；inline=慢LLM直测存储层CAS，零token")
    ap.add_argument("--backend", choices=["deepseek", "mock"], default="deepseek",
                    help="http 模式的 LLM 后端；mock 临界区无 await，409 不可观测（见模块 docstring）")
    ap.add_argument("--n", type=int, default=8, help="并发请求数（默认 8）")
    ap.add_argument("--rounds", type=int, default=5, help="重复轮数（默认 5）")
    ap.add_argument("--report", type=str, default=None, help="报告输出路径（默认 docs/measurements/）")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="harness-probe-") as tmp:
        if args.mode == "inline":
            rounds = run_inline_rounds(args.n, args.rounds, tmp)
            config = {
                "mode": "inline", "n_requests": args.n, "rounds": args.rounds,
                "session_store": "sqlite", "llm": "SlowLLM(asyncio.sleep 0.3s)",
                "content": CONTENT, "python": sys.version.split()[0],
                "method": "asyncio.gather 齐发 async_run，每请求 store.get 重建会话",
            }
            pattern = f"成功×1 + SessionBusyError×{args.n - 1}"
        else:
            port = pick_free_port()
            env = os.environ.copy()
            env.update({
                "SESSION_STORE": "sqlite",       # 被测对象：存储层 CAS 互斥
                "LLM_BACKEND": args.backend,     # 显式设定优先于 .env（load_dotenv 不覆盖）
                "LOG_STORE": "memory",
                "SESSION_DB": str(Path(tmp) / "probe.db"),
                "PORT": str(port),
            })
            log_path = Path(tmp) / "server.log"
            with open(log_path, "w", encoding="utf-8") as logf:
                proc = subprocess.Popen(
                    [sys.executable, str(ROOT / "src" / "main.py")],
                    cwd=str(ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT,
                )
                try:
                    wait_health(port)
                    rounds = []
                    for i in range(args.rounds):
                        r = run_http_round(port, args.n, args.backend)
                        r["round"] = i + 1
                        rounds.append(r)
                        print(f"[round {i + 1}] {r['verdict']} "
                              f"statuses={r.get('statuses')} "
                              f"skew={r.get('send_skew_ms')}ms "
                              f"winner={r.get('winner_elapsed_ms')}ms "
                              f"{r.get('note', '')}")
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            config = {
                "mode": "http", "backend": args.backend,
                "n_requests": args.n, "rounds": args.rounds,
                "session_store": "sqlite", "content": CONTENT,
                "python": sys.version.split()[0],
                "method": "预热连接 + threading.Barrier 对齐齐发，真实 HTTP",
            }
            pattern = f"200×1 + 409×{args.n - 1}"

    passed = sum(1 for r in rounds if r["verdict"] == "PASS")
    report = {
        "probe": "session-concurrency-mutex",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "rounds": rounds,
        "summary": {
            "rounds_passed": passed, "rounds_total": args.rounds,
            "all_passed": passed == args.rounds,
            "expected_pattern": pattern,
        },
    }
    if args.report:
        out = Path(args.report)
    else:
        day = datetime.now().strftime("%Y-%m-%d")
        tag = args.mode if args.mode == "inline" else f"http-{args.backend}"
        out = ROOT / "docs" / "measurements" / f"{day}-session-concurrency-{args.n}-{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已写入：{out}")
    print(f"结论：{passed}/{args.rounds} 轮符合 {pattern}")
    return 0 if passed == args.rounds else 1


if __name__ == "__main__":
    sys.exit(main())