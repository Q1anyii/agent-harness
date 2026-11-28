"""定时任务全链路演示（假时钟 + 真代码路径）。

链路：
  create_job → 算出 next_run_at → tick 到点 → claim_due 认领
  → dispatch 开独立任务会话 → AgentRuntime.async_run 跑完整 loop（MockLLM + 真实工具）
  → record_result 回填 → 推进下一次

只有时间是假的（显式时钟）；SessionManager / AgentRuntime / MockLLM / Scheduler 全部是线上代码。

用法：.venv/Scripts/python.exe scripts/demo_scheduled_timer.py
"""
from __future__ import annotations

import asyncio
import sys
from datetime import datetime
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

import agent.tools.scheduled_timer as st  # noqa: E402
from agent.llm import MockLLM  # noqa: E402
from agent.runtime import AgentRuntime  # noqa: E402
from agent.scheduler import Scheduler  # noqa: E402
from agent.session import SessionManager  # noqa: E402

TZ = st.resolve_tz("Asia/Shanghai")
REQUEST = "把当前待办清单汇总成一条发给我"
LINE = "=" * 78


def _at(hh: int, mm: int) -> datetime:
    """2026-11-28（周六）的某个时刻。"""
    return datetime(2026, 11, 28, hh, mm, tzinfo=TZ)


async def main() -> None:
    sessions = SessionManager()
    # queue=None：任务会话没有订阅者，事件静默丢弃（runtime.py 构造函数注释）
    runtime = AgentRuntime(llm=MockLLM(), sessions=sessions)

    print(LINE)
    print("① 创建：工具入口返回的确认文本（含接下来三次触发）")
    print(LINE)
    job = st.create_job(cron="*/15 * * * *", request=REQUEST, owner="demo", now=_at(17, 20))
    print(st._format_confirmation(job, st.parse_cron(job.cron)))

    # 模拟"用户正在聊天"：用户会话置为 busy，任务若复用它就会撞 409
    user_session = sessions.create()
    assert sessions.try_acquire(user_session.session_id)
    print(f"\n用户会话 {user_session.session_id[:8]} 已置 busy（模拟用户正在聊天）")

    async def _run_job(j: st.ScheduledJob) -> None:
        """dispatch 的真实执行体：独立任务会话 → 跑完整 agent loop → 回填结果。"""
        session = sessions.create()
        result = await runtime.async_run(session, j.request)
        st.record_result(j.job_id, result=result.reply)
        print(
            f"    └─ 任务会话 {session.session_id[:8]} 完成 | "
            f"rounds={result.rounds_used} 消息数={len(session.messages)} | "
            f"回复={result.reply[:36]}"
        )

    clock = [_at(17, 20)]
    sched = Scheduler(
        dispatch=lambda j: asyncio.create_task(_run_job(j)),
        interval=20,
        clock=lambda: clock[0],
    )

    print("\n" + LINE)
    print("② 时间推进：tick 用假时钟，每轮等 50ms 让 create_task 落地")
    print(LINE)
    print(f"{'tick 时刻':<12}{'认领数':<8}{'runs':<6}{'下一次触发':<14}{'距下次(s)':<10}")

    for ts in [_at(17, 29), _at(17, 30), _at(17, 30), _at(17, 45), _at(18, 0), _at(18, 5)]:
        clock[0] = ts
        claimed = sched.tick(ts)
        nxt = job.next_run_at.strftime("%H:%M") if job.next_run_at else "—"
        gap = int((job.next_run_at - ts).total_seconds()) if job.next_run_at else -1
        print(f"{ts.strftime('%H:%M'):<12}{len(claimed):<8}{job.runs:<6}{nxt:<14}{gap:<10}")
        await asyncio.sleep(0.05)  # 让本轮 create_task 落地，执行日志紧跟在本行之后

    print("\n" + LINE)
    print("③ 结果核对")
    print(LINE)
    task_sessions = [s for s in sessions.list() if s.session_id != user_session.session_id]
    print(f"任务会话数：{len(task_sessions)}（每次触发各开一个，互不复用）")
    for s in sorted(task_sessions, key=lambda x: x.created_at):
        roles = [m.get("role") for m in s.messages]
        print(f"  - {s.session_id[:8]} 消息 {len(s.messages)} 条，角色序列 {roles}")
    print(f"任务 runs：{job.runs}，下一次触发：{job.next_run_at.strftime('%H:%M')}")
    print(f"用户会话消息数：{len(user_session.messages)}（任务没写回用户会话）")
    print(f"用户会话状态：{user_session.state}（仍是 busy，没被任务抢走）")


if __name__ == "__main__":
    asyncio.run(main())
