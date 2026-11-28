"""定时任务工具：由 Agent 创建 cron 任务，调度交给外部 tick 循环。

设计约定（与工具本身同等重要）：
1. 工具只负责「创建」：校验 cron、算出下次触发、落库。不启动线程、不 sleep、不阻塞事件循环。
2. request 是创建意图，随任务一起持久化；触发时永远携带它的原文，因此任务不依赖会话是否还在。
3. request 必须自足：出现「刚才 / 上面 / 那个」这类指代即拒收——脱离创建会话后无法执行。
4. 同一 (cron, request, timezone, max_runs) 二次创建返回同一 job_id，保证幂等。
5. 触发时请开独立的任务会话，不要复用用户的聊天会话（避免抢锁与污染对话）。

本模块用纯 stdlib 解析 5 段 cron（便于在无第三方依赖的环境直接跑通）。
生产环境建议换 croniter：它只做解析与算点，同样不负责调度。
"""
from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, tzinfo
from datetime import timezone as dt_timezone
from zoneinfo import ZoneInfo

from .base import Tool, register

# ---------------------------------------------------------------- 限制

MAX_JOBS_PER_OWNER = 20
POLL_DAYS = 366 * 4 + 1  # 覆盖一个完整闰年周期，能发现 2/29 这类稀疏触发
_REFERENTIAL_WORDS = ("刚才", "上面", "那条", "那个", "之前说", "上一条", "前面说", "如上")
_OFFSET_FALLBACK = {"Asia/Shanghai": 8, "Asia/Hong_Kong": 8, "Asia/Taipei": 8, "UTC": 0}

_RANGES: dict[str, tuple[int, int]] = {
    "minute": (0, 59),
    "hour": (0, 23),
    "day": (1, 31),
    "month": (1, 12),
    "weekday": (0, 7),  # 0 与 7 都是周日
}


# ---------------------------------------------------------------- cron 解析


def _to_int(text: str, name: str) -> int:
    text = text.strip()
    if not text.isdigit():
        raise ValueError(f"{name} 字段不是整数：{text!r}")
    return int(text)


def _parse_field(text: str, name: str) -> tuple[frozenset[int], bool]:
    lo, hi = _RANGES[name]
    values: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"{name} 字段有空项：{text!r}")
        step = 1
        if "/" in part:
            base, _, step_text = part.partition("/")
            if not step_text.isdigit() or int(step_text) <= 0:
                raise ValueError(f"{name} 字段步长非法：{text!r}")
            step = int(step_text)
            part = base
        if part == "*":
            start, end = lo, hi
        elif "-" in part:
            a, _, b = part.partition("-")
            start, end = _to_int(a, name), _to_int(b, name)
        else:
            start = _to_int(part, name)
            end = hi if step > 1 else start
        if start > end:
            raise ValueError(f"{name} 字段区间倒置：{text!r}")
        for v in range(start, end + 1, step):
            if not lo <= v <= hi:
                raise ValueError(f"{name} 字段超出范围 {lo}-{hi}：{v}")
            values.add(v)
    if not values:
        raise ValueError(f"{name} 字段没有有效值：{text!r}")
    return frozenset(values), text != "*"


@dataclass(frozen=True)
class CronSpec:
    minute: frozenset[int]
    hour: frozenset[int]
    day: frozenset[int]
    month: frozenset[int]
    weekday: frozenset[int]
    day_restricted: bool
    weekday_restricted: bool


def parse_cron(expr: str) -> CronSpec:
    """解析 5 段 cron（分 时 日 月 周）。显式拒绝 6 段秒级写法。"""
    fields = expr.split()
    if len(fields) == 6:
        raise ValueError("只接受 5 段 cron（分 时 日 月 周），不支持秒级字段")
    if len(fields) != 5:
        raise ValueError(f"cron 必须是 5 段，收到 {len(fields)} 段：{expr!r}")
    minute, _ = _parse_field(fields[0], "minute")
    hour, _ = _parse_field(fields[1], "hour")
    day, day_restricted = _parse_field(fields[2], "day")
    month, _ = _parse_field(fields[3], "month")
    weekday_raw, weekday_restricted = _parse_field(fields[4], "weekday")
    weekday = frozenset(0 if v == 7 else v for v in weekday_raw)
    return CronSpec(minute, hour, day, month, weekday, day_restricted, weekday_restricted)


def _cron_weekday(d: date) -> int:
    """Python 周一=0 → cron 周日=0。"""
    return (d.weekday() + 1) % 7


def _day_matches(spec: CronSpec, d: date) -> bool:
    dom_ok = d.day in spec.day
    dow_ok = _cron_weekday(d) in spec.weekday
    # Vixie cron 的怪规则：日与周都被限定时取「或」，否则取「与」
    if spec.day_restricted and spec.weekday_restricted:
        return dom_ok or dow_ok
    return dom_ok and dow_ok


def next_fire(spec: CronSpec, after: datetime) -> datetime | None:
    """严格大于 after 的下一次触发（按分钟对齐，after 必须带时区）。"""
    if after.tzinfo is None:
        raise ValueError("after 必须带时区")
    floor = after.replace(second=0, microsecond=0)
    start = floor.date()
    for offset in range(POLL_DAYS):
        d = start + timedelta(days=offset)
        if d.month not in spec.month or not _day_matches(spec, d):
            continue
        for h in sorted(spec.hour):
            for m in sorted(spec.minute):
                dt = datetime.combine(d, time(h, m, tzinfo=after.tzinfo))
                if dt > floor:
                    return dt
    return None


def next_fires(spec: CronSpec, after: datetime, count: int = 3) -> list[datetime]:
    fires: list[datetime] = []
    cursor = after
    for _ in range(count):
        nxt = next_fire(spec, cursor)
        if nxt is None:
            break
        fires.append(nxt)
        cursor = nxt
    return fires


def resolve_tz(name: str) -> tzinfo:
    """优先 IANA 时区；Windows 上缺 tzdata 时退化为固定偏移（仅覆盖常见时区）。"""
    try:
        return ZoneInfo(name)
    except Exception:  # ZoneInfoNotFoundError / 其它
        if name in _OFFSET_FALLBACK:
            return dt_timezone(timedelta(hours=_OFFSET_FALLBACK[name]))
        raise ValueError(f"无法解析时区：{name}（Windows 上请安装 tzdata）")


# ---------------------------------------------------------------- 任务


@dataclass
class ScheduledJob:
    job_id: str
    owner: str
    cron: str
    request: str
    timezone_name: str
    max_runs: int | None
    created_at: datetime
    next_run_at: datetime | None
    runs: int = 0
    enabled: bool = True
    last_run_at: datetime | None = None
    last_result: str | None = None


_LOCK = threading.Lock()
_JOBS: dict[str, ScheduledJob] = {}


def _job_id_for(cron: str, request: str, timezone_name: str, max_runs: int | None) -> str:
    raw = f"{cron.strip()}|{request.strip()}|{timezone_name}|{max_runs}"
    return "job_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


def _assert_self_contained(request: str) -> None:
    text = request.strip()
    if len(text) < 4:
        raise ValueError("request 太短，无法独立执行；请写成一句完整、可脱稿执行的任务描述")
    for word in _REFERENTIAL_WORDS:
        if word in text:
            raise ValueError(
                f"request 含指代词「{word}」，离开创建会话后无法执行；"
                "请把对象、时间、数据源、收件人都写全"
            )


def create_job(
    *,
    cron: str,
    request: str,
    owner: str = "default",
    timezone_name: str = "Asia/Shanghai",
    max_runs: int | None = None,
    now: datetime | None = None,
) -> ScheduledJob:
    _assert_self_contained(request)
    if max_runs is not None and max_runs < 1:
        raise ValueError("max_runs 必须 >= 1；一次性任务请写 1")
    tz = resolve_tz(timezone_name)
    now = now or datetime.now(dt_timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now 必须带时区")

    spec = parse_cron(cron)
    nxt = next_fire(spec, now.astimezone(tz))
    if nxt is None:
        raise ValueError("该 cron 在未来 4 年内不会触发，请检查日期与月份组合（例如 2 月 30 日）")

    job_id = _job_id_for(cron, request, timezone_name, max_runs)
    with _LOCK:
        existing = _JOBS.get(job_id)
        if existing is not None:
            return existing  # 幂等：重复创建返回同一任务
        if sum(1 for j in _JOBS.values() if j.owner == owner) >= MAX_JOBS_PER_OWNER:
            raise ValueError(f"该用户已有 {MAX_JOBS_PER_OWNER} 个定时任务，请先删除旧任务")
        job = ScheduledJob(
            job_id=job_id,
            owner=owner,
            cron=cron.strip(),
            request=request.strip(),
            timezone_name=timezone_name,
            max_runs=max_runs,
            created_at=now,
            next_run_at=nxt,
        )
        _JOBS[job_id] = job
        return job


def list_jobs(owner: str | None = None) -> list[ScheduledJob]:
    with _LOCK:
        jobs = [j for j in _JOBS.values() if owner is None or j.owner == owner]
    return sorted(jobs, key=lambda j: (j.next_run_at is None, j.next_run_at or j.created_at))


def cancel_job(job_id: str) -> bool:
    with _LOCK:
        return _JOBS.pop(job_id, None) is not None


def _advance(job: ScheduledJob, now: datetime) -> None:
    """在锁内推进一次触发：计数、记时间、算下一次；到次数上限或算不出下一次则停用。"""
    job.runs += 1
    job.last_run_at = now
    if job.max_runs is not None and job.runs >= job.max_runs:
        job.enabled = False
        job.next_run_at = None
        return
    spec = parse_cron(job.cron)
    job.next_run_at = next_fire(spec, now.astimezone(resolve_tz(job.timezone_name)))
    if job.next_run_at is None:
        job.enabled = False


def claim_due(now: datetime) -> list[ScheduledJob]:
    """认领所有到点且启用的任务：在锁内一步完成「取出 + 推进」。

    拿到返回值即代表获得执行权；同一次触发不会被第二次认领，
    因此不需要再单独调用推进接口。多实例场景下这里对应一条 CAS UPDATE。
    """
    if now.tzinfo is None:
        raise ValueError("now 必须带时区")
    claimed: list[ScheduledJob] = []
    with _LOCK:
        for job in _JOBS.values():
            if not job.enabled or job.next_run_at is None or job.next_run_at > now:
                continue
            _advance(job, now)
            claimed.append(job)
    return claimed


def record_result(job_id: str, *, result: str = "") -> ScheduledJob | None:
    """执行结束后回填结果（不推进时间，推进已在 claim_due 完成）。"""
    with _LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            return None
        job.last_result = result[:200] if result else None
        return job


def _fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M") + " " + ("日一二三四五六"[dt.isoweekday() % 7])


def _format_confirmation(job: ScheduledJob, spec: CronSpec) -> str:
    fires = (
        [job.next_run_at] + next_fires(spec, job.next_run_at, count=2)
        if job.next_run_at
        else []
    )
    lines = [
        f"已创建定时任务 {job.job_id}",
        f"cron：{job.cron}（{job.timezone_name}）",
        f"任务内容：{job.request}",
    ]
    if job.max_runs is not None:
        lines.append(f"执行次数：最多 {job.max_runs} 次")
    if fires:
        lines.append("接下来三次触发：" + " / ".join(_fmt(f) for f in fires))
    lines.append("请把「任务内容」与「接下来三次触发」原样回读给用户，等用户确认后再认为创建完成。")
    return "\n".join(lines)


# ---------------------------------------------------------------- 工具入口


async def run(
    cron: str,
    request: str,
    timezone: str = "Asia/Shanghai",
    max_runs: int | None = None,
) -> str:
    try:
        job = create_job(
            cron=cron, request=request, timezone_name=timezone, max_runs=max_runs
        )
    except ValueError as e:
        return f"创建失败：{e}"
    return _format_confirmation(job, parse_cron(job.cron))


TOOL = Tool(
    name="scheduled_timer",
    description=(
        "创建一个定时任务：按 cron 表达式周期性触发，每次触发都会携带 request 原文执行。"
        "cron 必须是 5 段（分 时 日 月 周），不支持秒级；"
        "request 必须自足——写清对象、时间、数据源、收件人，不得出现「刚才/上面/那个」等指代。"
        "该工具只创建任务，不会立即执行。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "cron": {
                "type": "string",
                "description": "5 段 cron 表达式，例如 '0 9 * * 1-5' 表示工作日 9:00。不支持秒级字段。",
            },
            "request": {
                "type": "string",
                "description": "到点时要执行的任务描述，必须可脱稿执行，例如「把未完成的 todo 汇总成一条发给我」。",
            },
            "timezone": {
                "type": "string",
                "description": "cron 的时区语义，默认 Asia/Shanghai。用 IANA 名称，例如 Asia/Shanghai。",
            },
            "max_runs": {
                "type": "integer",
                "description": "最多执行次数；一次性提醒写 1，长期任务留空表示不限。",
                "minimum": 1,
            },
        },
        "required": ["cron", "request"],
    },
    handler=run,
)


def install() -> None:
    """接入工具表时显式调用。

    不在 import 时自动注册：仅 import 本模块（例如被调度器或测试引用）不应改变全局注册表。
    """
    register(TOOL)


# ---------------------------------------------------------------- 自检


def _self_check() -> None:
    tz = resolve_tz("Asia/Shanghai")
    base = datetime(2026, 11, 28, 14, 40, tzinfo=tz)  # 周六

    # 1. 解析与下一次触发
    spec = parse_cron("*/15 * * * *")
    assert next_fire(spec, base) == datetime(2026, 11, 28, 14, 45, tzinfo=tz)

    # 2. 工作日 9:00：周六的下一次是周一
    spec = parse_cron("0 9 * * 1-5")
    assert next_fire(spec, base) == datetime(2026, 11, 30, 9, 0, tzinfo=tz)

    # 3. 周日的两种写法等价
    assert parse_cron("0 9 * * 0").weekday == parse_cron("0 9 * * 7").weekday

    # 4. 日与周同时限定时取「或」：每月 1 号或每周一
    spec = parse_cron("0 9 1 * 1")
    assert next_fire(spec, datetime(2026, 11, 28, 10, 0, tzinfo=tz)) == datetime(2026, 11, 30, 9, 0, tzinfo=tz)

    # 5. 2 月 29 日：跨到 2028 年
    spec = parse_cron("0 0 29 2 *")
    assert next_fire(spec, base).year == 2028

    # 6. 永不触发的表达式被拒
    try:
        create_job(cron="0 0 30 2 *", request="永远不会触发", now=base)
        raise AssertionError("2 月 30 日应当被拒")
    except ValueError:
        pass

    # 7. 指代型 request 被拒
    try:
        create_job(cron="0 9 * * *", request="按刚才那个格式发", now=base)
        raise AssertionError("含指代词应当被拒")
    except ValueError:
        pass

    # 8. 幂等：同样参数两次创建得到同一 id
    a = create_job(cron="0 9 * * *", request="每天把未完成的 todo 汇总发给我", now=base)
    b = create_job(cron="0 9 * * *", request="每天把未完成的 todo 汇总发给我", now=base)
    assert a.job_id == b.job_id

    # 9. 6 段写法被拒
    try:
        parse_cron("0 0 9 * * *")
        raise AssertionError("6 段应当被拒")
    except ValueError:
        pass

    # 10. 认领即推进：同一次触发不会被二次认领
    due = create_job(
        cron="30 16 * * *",
        request="每天下午四点半把当天的会议纪要整理成一条发给我",
        owner="claim",
        now=base,
    )
    fire_at = due.next_run_at
    assert due.job_id in [j.job_id for j in claim_due(fire_at)]
    assert claim_due(fire_at) == []
    assert due.runs == 1 and due.next_run_at == datetime(2026, 11, 29, 16, 30, tzinfo=tz)

    # 11. max_runs=1：触发一次即停用
    one = create_job(cron="0 9 * * *", request="提醒我提交周报", max_runs=1, now=base)
    assert one.job_id in [j.job_id for j in claim_due(one.next_run_at)]
    assert one.enabled is False and one.next_run_at is None and one.runs == 1

    # 12. 配额
    for i in range(MAX_JOBS_PER_OWNER):
        create_job(cron="0 9 * * *", request=f"第 {i} 条长期任务，汇总昨天的数据发给我", owner="quota", now=base)
    try:
        create_job(cron="0 9 * * *", request="超配额的任务", owner="quota", now=base)
        raise AssertionError("超配额应当被拒")
    except ValueError:
        pass

    print("self-check: all 12 cases passed")


if __name__ == "__main__":
    _self_check()
