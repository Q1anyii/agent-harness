"""定时任务测试：cron 算点精度、创建期校验、认领排他、调度循环。

全部用例使用显式时钟（不 sleep、不依赖真实时间），保证离线确定性。
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pytest

import agent.tools.scheduled_timer as st
from agent.scheduler import Scheduler


@pytest.fixture(autouse=True)
def _clean_jobs():
    """每个用例前清空任务表，避免用例间状态污染。"""
    st._JOBS.clear()
    yield
    st._JOBS.clear()


def _tz():
    return st.resolve_tz("Asia/Shanghai")


def _base() -> datetime:
    """2026-11-28 周六 14:40（Asia/Shanghai）。"""
    return datetime(2026, 11, 28, 14, 40, tzinfo=_tz())


def _create(**kwargs):
    kwargs.setdefault("now", _base())
    return st.create_job(**kwargs)


# ---------- cron 解析与算点 ----------

def test_next_fire_respects_step():
    spec = st.parse_cron("*/15 * * * *")
    assert st.next_fire(spec, _base()) == datetime(2026, 11, 28, 14, 45, tzinfo=_tz())


def test_next_fire_skips_weekend_for_workday_cron():
    spec = st.parse_cron("0 9 * * 1-5")
    assert st.next_fire(spec, _base()) == datetime(2026, 11, 30, 9, 0, tzinfo=_tz())


def test_weekday_zero_equals_seven():
    assert st.parse_cron("0 9 * * 0").weekday == st.parse_cron("0 9 * * 7").weekday


def test_day_and_weekday_restricted_takes_or():
    """日与周同时限定时取「或」：每月 1 号或每周一。"""
    spec = st.parse_cron("0 9 1 * 1")
    assert st.next_fire(spec, datetime(2026, 11, 28, 10, 0, tzinfo=_tz())) == datetime(
        2026, 11, 30, 9, 0, tzinfo=_tz()
    )


def test_leap_day_found_within_four_years():
    spec = st.parse_cron("0 0 29 2 *")
    assert st.next_fire(spec, _base()).year == 2028


def test_rejects_six_field_cron():
    with pytest.raises(ValueError, match="5 段"):
        st.parse_cron("0 0 9 * * *")


def test_rejects_out_of_range_field():
    with pytest.raises(ValueError, match="超出范围"):
        st.parse_cron("61 * * * *")


# ---------- 创建期校验 ----------

def test_rejects_impossible_date():
    with pytest.raises(ValueError, match="4 年内不会触发"):
        _create(cron="0 0 30 2 *", request="每年 2 月 30 日提醒我续费")


def test_rejects_referential_request():
    with pytest.raises(ValueError, match="指代词"):
        _create(cron="0 9 * * *", request="按刚才那个格式发")


def test_create_is_idempotent():
    a = _create(cron="0 9 * * *", request="每天早上九点把未完成的 todo 汇总发给我")
    b = _create(cron="0 9 * * *", request="每天早上九点把未完成的 todo 汇总发给我")
    assert a.job_id == b.job_id
    assert len(st._JOBS) == 1


def test_quota_limits_jobs_per_owner():
    for i in range(st.MAX_JOBS_PER_OWNER):
        _create(cron="0 9 * * *", request=f"第 {i} 条任务，汇总昨天的数据发给我", owner="quota")
    with pytest.raises(ValueError, match="请先删除旧任务"):
        _create(cron="0 9 * * *", request="超配额的任务", owner="quota")


# ---------- 认领 ----------

def test_claim_advances_and_is_exclusive():
    job = _create(cron="*/15 * * * *", request="每十五分钟记一次当前状态")
    fire_at = job.next_run_at
    assert [j.job_id for j in st.claim_due(fire_at)] == [job.job_id]
    assert st.claim_due(fire_at) == []
    assert job.runs == 1
    assert job.next_run_at == datetime(2026, 11, 28, 15, 0, tzinfo=_tz())


def test_claim_once_under_concurrency():
    job = _create(cron="*/15 * * * *", request="并发认领只应成功一次", owner="race")
    fire_at = job.next_run_at
    with ThreadPoolExecutor(max_workers=8) as pool:
        batches = list(pool.map(lambda _: st.claim_due(fire_at), range(8)))
    hits = [j.job_id for batch in batches for j in batch if j.job_id == job.job_id]
    assert len(hits) == 1


def test_max_runs_disables_job():
    job = _create(cron="*/15 * * * *", request="只提醒两次的喝水任务", max_runs=2)
    st.claim_due(job.next_run_at)
    assert job.runs == 1 and job.enabled is True
    st.claim_due(job.next_run_at)
    assert job.runs == 2 and job.enabled is False and job.next_run_at is None


def test_record_result_does_not_advance():
    job = _create(cron="*/15 * * * *", request="记录执行结果但不推进时间")
    fire_at = job.next_run_at
    st.claim_due(fire_at)
    nxt = job.next_run_at
    st.record_result(job.job_id, result="ok")
    assert job.last_result == "ok" and job.next_run_at == nxt


# ---------- 调度循环 ----------

def test_tick_dispatches_and_is_idempotent_for_same_timestamp():
    job = _create(cron="*/15 * * * *", request="每十五分钟记一次当前状态")
    fire_at = job.next_run_at
    seen: list[str] = []
    sched = Scheduler(dispatch=lambda j: seen.append(j.job_id), clock=lambda: fire_at)

    assert [j.job_id for j in sched.tick(fire_at)] == [job.job_id]
    assert sched.tick(fire_at) == []
    assert seen == [job.job_id]


def test_next_delay_uses_soonest_fire_within_interval():
    _create(cron="*/15 * * * *", request="每十五分钟记一次当前状态")
    sched = Scheduler(dispatch=lambda j: None, interval=600, clock=_base)
    assert sched.next_delay() == 300.0


def test_next_delay_capped_by_interval():
    _create(cron="0 9 * * *", request="每天早上九点把当天的日程发给我")
    sched = Scheduler(dispatch=lambda j: None, interval=20, clock=_base)
    assert sched.next_delay() == 20.0


def test_next_delay_defaults_to_interval_when_no_jobs():
    sched = Scheduler(dispatch=lambda j: None, interval=20, clock=_base)
    assert sched.next_delay() == 20.0


def test_run_forever_exits_on_stop():
    job = _create(cron="*/15 * * * *", request="每十五分钟记一次当前状态")
    fire_at = job.next_run_at
    seen: list[str] = []
    stop = asyncio.Event()

    def dispatch(j) -> None:
        seen.append(j.job_id)
        stop.set()

    sched = Scheduler(dispatch=dispatch, interval=20, clock=lambda: fire_at)
    asyncio.run(sched.run_forever(stop))
    assert seen == [job.job_id]


# ---------- 工具入口 ----------

def test_handler_returns_confirmation_to_read_back():
    out = asyncio.run(st.run("0 9 * * 1-5", "每天早上九点把当天的日程发给我"))
    assert "已创建定时任务" in out
    assert "接下来三次触发" in out
    assert "回读" in out


def test_confirmation_starts_from_next_run():
    """确认文本的第一次触发必须是 next_run_at 本身，不能从它之后再算。"""
    job = _create(cron="*/15 * * * *", request="每十五分钟记一次当前状态")
    text = st._format_confirmation(job, st.parse_cron(job.cron))
    assert "2026-11-28 14:45" in text
    assert text.index("14:45") < text.index("15:00")


def test_handler_reports_validation_failure():
    out = asyncio.run(st.run("0 0 30 2 *", "每年 2 月 30 日提醒我续费"))
    assert out.startswith("创建失败：")
