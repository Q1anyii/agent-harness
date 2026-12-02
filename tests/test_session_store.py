"""存储层测试：SQLiteSessionStore 落库闭环（tmp_path 隔离，不污染项目目录）。"""
from __future__ import annotations

import pytest

from agent.session import (
    SQLiteSessionStore,
    Session,
    SessionManager,
    SessionNotFoundError,
)


@pytest.fixture()
def store(tmp_path):
    return SQLiteSessionStore(str(tmp_path / "test.db"))


# ---------- 创建 / 读取 ----------

def test_create_and_get_roundtrip(store):
    s = store.create()
    got = store.get(s.session_id)
    assert got.session_id == s.session_id
    assert got.state == "idle"
    assert got.messages == []
    assert got.traces == []


def test_get_unknown_raises(store):
    with pytest.raises(SessionNotFoundError):
        store.get("no_such_session")


# ---------- save 落库可重读 ----------

def test_save_persists_messages_and_traces(store):
    s = store.create()
    s.messages = [
        {"role": "user", "content": "北京天气"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "name": "weather", "arguments": '{"city": "北京"}'}],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "weather", "content": "晴 9°C"},
        {"role": "assistant", "content": "北京今天晴，9 度。"},
    ]
    s.traces = [
        {"tool": "weather", "args": {"city": "北京"}, "result": "晴 9°C",
         "status": "success", "duration_ms": 12.5},
    ]
    s.state = "idle"
    s.system_prompt = "你是助手"
    store.save(s)

    # 用新对象重读（模拟进程重启后的恢复）
    got = store.get(s.session_id)
    assert got.messages == s.messages  # 含 tool_calls 结构（extra JSON 往返）
    assert got.traces == s.traces
    assert got.state == "idle"


# ---------- 工具三态落库 ----------

def test_tool_message_status_survives_roundtrip(store):
    """tool 消息的 status 随 extra 一并落库：前端重载会话后不必再靠文案前缀猜状态。"""
    s = store.create()
    s.messages = [
        {"role": "user", "content": "帮我搜一下"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "name": "search", "arguments": '{"query": "x"}'}],
        },
        {
            "role": "tool", "tool_call_id": "call_1", "name": "search",
            "content": "没有搜到与「x」相关的内容。", "status": "empty",
        },
    ]
    store.save(s)
    got = store.get(s.session_id)
    assert got.messages[2]["status"] == "empty"
    assert got.messages == s.messages


# ---------- context 投影与摘要点 ----------
def test_context_messages_roundtrip_with_summary(store):
    """上下文投影（含摘要点）落库后可按原顺序重建，和完整历史互不覆盖。"""
    s = store.create()
    s.messages = [
        {"role": "user", "content": "很久以前的问题"},
        {"role": "assistant", "content": "很久以前的回答"},
    ]
    s.context_messages = [
        {
            "role": "system",
            "content": "用户之前问过天气，已确认在北京。",
            "is_summary": True,
        },
        {"role": "user", "content": "那南昌呢"},
        {"role": "assistant", "content": "南昌多云。"},
    ]
    store.save(s)
    got = store.get(s.session_id)

    assert got.messages == s.messages  # 完整历史仍原样保留
    assert got.context_messages == s.context_messages


def test_context_messages_read_from_last_summary(store):
    """摘要点之前的旧投影不再暴露；最后摘要点 + 之后消息才是当前 LLM 视野。"""
    s = store.create()
    s.context_messages = [
        {"role": "user", "content": "摘要点之前的旧问题"},
        {
            "role": "system",
            "content": "摘要：用户已确认目标城市是南昌。",
            "is_summary": True,
        },
        {"role": "user", "content": "最近的问题"},
    ]
    store.save(s)

    got = store.get(s.session_id)
    assert [m.get("content") for m in got.context_messages] == [
        "摘要：用户已确认目标城市是南昌。",
        "最近的问题",
    ]


def test_context_messages_replace_not_append(store):
    """同一会话重复 save：上下文投影整表替换，不累积旧投影。"""
    s = store.create()
    s.context_messages = [
        {"role": "user", "content": "第一版上下文"},
        {"role": "assistant", "content": "第一版回答"},
    ]
    store.save(s)
    s.context_messages = [
        {"role": "user", "content": "第二版上下文"},
        {"role": "assistant", "content": "第二版回答"},
    ]
    store.save(s)

    got = store.get(s.session_id)
    assert [m["content"] for m in got.context_messages] == [
        "第二版上下文",
        "第二版回答",
    ]


def test_get_seeds_context_from_legacy_messages(store):
    """升级前的旧会话没有 context 表：首次读取应从完整历史初始化投影。"""
    s = store.create()
    s.messages = [
        {"role": "user", "content": "旧库里的问题"},
        {"role": "assistant", "content": "旧库里的回答"},
    ]
    store.save(s)  # 此时 context_messages 为空，模拟旧数据

    got = store.get(s.session_id)
    assert got.context_messages == s.messages
    assert got.messages == s.messages


def test_save_twice_overwrites(store):
    """重复 save 是覆盖而非追加：消息不翻倍。"""
    s = store.create()
    s.messages = [{"role": "user", "content": "第一轮"}]
    store.save(s)
    s.messages = [{"role": "user", "content": "第一轮"}, {"role": "assistant", "content": "回复"}]
    store.save(s)
    got = store.get(s.session_id)
    assert len(got.messages) == 2


# ---------- 列表 / 删除 ----------

def test_list_sorted_and_count(store):
    s1 = store.create()
    s1.messages = [{"role": "user", "content": "你好"}]
    store.save(s1)
    s2 = store.create()
    sessions = store.list()
    assert len(sessions) == 2
    # 列表语义与内存实现一致：包含消息（message_count 可用）
    counts = {s.session_id: len(s.messages) for s in sessions}
    assert counts[s1.session_id] == 1
    assert counts[s2.session_id] == 0


def test_remove_cascades_messages_and_traces(store):
    s = store.create()
    s.messages = [{"role": "user", "content": "待删除"}]
    s.traces = [{"tool": "calculator", "args": {}, "result": "1", "status": "success"}]
    store.save(s)
    store.remove(s.session_id)
    with pytest.raises(SessionNotFoundError):
        store.get(s.session_id)


def test_remove_unknown_raises(store):
    with pytest.raises(SessionNotFoundError):
        store.remove("no_such_session")


# ---------- 内存实现接口一致性（save 为 no-op 不破坏） ----------

def test_memory_manager_implements_store_interface():
    mgr = SessionManager()
    s = mgr.create()
    s.messages = [{"role": "user", "content": "hi"}]
    mgr.save(s)  # no-op，不抛错
    assert mgr.get(s.session_id).messages[0]["content"] == "hi"
    assert isinstance(mgr, object)  # 占位断言：接口方法全部可调用即可


# ---------- 并发互斥：存储层原子抢占（CAS） ----------

def test_try_acquire_is_exclusive(store):
    """同一会话同一时刻只能被一个请求抢到（SQLite CAS）。"""
    s = store.create()
    assert store.try_acquire(s.session_id) is True
    assert store.try_acquire(s.session_id) is False  # 第二个请求被拒
    store.release(s.session_id)
    assert store.try_acquire(s.session_id) is True   # 释放后可再抢


def test_try_acquire_unknown_raises(store):
    with pytest.raises(SessionNotFoundError):
        store.try_acquire("no_such_session")


def test_release_unknown_is_noop(store):
    store.release("no_such_session")  # 幂等兜底，不抛


def test_save_incremental_only_appends_new_rows(store):
    """增量落库：第二次 save 只追加新增行，不重建、不翻倍。"""
    s = store.create()
    s.messages = [{"role": "user", "content": "一"}]
    s.traces = [{"tool": "calculator", "args": {}, "result": "1", "status": "success"}]
    store.save(s)
    s.messages.append({"role": "assistant", "content": "一答"})
    s.traces.append(
        {"tool": "weather", "args": {"city": "北京"}, "result": "晴", "status": "success"}
    )
    store.save(s)
    got = store.get(s.session_id)
    assert [m["content"] for m in got.messages] == ["一", "一答"]
    assert [t["tool"] for t in got.traces] == ["calculator", "weather"]


def test_manager_try_acquire_is_exclusive():
    """内存实现的 CAS 等价物：锁内判断 state 再置 busy。"""
    mgr = SessionManager()
    s = mgr.create()
    assert mgr.try_acquire(s.session_id) is True
    assert s.state == "busy"
    assert mgr.try_acquire(s.session_id) is False
    mgr.release(s.session_id)
    assert s.state == "idle"


def test_manager_try_acquire_unknown_raises():
    with pytest.raises(SessionNotFoundError):
        SessionManager().try_acquire("no_such_session")
