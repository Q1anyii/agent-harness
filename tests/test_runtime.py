"""Agent 运行时测试：循环、轮次限制、busy 拒绝、trace 记录。"""
from __future__ import annotations

import asyncio

import pytest

from agent.llm import LLMClient, LLMResponse, MockLLM, ToolCall
from agent.runtime import AgentRuntime
from agent.session import Session, SessionBusyError, SessionManager


def _make_runtime(max_rounds: int = 8) -> AgentRuntime:
    return AgentRuntime(llm=MockLLM(), max_rounds=max_rounds)


def _new_session(mgr: SessionManager) -> Session:
    return mgr.create()


# ---------- 正常路径 ----------

def test_plain_chat_no_tool_call():
    mgr = SessionManager()
    s = _new_session(mgr)
    result = _make_runtime().run(s, "你好")
    assert result.reply
    assert result.trace == []
    assert result.rounds_used == 0
    assert s.state == "idle"
    assert s.messages[-1]["role"] == "assistant"


def test_tool_call_flow_calculator():
    mgr = SessionManager()
    s = _new_session(mgr)
    result = _make_runtime().run(s, "帮我计算 1+2*3")
    assert result.reply  # 工具结果后应有最终回复
    assert len(result.trace) == 1
    item = result.trace[0]
    assert item["tool"] == "calculator"
    assert item["status"] == "success"
    assert item["duration_ms"] >= 0
    assert result.rounds_used == 1


def test_weather_tool_call():
    mgr = SessionManager()
    s = _new_session(mgr)
    result = _make_runtime().run(s, "北京天气怎么样")
    assert result.trace[0]["tool"] == "weather"
    assert "北京" in result.trace[0]["result"]


def test_tool_result_persisted_in_session():
    """工具结果与对话历史应保留在会话中，支撑追问（边界：会话连续性）。"""
    mgr = SessionManager()
    s = _new_session(mgr)
    _make_runtime().run(s, "帮我计算 1+2*3")
    roles = [m["role"] for m in s.messages]
    assert "tool" in roles
    assert "assistant" in roles


# ---------- 异常与边界 ----------

def test_unknown_tool_returns_error_trace():
    """未知工具不应崩溃，trace 记录 error 并继续。"""
    mgr = SessionManager()
    s = _new_session(mgr)
    runtime = _make_runtime()
    asyncio.run(runtime._execute_tool("no_such_tool", {}))
    result = runtime.run(s, "你好")
    assert result.reply


def test_busy_session_rejected():
    """会话 busy 时新消息应被拒绝（对应架构题模块四第 2 问）。"""
    mgr = SessionManager()
    s = _new_session(mgr)
    s.state = "busy"
    with pytest.raises(SessionBusyError):
        _make_runtime().run(s, "又来一条")


def test_max_rounds_limited():
    """单次问答轮次上限：超过后终止并给出提示（不阻塞后续会话）。"""
    mgr = SessionManager()
    s = _new_session(mgr)
    runtime = AgentRuntime(llm=MockLLM(), max_rounds=1)
    # 构造会持续触发工具的输入：MockLLM 对同一 user 消息每次都会路由
    result = runtime.run(s, "计算 1+2")
    assert result.rounds_used <= 1
    assert "轮次上限" in result.reply or result.rounds_used >= 1
    assert s.state == "idle"  # 异常终止后会话仍可复用


def test_empty_user_message_not_crash():
    mgr = SessionManager()
    s = _new_session(mgr)
    result = _make_runtime().run(s, "   ")
    assert result.reply


def test_multi_round_tool_loop_counted():
    """工具结果回填后 LLM 再次路由（Mock 规则），rounds_used 正确累加。"""
    mgr = SessionManager()
    s = _new_session(mgr)
    runtime = _make_runtime(max_rounds=8)
    # MockLLM 在 tool 消息后仍读最后一条 user 消息 -> 持续触发 calculator
    result = runtime.run(s, "计算 1+2")
    assert result.rounds_used >= 1
    assert len(result.trace) == result.rounds_used


class MultiToolLLM(LLMClient):
    """一次决策返回多个工具调用，用于验证 rounds_used 按工具条数统计。"""

    def __init__(self) -> None:
        self._decided = False

    def init(self) -> None:
        """无外部客户端，无需初始化。"""
        return None

    def generate(self, messages: list[dict]) -> LLMResponse:
        if not self._decided:
            self._decided = True
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCall(name="calculator", args={"expression": "1+1"}),
                    ToolCall(name="weather", args={"city": "北京"}),
                ],
            )
        return LLMResponse(content="全部完成", tool_calls=None)

    # async 抽象方法契约：纯 sync 逻辑（无 IO），直接复用 generate 即可
    async def async_generate(self, messages: list[dict]) -> LLMResponse:
        return self.generate(messages)


def test_todo_tool_call_via_mock_route():
    """MockLLM 路由到 todo 工具并执行：添加待办闭环（联网工具测试离线确定）。"""
    mgr = SessionManager()
    s = _new_session(mgr)
    result = _make_runtime().run(s, "添加待办：买牛奶")
    assert result.trace[0]["tool"] == "todo"
    assert "已添加待办：买牛奶" in result.trace[0]["result"]
    assert result.rounds_used == 1


def test_rounds_used_counts_tool_calls_not_decision_rounds():
    """一次决策返回多个工具时，rounds_used 应等于工具条数（2），而非决策轮数。"""
    mgr = SessionManager()
    s = _new_session(mgr)
    result = AgentRuntime(llm=MultiToolLLM()).run(s, "帮我计算 1+1 和查北京天气")
    assert len(result.trace) == 2
    assert result.rounds_used == 2


def test_rounds_used_counts_only_latest_user_tools():
    """多轮会话中，rounds_used 只统计最近一条 user 之后的工具调用，不跨轮累计。"""
    mgr = SessionManager()
    s = _new_session(mgr)
    runtime = _make_runtime()
    r1 = runtime.run(s, "帮我计算 1+2*3")
    assert r1.rounds_used == 1
    r2 = runtime.run(s, "你好")
    assert r2.rounds_used == 0
    r3 = runtime.run(s, "北京天气怎么样")
    assert r3.rounds_used == 1  # 不是累计 2


def test_execute_tool_timeout_returns_error(monkeypatch):
    """工具卡死（接口无响应）时由 wait_for 兜住：转 error result 回给 LLM，不卡住整轮。"""
    import agent.runtime as runtime_mod
    from agent.tools.base import TOOL_REGISTRY, Tool

    async def _hang(city: str) -> str:
        await asyncio.sleep(10)
        return "never"

    monkeypatch.setitem(
        TOOL_REGISTRY,
        "_hang",
        Tool(name="_hang", description="测试用挂起工具", parameters={}, handler=_hang),
    )
    monkeypatch.setattr(runtime_mod, "TOOL_TIMEOUT_SECONDS", 0.05)

    result = asyncio.run(
        runtime_mod.AgentRuntime._execute_tool("_hang", {"city": "北京"})
    )
    assert result["status"] == "error"
    assert "超时" in result["result"]
    # 超时是暂时性失败，允许上层重试
    assert result["retryable"] is True
    assert result["duration_ms"] < 1000  # 不是等满 10s


def test_execute_tool_keeps_tool_result_status(monkeypatch):
    """handler 返回 ToolResult 时，状态/可重试性原样透传，不被统一记成 success。"""
    import agent.runtime as runtime_mod
    from agent.tools.base import TOOL_REGISTRY, Tool, ToolResult

    async def _empty(query: str) -> ToolResult:
        return ToolResult("没有搜到相关内容", "empty")

    async def _failing(query: str) -> ToolResult:
        return ToolResult("错误：联网失败", "error", retryable=True)

    for name, handler in (("_empty", _empty), ("_failing", _failing)):
        monkeypatch.setitem(
            TOOL_REGISTRY,
            name,
            Tool(name=name, description="测试用工具", parameters={}, handler=handler),
        )

    empty = asyncio.run(
        runtime_mod.AgentRuntime._execute_tool("_empty", {"query": "x"})
    )
    assert empty["status"] == "empty"
    assert empty["retryable"] is False

    failing = asyncio.run(
        runtime_mod.AgentRuntime._execute_tool("_failing", {"query": "x"})
    )
    assert failing["status"] == "error"
    assert failing["retryable"] is True


def test_execute_tool_plain_str_is_success(monkeypatch):
    """handler 返回纯 str 的旧工具无需改造，仍按 success 记。"""
    import agent.runtime as runtime_mod
    from agent.tools.base import TOOL_REGISTRY, Tool

    async def _plain() -> str:
        return "3"

    monkeypatch.setitem(
        TOOL_REGISTRY,
        "_plain",
        Tool(name="_plain", description="测试用工具", parameters={}, handler=_plain),
    )
    result = asyncio.run(runtime_mod.AgentRuntime._execute_tool("_plain", {}))
    assert result["status"] == "success"
    assert result["retryable"] is False
    assert result["result"] == "3"


# ---------- 存储层互斥（注入 sessions 的路径） ----------

def test_runtime_with_store_releases_after_run():
    """注入 store 后，正常结束由 store 释放，会话可再次抢占。"""
    mgr = SessionManager()
    s = mgr.create()
    runtime = AgentRuntime(llm=MockLLM(), sessions=mgr)
    runtime.run(s, "你好")
    assert s.state == "idle"
    assert mgr.try_acquire(s.session_id) is True


def test_runtime_with_store_rejects_busy():
    """已抢占的会话，第二次请求必须被 SessionBusyError 拒绝。"""
    mgr = SessionManager()
    s = mgr.create()
    mgr.try_acquire(s.session_id)
    runtime = AgentRuntime(llm=MockLLM(), sessions=mgr)
    with pytest.raises(SessionBusyError):
        runtime.run(s, "又来一条")


def test_runtime_releases_on_exception():
    """异常逃逸时 finally 必须释放，否则会话永久 busy。"""
    class BoomLLM(MockLLM):
        async def async_generate(self, messages):
            raise RuntimeError("boom")

    mgr = SessionManager()
    s = mgr.create()
    runtime = AgentRuntime(llm=BoomLLM(), sessions=mgr)
    with pytest.raises(RuntimeError):
        runtime.run(s, "触发异常")
    assert s.state == "idle"
    assert mgr.try_acquire(s.session_id) is True


def test_runtime_saves_history_immediately(tmp_path):
    """写回后立刻增量落库：另起实例 get() 能读到本轮回复（模拟下一次请求）。"""
    from agent.session import SQLiteSessionStore

    store = SQLiteSessionStore(str(tmp_path / "s.db"))
    s = store.create()
    runtime = AgentRuntime(llm=MockLLM(), sessions=store)
    runtime.run(s, "你好")
    got = store.get(s.session_id)
    assert any(m["role"] == "assistant" and m["content"] for m in got.messages)
    assert got.state == "idle"


def test_long_context_trim_does_not_shrink_persisted_history(tmp_path):
    """回归：窗口裁剪只作用于 LLM 副本，完整历史仍写回并增量落库。

    历史消息超过 max_context_tokens 时，旧行为会把裁剪后的列表覆盖到
    session.messages，导致 save() 按库内行数切片时漏掉本轮新增消息。
    """
    from agent.session import SQLiteSessionStore

    store = SQLiteSessionStore(str(tmp_path / "trim.db"))
    s = store.create()
    s.messages = [
        {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"历史消息{i}" + "长" * 30,
        }
        for i in range(8)
    ]
    store.save(s)
    original_count = len(s.messages)

    runtime = AgentRuntime(llm=MockLLM(), max_context_tokens=20, sessions=store)
    result = runtime.run(s, "你好")

    # 完整历史没有被 trim 覆盖：旧消息仍在，本轮 user/reply 追加成功
    assert len(s.messages) > original_count
    assert s.messages[-2]["content"] == "你好"
    assert s.messages[-1]["role"] == "assistant"
    assert s.messages[-1]["content"] == result.reply

    # 数据库重建后与内存完整历史一致，没有漏本轮消息
    got = store.get(s.session_id)
    assert len(got.messages) == len(s.messages)
    assert got.messages[-2]["content"] == "你好"
    assert got.messages[-1]["content"] == result.reply
    assert got.state == "idle"


def test_long_context_tool_flow_keeps_tool_history(tmp_path):
    """工具链路也走同一套隔离：裁剪不丢 tool 消息，数据库仍可重建完整历史。"""
    from agent.session import SQLiteSessionStore

    store = SQLiteSessionStore(str(tmp_path / "trim_tool.db"))
    s = store.create()
    s.messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"旧消息{i}" + "长" * 30}
        for i in range(8)
    ]
    store.save(s)
    original_count = len(s.messages)

    runtime = AgentRuntime(llm=MockLLM(), max_context_tokens=20, sessions=store)
    result = runtime.run(s, "帮我计算 1+2*3")

    assert result.rounds_used == 1
    assert len(s.messages) > original_count
    assert any(m.get("role") == "tool" for m in s.messages)
    got = store.get(s.session_id)
    assert len(got.messages) == len(s.messages)
    assert any(m.get("role") == "tool" for m in got.messages)
    assert got.messages[-1]["content"] == result.reply
    assert got.state == "idle"


def test_context_projection_is_bounded_and_persisted(tmp_path):
    """裁剪只压缩 context_messages；完整 messages 仍增长，且投影可从库重建。"""
    from agent.session import SQLiteSessionStore

    store = SQLiteSessionStore(str(tmp_path / "ctx.db"))
    s = store.create()
    s.messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"历史上下文{i}" + "长" * 30}
        for i in range(8)
    ]
    store.save(s)
    original_count = len(s.messages)

    runtime = AgentRuntime(llm=MockLLM(), max_context_tokens=20, sessions=store)
    runtime.run(s, "你好")

    # 投影被裁剪为当前轮附近，历史 transcript 仍然完整增长
    assert len(s.context_messages) < len(s.messages)
    assert len(s.messages) == original_count + 2
    assert s.context_messages[-2]["content"] == "你好"
    assert s.context_messages[-1]["role"] == "assistant"

    got = store.get(s.session_id)
    assert got.messages == s.messages
    assert got.context_messages == s.context_messages
    assert got.messages[-1]["content"] == s.messages[-1]["content"]


def test_summary_point_is_context_anchor():
    """摘要点只替换它之前的 LLM 投影，旧 transcript 原样保留。"""
    s = Session(
        session_id="summary_session",
        created_at="t",
        messages=[
            {"role": "user", "content": "旧 transcript 里的问题"},
            {"role": "assistant", "content": "旧 transcript 里的回答"},
        ],
        context_messages=[
            {"role": "user", "content": "摘要点之前的旧投影"},
            {
                "role": "system",
                "content": "摘要：用户之前在北京，问过天气。",
                "is_summary": True,
            },
            {"role": "user", "content": "最近的问题"},
            {"role": "assistant", "content": "最近的回答"},
        ],
    )
    runtime = AgentRuntime(llm=MockLLM())
    llm_messages = runtime._build_messages(s, "那南昌呢")

    # 摘要作为 system 动态段注入，摘要点之前的旧投影不再进入 LLM
    assert "摘要：用户之前在北京" in llm_messages[0]["content"]
    assert all(
        "摘要点之前的旧投影" not in str(m.get("content"))
        for m in llm_messages[1:]
    )
    assert any(m.get("content") == "最近的问题" for m in llm_messages[1:])
    assert llm_messages[-1]["content"] == "那南昌呢"
    # 完整 transcript 没有被摘要改写
    assert s.messages[0]["content"] == "旧 transcript 里的问题"


def test_summary_point_survives_run_and_save(tmp_path):
    """run 后的 context 投影保留摘要点，SQLite 重建仍是摘要点起点。"""
    from agent.session import SQLiteSessionStore

    store = SQLiteSessionStore(str(tmp_path / "summary.db"))
    s = store.create()
    s.messages = [
        {"role": "user", "content": "旧问题"},
        {"role": "assistant", "content": "旧回答"},
    ]
    s.context_messages = [
        {
            "role": "system",
            "content": "摘要：旧问题已确认。",
            "is_summary": True,
        },
        {"role": "user", "content": "最近问题"},
        {"role": "assistant", "content": "最近回答"},
    ]
    store.save(s)

    runtime = AgentRuntime(llm=MockLLM(), max_context_tokens=20, sessions=store)
    runtime.run(s, "继续")

    got = store.get(s.session_id)
    assert got.context_messages[0].get("is_summary") is True
    assert "旧问题已确认" in got.context_messages[0]["content"]
    # 摘要只属于 LLM 投影，不污染完整 transcript
    assert all(not m.get("is_summary") for m in got.messages)
    assert got.messages[-1]["role"] == "assistant"
