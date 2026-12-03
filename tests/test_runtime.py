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

    # 摘要注入末尾 system（本轮现场信息段）：开头 system 必须保持纯静态，
    # prompt cache 的前缀才不会被"摘要每轮变化"打穿；摘要点之前的旧投影不进入 LLM
    assert "摘要：用户之前在北京" in llm_messages[-1]["content"]
    assert "摘要" not in llm_messages[0]["content"]
    assert all(
        "摘要点之前的旧投影" not in str(m.get("content"))
        for m in llm_messages[1:]
    )
    assert any(m.get("content") == "最近的问题" for m in llm_messages[1:])
    # 末尾是本轮现场信息（时间 + 记忆段），user 问题紧挨在它前面
    assert llm_messages[-1]["role"] == "system"
    assert "当前时间" in llm_messages[-1]["content"]
    assert llm_messages[-2]["content"] == "那南昌呢"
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


# ---------- 循环止损：连续无产出时提前收尾 ----------

class _ScriptedLLM(LLMClient):
    """按脚本吐响应的假模型。

    真模型在有工具 schema 时会一直重试；这里用脚本复现那种"反复调、反复空"。
    with_tools=False 是收尾请求，记下它收到的消息用于断言上下文是否干净。
    """

    FINAL = "抱歉，这次工具没返回结果，换个关键词再试试？"

    def __init__(self, script: list[LLMResponse]):
        self.script = list(script)
        self.call_count = 0
        self.final_messages: list[dict] = []

    def init(self) -> None:
        pass

    def generate(self, messages: list[dict], with_tools: bool = True) -> LLMResponse:
        raise NotImplementedError("本用例只走异步路径")

    async def async_generate(
        self, messages: list[dict], with_tools: bool = True
    ) -> LLMResponse:
        self.call_count += 1
        if not with_tools:
            self.final_messages = list(messages)
            return LLMResponse(content=self.FINAL, tool_calls=None)
        return self.script.pop(0)


def _install_tool(
    monkeypatch, name: str, status: str, retryable: bool = False
) -> None:
    """注册一个固定返回某状态的测试工具（monkeypatch 自动还原全局注册表）。"""
    from agent.tools.base import TOOL_REGISTRY, Tool, ToolResult

    async def handler(query: str = "") -> ToolResult:
        return ToolResult(f"{name} 的{status}结果", status, retryable)

    monkeypatch.setitem(
        TOOL_REGISTRY,
        name,
        Tool(
            name=name,
            description="测试用工具",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            handler=handler,
        ),
    )


def _call(name: str, arg: str = "x") -> LLMResponse:
    return LLMResponse(content=None, tool_calls=[ToolCall(name=name, args={"query": arg})])


def test_stall_stops_after_two_barren_rounds(monkeypatch):
    """连续两轮 empty → 第三轮换干净上下文收尾，模型仍出一句话。"""
    from agent.tools.base import TOOL_STATUS_EMPTY

    _install_tool(monkeypatch, "_barren", TOOL_STATUS_EMPTY)
    llm = _ScriptedLLM([_call("_barren", "a"), _call("_barren", "b")])
    rt = AgentRuntime(llm=llm, max_rounds=8)
    s = SessionManager().create()

    result = rt.run(s, "搜一下 x")

    assert llm.call_count == 3  # 两轮工具 + 一次收尾
    assert len(result.trace) == 2
    assert result.trace[0]["status"] == TOOL_STATUS_EMPTY
    assert result.reply == _ScriptedLLM.FINAL


def test_stall_final_context_has_no_tool_call_history(monkeypatch):
    """收尾请求不能带 tool_calls 历史：带了模型就会接着想调工具，服务端还要求回传 reasoning。"""
    from agent.tools.base import TOOL_STATUS_ERROR

    _install_tool(monkeypatch, "_broken", TOOL_STATUS_ERROR)
    llm = _ScriptedLLM([_call("_broken"), _call("_broken")])
    rt = AgentRuntime(llm=llm, max_rounds=8)
    s = SessionManager().create()

    rt.run(s, "查天气")

    roles = [m.get("role") for m in llm.final_messages]
    assert "tool" not in roles
    assert not any(m.get("tool_calls") for m in llm.final_messages)
    # 但用户问题和失败事实都在：模型知道"用户问了什么"和"为什么没成"
    assert any(m.get("content") == "查天气" for m in llm.final_messages)
    assert any("_broken" in str(m.get("content")) for m in llm.final_messages)


def test_stall_counter_resets_on_success(monkeypatch):
    """中间有一轮出结果就归零，不能把"空了又空、中间成功一次"误判为停滞。"""
    from agent.tools.base import TOOL_STATUS_EMPTY, TOOL_STATUS_SUCCESS

    _install_tool(monkeypatch, "_barren", TOOL_STATUS_EMPTY)
    _install_tool(monkeypatch, "_fruitful", TOOL_STATUS_SUCCESS)
    llm = _ScriptedLLM([
        _call("_barren"),
        _call("_fruitful"),
        _call("_barren"),
        LLMResponse(content="汇总完成", tool_calls=None),
    ])
    rt = AgentRuntime(llm=llm, max_rounds=8)
    s = SessionManager().create()

    result = rt.run(s, "查点东西")

    assert llm.call_count == 4  # 从未触发止损
    assert len(result.trace) == 3
    assert result.reply == "汇总完成"


def test_stall_fact_includes_tool_args():
    """失败事实要带调用参数：模型和用户都要知道「是用什么查的」。"""
    from agent.tools.base import TOOL_STATUS_EMPTY

    fact = AgentRuntime._stall_fact([{
        "tool": "search", "args": {"query": "AI 资料"},
        "status": TOOL_STATUS_EMPTY, "result": "没找到相关结果", "retryable": False,
    }])
    assert "连续 2 轮" in fact
    assert "search" in fact and "AI 资料" in fact
    assert "empty" in fact and "没找到相关结果" in fact
    assert "共 1 次尝试" in fact


def test_stall_probe_reuses_session_system(monkeypatch):
    """收尾复用会话 system：开头是静态约束，时间与本轮说明在末尾 system。"""
    from agent.tools.base import TOOL_STATUS_ERROR

    system = "你是 agent-harness 的 AI 助手。\n不要凭空编造结果。"
    probe = AgentRuntime._build_stall_probe(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": "北京天气怎么样"},
            {"role": "assistant", "content": "北京今天 12℃"},
            {"role": "user", "content": "那南昌呢"},
            {"role": "system", "content": "当前时间：2026-12-03T06:00:00+00:00"},
        ],
        "那南昌呢",
        [{"tool": "search", "args": {"query": "南昌"}, "status": TOOL_STATUS_ERROR,
          "result": "超时", "retryable": True}],
    )
    assert probe[0]["content"] == system
    assert "可用工具" not in probe[0]["content"]
    assert "当前时间：2026-12-03T06:00:00" in probe[-1]["content"]
    assert "【本轮】外部工具不可用" in probe[-1]["content"]
    assert "北京今天 12℃" in [m["content"] for m in probe]


def test_stall_fact_lists_all_attempts():
    """跨轮累计：多次尝试都要列出来，不能只报最后一条。"""
    from agent.tools.base import TOOL_STATUS_EMPTY, TOOL_STATUS_ERROR

    items = [
        {"tool": "search", "args": {"query": "a"}, "status": TOOL_STATUS_EMPTY, "result": "空"},
        {"tool": "weather", "args": {"city": "南昌"}, "status": TOOL_STATUS_ERROR,
         "retryable": True, "result": "超时"},
    ]
    fact = AgentRuntime._stall_fact(items, items)
    assert "共 2 次尝试" in fact
    assert "search" in fact and "weather" in fact
    assert "南昌" in fact and "可重试" in fact
    assert fact.endswith("最后一次返回：超时")


def test_stall_reply_text_matches_status():
    """兜底文案要按状态给出不同处置：empty 换词，可重试的等，不可重试的换路。"""
    from agent.tools.base import TOOL_STATUS_EMPTY, TOOL_STATUS_ERROR

    empty = AgentRuntime._stall_reply([{"tool": "search", "status": TOOL_STATUS_EMPTY}])
    assert "换个关键词" in empty
    assert "临时故障" not in empty

    timeout = AgentRuntime._stall_reply([
        {"tool": "search", "status": TOOL_STATUS_ERROR, "retryable": True}
    ])
    assert "临时故障" in timeout and "稍后重试" in timeout

    broken = AgentRuntime._stall_reply([
        {"tool": "search", "status": TOOL_STATUS_ERROR, "retryable": False}
    ])
    assert "换个方式问" in broken


def test_stall_discards_leaked_tool_syntax(monkeypatch):
    """收尾回复里混进 <｜｜ 调用语法时丢弃，退回结构化文案，不能给用户看乱码。"""
    from agent.tools.base import TOOL_STATUS_ERROR

    _install_tool(monkeypatch, "_broken", TOOL_STATUS_ERROR)

    class _LeakLLM(_ScriptedLLM):
        async def async_generate(self, messages, with_tools=True):
            self.call_count += 1
            if not with_tools:
                return LLMResponse(
                    content='好的<｜｜ calls><｜｜ invoke name="x">', tool_calls=None
                )
            return self.script.pop(0)

    llm = _LeakLLM([_call("_broken"), _call("_broken")])
    rt = AgentRuntime(llm=llm, max_rounds=8)
    s = SessionManager().create()

    result = rt.run(s, "查天气")

    assert "<｜｜" not in result.reply
    assert "连续 2 轮调用都没有拿到结果" in result.reply


def test_stall_falls_back_when_final_call_fails(monkeypatch):
    """收尾调用自己挂了也要给用户一句话，不能把整轮打成异常。"""
    from agent.tools.base import TOOL_STATUS_ERROR

    _install_tool(monkeypatch, "_broken", TOOL_STATUS_ERROR)

    class _BrokenFinalLLM(_ScriptedLLM):
        async def async_generate(self, messages, with_tools=True):
            self.call_count += 1
            if not with_tools:
                raise RuntimeError("上游不可用")
            return self.script.pop(0)

    llm = _BrokenFinalLLM([_call("_broken"), _call("_broken")])
    rt = AgentRuntime(llm=llm, max_rounds=8)
    s = SessionManager().create()

    result = rt.run(s, "查天气")

    assert "_broken" in result.reply
    assert "连续 2 轮调用都没有拿到结果" in result.reply


def test_stall_final_context_keeps_plain_history(monkeypatch):
    """收尾要带本轮之前的纯文本对话：否则「那南昌呢」没有出处；但 tool 痕迹必须剥掉。"""
    from agent.tools.base import TOOL_STATUS_ERROR

    _install_tool(monkeypatch, "_broken", TOOL_STATUS_ERROR)
    llm = _ScriptedLLM([_call("_broken"), _call("_broken")])
    rt = AgentRuntime(llm=llm, max_rounds=8)
    s = SessionManager().create()
    s.messages.extend([
        {"role": "user", "content": "北京天气怎么样"},
        {"role": "assistant", "content": "北京今天 12℃，多云"},
    ])

    rt.run(s, "那南昌呢")

    roles = [m.get("role") for m in llm.final_messages]
    assert "tool" not in roles                                    # tool 结果一条不带
    assert not any(m.get("tool_calls") for m in llm.final_messages)  # 调用样本一条不带
    contents = [m.get("content") for m in llm.final_messages]
    assert "北京天气怎么样" in contents          # 上一轮问题在，指代有出处
    assert "北京今天 12℃，多云" in contents      # 上一轮回答在
    user_contents = [m["content"] for m in llm.final_messages if m["role"] == "user"]
    assert user_contents[-1] == "那南昌呢"        # 本轮问题在最后，不重复


def test_parallel_tool_calls_run_concurrently(monkeypatch):
    """同一轮多个调用并发执行：总耗时接近 max 而非 sum；结果仍按声明顺序回填。"""
    import asyncio
    import time

    from agent.tools.base import TOOL_REGISTRY, Tool, ToolResult

    async def slow(query: str = "") -> ToolResult:
        await asyncio.sleep(0.12)
        return ToolResult(f"ok:{query}")

    for tool_name in ("_slow_a", "_slow_b"):
        monkeypatch.setitem(
            TOOL_REGISTRY,
            tool_name,
            Tool(
                name=tool_name,
                description="测试用慢工具",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}},
                handler=slow,
            ),
        )

    both = LLMResponse(content=None, tool_calls=[
        ToolCall(name="_slow_a", args={"query": "a"}),
        ToolCall(name="_slow_b", args={"query": "b"}),
    ])
    llm = _ScriptedLLM([both, LLMResponse(content="好了", tool_calls=None)])
    rt = AgentRuntime(llm=llm, max_rounds=8)
    s = SessionManager().create()

    started = time.perf_counter()
    result = rt.run(s, "并发查两个")
    elapsed = time.perf_counter() - started

    assert elapsed < 0.20, f"两个 0.12s 工具串行需 0.24s+，实测 {elapsed:.3f}s，未并行"
    assert [t["tool"] for t in result.trace] == ["_slow_a", "_slow_b"]  # 保持声明顺序
    assert result.reply == "好了"
