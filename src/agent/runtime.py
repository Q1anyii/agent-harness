"""Agent 运行时：自实现类 LangGraph 的最小循环（状态机 + 工具调用 + 轮次限制）。"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

from agent.constants import (
    MAX_CONTEXT_TOKENS,
    MAX_ROUNDS,
    MAX_STALL_ROUNDS,
    MEMORY_RECALL_K,
    STALL_HISTORY_MESSAGES,
    TOOL_SERIAL_NAMES,
    TOOL_TIMEOUT_SECONDS,
)
from agent.context import build_system_prompt, trim_messages
from agent.events import EventQueue
from agent.llm import LLMClient, LLMResponse
from agent.memory import MemoryExtractor, MemoryStrategy
from agent.session import Session, SessionBusyError, SessionStore
from agent.tools import (
    TOOL_STATUS_EMPTY,
    TOOL_STATUS_ERROR,
    TOOL_STATUS_SUCCESS,
    ToolResult,
    get_tool,
)

logger = logging.getLogger(__name__)


@dataclass
class AgentResult:
    reply: str
    trace: list[dict]
    rounds_used: int  # 工具调用次数：最近一条 user 消息之后实际执行的工具条数
    max_rounds: int


class AgentRuntime:
    """最小循环：

    Step1 接收用户输入
    Step2 LLM 判断直接回复 or 调用工具
    Step3 调用工具
    Step4 根据工具结果判断继续 loop 还是返回给用户
    """

    def __init__(self, llm: LLMClient, max_rounds: int = MAX_ROUNDS,
                 max_context_tokens: int = MAX_CONTEXT_TOKENS,
                 queue: EventQueue | None = None,
                 memory: MemoryStrategy | None = None,
                 memory_recall_k: int = MEMORY_RECALL_K,
                 memory_extractor: MemoryExtractor | None = None,
                 sessions: SessionStore | None = None) -> None:
        self.llm = llm
        self.max_rounds = max_rounds
        # context 窗口上限：估算 token 超限时从最旧裁剪（见 agent/context.py）
        self.max_context_tokens = max_context_tokens
        # 流式事件队列：传入则生成过程事件（reasoning/工具调用/回复增量）实时入队，
        # 前端轮询消费；不传则静默跳过（既有 sync 测试零影响）
        self.queue = queue
        # 长期记忆（⑦）：传入则每轮 QA 落库 + 本轮提问召回 top-k 拼入 system。
        # 默认 None：不配即无记忆（既有测试零影响），插件化策略可换实现。
        self.memory = memory
        self.memory_recall_k = memory_recall_k
        # 落库层 LLM 提取器（⑦）：配置后每轮 QA 先经 LLM 提取自包含事实再落库，
        # 指代（"那南昌呢"承接上文）由提取上下文消解；不配则直接存原始 QA。
        self.memory_extractor = memory_extractor
        # 会话仓储（可选）：注入后互斥与落库都走存储层（SQLite 模式跨请求可靠）；
        # 不注入则退化为 Session.state 内存判断 + 不落库（既有测试零影响）。
        self.sessions = sessions

    def _acquire(self, session: Session) -> None:
        """抢占会话：存储层原子 CAS 优先，未注入 store 时退化为内存 state 判断。"""
        if self.sessions is not None:
            if not self.sessions.try_acquire(session.session_id):
                raise SessionBusyError("会话正忙，请等上一条消息处理完成")
            session.state = "busy"  # 内存副本同步（列表接口展示用）
            return
        if session.state != "idle":
            raise SessionBusyError("会话正忙，请等上一条消息处理完成")
        session.state = "busy"

    def _release(self, session: Session) -> None:
        """释放会话：store 实现负责持久化，内存副本同步（幂等）。"""
        if self.sessions is not None:
            self.sessions.release(session.session_id)
        session.state = "idle"

    def _build_context(
        self, session: Session, user_content: str
    ) -> tuple[list[dict], list[dict], list[dict]]:
        """构造三份消息，职责隔离：

        - ``request_messages``：静态 system + 持久化上下文投影 + 本轮 user
          + 末尾 system（当前时间 + 长期记忆），经窗口裁剪，只发给 LLM；
        - ``history_messages``：完整历史 + 本轮 user，不含 system，写回
          ``session.messages`` 并落库（前端展示/审计的真相源）；
        - ``persisted_context``：裁剪后的 LLM 上下文投影（含 last_summary 摘要点），
          写回 ``session.context_messages`` 并落库。

        投影与完整历史分离：trim 只更新持久化投影，不会缩短 ``session.messages``。
        ``session.context_messages`` 为空时（首次运行/旧库升级）从完整历史初始化一次；
        有摘要点时只把「最后摘要点 + 之后的消息」发给 LLM。
        """
        # 完整历史是持久化与前端展示的真相源，不做裁剪；只复制列表，不污染原列表。
        history_messages: list[dict] = list(session.messages)
        history_messages.append({"role": "user", "content": user_content})
        # system prompt：会话开始时构造一次（纯静态：角色 + 行为约束），之后复用。
        # 工具清单不写进 system——它由请求的 tools 参数承载；当前时间也不写进，
        # 拼在本轮末尾 system（见下方 tail_parts）。
        if not session.system_prompt:
            session.system_prompt = build_system_prompt()
        system = session.system_prompt
        # 长期记忆召回（⑦）：以当前提问为 query 检索 top-k。
        # 作为**本轮末尾**的 system 段追加（trim 之后），不拼进开头 system：
        # 开头 system 保持稳定，prompt cache 的前缀才能命中；记忆是「本轮参考」，
        # 生命周期只有这一轮，也不该写回 session.system_prompt。
        # 短期窗口裁掉的历史信息可经此召回，形成"短期窗口 + 长期记忆"闭环。
        memory_text = ""
        if self.memory:
            try:
                hits = self.memory.recall(
                    user_content, k=self.memory_recall_k, session_id=session.session_id
                )
            except Exception:  # noqa: BLE001 - 记忆召回是增强项，失败按"无记忆"处理
                logger.warning("长期记忆召回失败，本轮按无记忆处理", exc_info=True)
                hits = []
            if hits:
                memories_text = "\n".join(f"- {e.content}" for e in hits)
                memory_text = "【长期记忆（历史问答，仅供参考）】\n" + memories_text

        # 上下文投影优先；旧会话没有投影时用完整历史初始化（只读，真正回写发生在
        # async_run 正常收尾时）。摘要点之前的内容不再进入后续请求。
        context_source = (
            list(session.context_messages)
            if session.context_messages
            else [dict(m) for m in session.messages if m.get("role") != "system"]
        )
        last_summary = max(
            (i for i, m in enumerate(context_source) if m.get("is_summary")),
            default=-1,
        )
        summary_text = ""
        if last_summary >= 0:
            summary_msg = context_source[last_summary]
            context_source = context_source[last_summary + 1:]
            summary_text = str(summary_msg.get("content") or "")
        else:
            summary_msg = None
        # 投影里只允许普通消息；role=system 仅作为摘要点存在，已合并进 system。
        raw_context_messages = [
            m for m in context_source if m.get("role") != "system"
        ]

        request_messages = [
            {"role": "system", "content": system},
            *raw_context_messages,
            {"role": "user", "content": user_content},
        ]
        # 上下文膨胀压缩：只裁剪请求视图，不裁剪完整 history；最新 user 无条件保留。
        request_messages = trim_messages(
            request_messages, self.max_context_tokens
        )
        # 本轮现场信息：时间 + 记忆段，追加在最后一条 user 之后。
        # 开头 system 保持纯静态（角色 + 约束），prompt cache 前缀才不会每轮失效；
        # 时间也不再写进 system_prompt 缓存——真实 LLM 无内置时钟，每轮显式给。
        tail_parts = [f"当前时间：{datetime.now(timezone.utc).isoformat()}"]
        if summary_text:
            tail_parts.append("【历史摘要（上下文压缩，供参考）】\n" + summary_text)
        if memory_text:
            tail_parts.append(memory_text)
        request_messages.append(
            {"role": "system", "content": "\n\n".join(tail_parts)}
        )
        # 持久化投影保留摘要点（它不进入 LLM 的逐条消息列表），普通消息取请求视图的裁剪结果。
        persisted_context = (
            [summary_msg] if summary_msg is not None else []
        ) + [m for m in request_messages if m.get("role") != "system"]
        return request_messages, history_messages, persisted_context

    def _build_messages(self, session: Session, user_content: str) -> list[dict]:
        """兼容既有调用：只返回发给 LLM 的裁剪后消息列表。"""
        llm_messages, _, _ = self._build_context(session, user_content)
        return llm_messages

    def run(self, session: Session, user_content: str) -> AgentResult:
        """同步入口：仅供测试与脚本调用，内部复用 async_run 的完整主循环。

        工具与记忆落库均为 async 实现，同步上下文没有可 await 的环境，
        因此用 asyncio.run 起一个事件循环承载一次完整执行。
        """
        return asyncio.run(self.async_run(session, user_content))

    async def async_run(self, session: Session, user_content: str) -> AgentResult:
        # 0) 会话忙时拒绝新消息（对应架构题模块四第 2 问）。注入 sessions 时走
        #    存储层原子抢占：SQLite 模式下每次 get() 都是新对象，靠内存 state 判断
        #    会让两个请求双双放行；未注入则退化为内存判断（既有测试路径）。
        self._acquire(session)
        released = False
        try:
            # 1) 构造三份消息：llm_messages 裁剪后只给 LLM；history_messages 保留完整
            #    历史（含本轮 user）；context_messages 是持久化上下文投影（含摘要点）。
            messages, history_messages, context_messages = self._build_context(
                session, user_content
            )
            trace: list[dict] = []

            # 2) 最多循环 max_rounds 轮：每轮让 LLM 决策"直接回复 or 调用工具"
            last_reasoning: str | None = None
            stalled_rounds = 0  # 连续「本轮工具全部无产出」的轮数（无进展检测）
            round_items: list[dict] = []  # 最近一轮的工具结果（无进展判定用）
            attempts: list[dict] = []  # 跨轮累计的工具尝试（收尾时让模型看到试过什么）
            reply = ""
            for _ in range(self.max_rounds):
                # 2a) 上一轮已判定无进展：本轮不再请求工具，换「纯文本历史 + 本轮问题 +
                #     失败事实」请模型把话说清楚。判断放在循环顶部而非工具执行后，
                #     收尾就是一次普通请求，不额外多打一次 LLM，也不占 tool 轮次。
                if stalled_rounds >= MAX_STALL_ROUNDS:
                    # 复用请求视图（已裁剪、字段受控）；_plain_history 会重建 dict，
                    # reasoning / status 等扩展字段不会带进收尾请求。
                    reply = await self._finalize_in_loop(
                        messages, user_content, round_items, attempts
                    )
                    if reply is None:  # 模型给不出干净回复 → 确定性文案兜底
                        reply = self._stall_reply(round_items, attempts)
                    break
                response: LLMResponse = await self.llm.async_generate(messages)
                # 记录本轮思考过程：最终回复消息会带上最后一轮的 reasoning（落库供前端穿插渲染）
                if response.reasoning:
                    last_reasoning = response.reasoning
                # 2b) 思考过程事件：LLM 返回 reasoning 时实时入队（⑥ 前端显示思考过程）
                if self.queue and response.reasoning:
                    self.queue.publish(session.session_id, {
                        "type": "reasoning", "content": response.reasoning,
                    })
                if response.tool_calls:
                    # 3a) LLM 决定调用工具 → 先把"决策消息"记入历史：
                    #     一条 assistant 消息，tool_calls 是 OpenAI 兼容形状的纯 dict 列表，
                    #     每条调用分配唯一 id（ToolCall.id 为空时用 uuid 兜底）。
                    #     arguments 必须是 JSON 字符串（协议要求），工具参数 dict 用 json.dumps 序列化。
                    #     reasoning 一并落库：刷新全量后思考过程不丢，前端按时间序穿插渲染（⑥）。
                    decision = {
                        "role": "assistant",
                        "content": None,
                        "reasoning": response.reasoning,
                        "tool_calls": [
                            {
                                "id": call.id or f"call_{uuid.uuid4().hex[:12]}",
                                "name": call.name,
                                "arguments": json.dumps(call.args, ensure_ascii=False),
                            }
                            for call in response.tool_calls
                        ],
                    }
                    messages.append(decision)
                    history_messages.append(decision)
                    context_messages.append(decision)

                    # 3b) 并发执行工具：一次决策里的多个调用同时发（总耗时取 max 而非求和）。
                    #     gather 的返回列表与入参同序，回填后 trace / round_items 仍是声明顺序
                    #     （_stall_fact 依赖 round_items[-1] 是「最后一个声明」而非「最快完成」）。
                    #     有写副作用的工具（todo）仍串行：同轮 add/done 并行会丢先后语义。
                    calls = list(response.tool_calls)
                    # 工具调用事件先一次性发（② 前端 AI 消息块内的工具子组件）
                    for call, tc in zip(calls, decision["tool_calls"]):
                        if self.queue:
                            self.queue.publish(session.session_id, {
                                "type": "tool_call", "id": tc["id"],
                                "name": call.name, "args": call.args,
                            })

                    round_items = [{} for _ in calls]
                    parallel_idx = [
                        i for i, c in enumerate(calls) if c.name not in TOOL_SERIAL_NAMES
                    ]
                    if parallel_idx:
                        done = await asyncio.gather(*[
                            self._execute_tool(calls[i].name, calls[i].args)
                            for i in parallel_idx
                        ])
                        for i, item in zip(parallel_idx, done):
                            round_items[i] = item
                    for i, call in enumerate(calls):
                        if call.name in TOOL_SERIAL_NAMES:
                            round_items[i] = await self._execute_tool(call.name, call.args)

                    # 3b-2) 按声明顺序回填：trace / 事件 / tool 消息共用同一顺序，与完成先后无关
                    for call, tc, item in zip(calls, decision["tool_calls"], round_items):
                        trace.append(item)
                        # 工具结果事件：与 tool_call 同 id 配对；status 三态透传给前端
                        if self.queue:
                            self.queue.publish(session.session_id, {
                                "type": "tool_result", "id": tc["id"],
                                "name": call.name, "result": item["result"],
                                "status": item["status"], "duration_ms": item["duration_ms"],
                            })
                        # tool 消息带上 status：写入历史后，前端重载会话也能直接读状态，
                        # 不必再靠 content 的前缀猜（_to_openai_messages 是白名单构造，
                        # 该字段不会污染发给模型的 OpenAI 请求）
                        tool_msg = {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": call.name,
                            "content": item["result"],
                            "status": item["status"],
                        }
                        messages.append(tool_msg)
                        history_messages.append(tool_msg)
                        context_messages.append(tool_msg)

                    # 3c) 无进展检测：本轮工具全部 empty/error 记一次停滞，任一出结果就归零。
                    #     连续 MAX_STALL_ROUNDS 轮没有产出，说明这条路走不通，
                    #     继续转下去只会把 token 和上下文烧在同一件无果的事上。
                    attempts.extend(round_items)
                    all_barren = all(i["status"] != TOOL_STATUS_SUCCESS for i in round_items)
                    stalled_rounds = stalled_rounds + 1 if all_barren else 0
                    if stalled_rounds >= MAX_STALL_ROUNDS:
                        logger.info(
                            "连续 %d 轮工具无产出，下一轮转为无工具收尾（最后状态：%s）",
                            stalled_rounds, round_items[-1]["status"],
                        )
                    continue  # 3d) 工具结果已放回上下文，进入下一轮（或循环顶部的收尾分支）
                # 4) LLM 直接给出最终回复：跳出循环
                reply = response.content
                break
            else:
                # 5) 达到轮次上限仍未结束：终止并提示（不阻塞后续会话）
                reply = f"已达到单次问答工具调用轮次上限（{self.max_rounds} 轮），已终止本次执行。"

            # 5a) 流式输出：最终回复切成增量块入队（前端逐块渲染，done 标记收尾）
            self._publish_reply(session.session_id, reply)

            # 5b) 立刻把最终回复追加为 assistant 消息并写回会话（历史持久化到 session）
            #    system prompt 是运行时注入的上下文，不写入对话历史（存储保持干净）
            #    带上最后一轮 reasoning：思考过程随最终回复一并落库（⑥ 全量刷新后仍在）
            #    紧跟推送执行：让"对外已可见"与"内部已持久"立刻对齐——前端收到 done
            #    后往往立刻追问，若此刻历史还没写回，下一轮读到的上下文就缺了本轮回复
            history_snapshot = list(session.messages)  # 本轮回复写入前的历史，供记忆提取消解指代

            reply_msg: dict = {"role": "assistant", "content": reply}
            if last_reasoning:
                reply_msg["reasoning"] = last_reasoning
            # 最终回复后本轮不会再调用 LLM；messages 是请求视图，不回填最终回复。
            history_messages.append(reply_msg)
            context_messages.append(reply_msg)
            # 完整历史是持久化真相源；LLM 上下文（messages）可能已被裁剪，
            # 绝不能拿裁剪后的列表覆盖 session.messages。
            session.messages = history_messages
            session.context_messages = context_messages
            session.traces.extend(trace)

            # 5c) 历史立刻落库：SQLite 模式下 get() 从库重建，若等 endpoint 收尾再 save，
            #     下一轮请求可能读到"缺本轮回复"的历史。增量写入，成本只与新增条数相关。
            if self.sessions is not None:
                self.sessions.save(session)

            # 5d) 本轮对话到此结束：立刻释放会话。state 兼作并发互斥，语义是"本轮问答
            #     是否还在生产"，与记忆有没有落完无关——记忆是旁路，不该让会话继续 busy
            #     （否则前端已收到 done、追问却被 409 拒掉）。
            #     release 后紧跟 released=True（中间无 await），正常路径不会把下一轮
            #     刚抢到的持有权误放掉。
            self._release(session)
            released = True

            # 5e) 长期记忆落库（⑦）：有提取器则 LLM 提取自包含事实后逐条落库，
            #     否则直接存原始 QA。短期窗口裁掉的信息可经召回重新进入上下文。
            #     记忆是弱一致性的附属功能，排在推送与历史写回之后：任一环节失败
            #     都只记日志，不影响已推送的回复、已写回的历史与已释放的会话。
            try:
                await asyncio.to_thread(
                    self._remember_round, session, user_content, reply, history_snapshot
                )
            except Exception:  # noqa: BLE001 - 兜底：记忆失败不影响本轮对话
                logger.warning("记忆落库异常，本轮跳过", exc_info=True)

            # 6) 工具调用次数 = 最近一条 user 消息之后出现的 tool 消息数，
            #    即本次问答实际执行的工具条数（历史会话中的工具调用不计入）。
            last_user_idx = max(
                i for i, m in enumerate(history_messages) if m.get("role") == "user"
            )
            tool_calls_used = sum(
                1 for m in history_messages[last_user_idx + 1:] if m.get("role") == "tool"
            )
            return AgentResult(
                reply=reply,
                trace=trace,
                rounds_used=tool_calls_used,
                max_rounds=self.max_rounds,
            )
        finally:
            # 7) 异常路径兜底：未走到正常释放的异常（LLM 报错、工具异常逃逸等）
            #    必须把会话放回 idle，否则该会话会永久 busy、后续消息持续 409。
            if not released:
                self._release(session)

    @staticmethod
    def _chunk_text(text: str, size: int = 24) -> list[str]:
        """把完整回复切成固定大小的增量块（模拟流式传输）。"""
        return [text[i:i + size] for i in range(0, len(text), size)] or [""]

    def _publish_reply(self, session_id: str, reply: str) -> None:
        """流式输出：最终回复切块入队（done 标记最后一块）。

        当前是"切块模拟流式"；真实逐 token 流后续可在 LLMClient 加 stream 接口
        后改为边生成边入队，EventQueue 抽象与前端轮询无需改动。
        """
        if not self.queue:
            return
        chunks = self._chunk_text(reply)
        for i, chunk in enumerate(chunks):
            self.queue.publish(session_id, {
                "type": "message_delta",
                "delta": chunk,
                "done": i == len(chunks) - 1,
            })

    def _remember_round(
        self,
        session: Session,
        user_content: str,
        reply: str,
        history_snapshot: list[dict] | None = None,
    ) -> None:
        """长期记忆落库（⑦）：LLM 提取自包含事实后逐条落库。

        写入管线对齐 mem0（MEM0_DEEP_DIVE.md §1）：
        - P1 已有记忆：以本轮提问召回相关记忆，供提取器判重/合并参考（防幻觉）；
        - P0 最近消息：最近 k 条历史消息进提取上下文，消解指代（"那南昌呢"承接上文）；
        - P2 LLM 提取：从「已有记忆 + 最近消息 + 本轮 QA」提取自包含事实；
        - P4/P5 去重：BM25Memory.remember 内 md5 去重，完全重复不重复入库。
        未配置提取器时直接存原始 QA（兼容既有行为）。

        history_snapshot 是「本轮回复写入前」的历史快照：调用点已先把回复写回会话
        （保证推送与持久对齐），不传快照时最近消息切片会把本轮回复也取进来——既与
        qa 里的 A 重复，又挤掉一条真正的上文。

        记忆是**弱一致性的附属功能**（对齐 Mitta「优化而非硬依赖」）：召回/提取/写入
        任一环节失败都降级跳过，绝不向主流程抛异常。它排在本轮回复推送、历史写回与
        会话释放之后，失败只影响记忆自身；与下一轮的记忆提取在线程池里并行执行，
        不加锁（BM25Memory 只有 list 追加与推导遍历，最坏是轻微重复入库）。
        """
        if not self.memory:
            return
        qa = f"Q: {user_content}\nA: {reply}"
        if self.memory_extractor is None:
            self._remember_safely(session.session_id, qa)
            return
        try:
            existing = self.memory.recall(
                user_content, k=5, session_id=session.session_id
            )
        except Exception:  # noqa: BLE001 - 召回失败不阻断落库，按无已有记忆处理
            logger.warning("记忆提取前召回失败，按无已有记忆处理", exc_info=True)
            existing = []
        recent_source = (
            history_snapshot if history_snapshot is not None else session.messages
        )
        recent = [
            str(m.get("content", ""))
            for m in recent_source[-self.memory_extractor.recent_k:]
            if m.get("content")
        ]
        try:
            facts = self.memory_extractor.extract(existing, qa, recent)
        except Exception:  # noqa: BLE001 - LLM 提取失败（网络/超时）降级存原始 QA
            logger.warning("记忆提取失败，降级存原始 QA", exc_info=True)
            facts = [qa]
        for fact in facts:
            self._remember_safely(session.session_id, fact)

    def _remember_safely(self, session_id: str, content: str) -> None:
        """单条记忆写入兜底：失败只记日志，不影响本轮回复与历史写回。"""
        try:
            self.memory.remember(session_id, content)
        except Exception:  # noqa: BLE001 - 记忆写入是旁路，失败跳过该条
            logger.warning("记忆写入失败，跳过该条", exc_info=True)

    async def _finalize_in_loop(
        self,
        request_messages: list[dict],
        user_content: str,
        round_items: list[dict],
        attempts: list[dict] | None = None,
    ) -> str | None:
        """无进展收尾：带纯文本历史请模型说一句话；失败或泄漏返回 None（调用方退文案）。

        为什么不能把请求视图原样再发一次：那段历史里有 `assistant + tool_calls` 与
        tool 消息，模型会顺着往下写调用语法（`<｜｜ invoke ...｜｜>`），服务端还会要求
        回传 `reasoning_content`（缺了 400，补了又可能把特殊 token 当正文吐出来）。
        剥掉工具痕迹、只留已完成轮次的纯文本对话，既保住多轮指代（"那南昌呢"），
        又没有可续写的调用样本。

        历史只取本轮 user 之前：本轮的 assistant 中间态（"我去查一下"）都挂在
        tool_calls 决策消息上，本身就会被剥掉，模型不会以为还有个动作没做完。

        也不能只给结构化文案：那一轮就完全没有模型内容了，用户看到的是一句系统报错。
        所以模型这条路径优先，结构化文案只做兜底。
        """
        probe = self._build_stall_probe(request_messages, user_content, round_items, attempts)
        try:
            response = await self.llm.async_generate(probe, with_tools=False)
        except Exception:  # noqa: BLE001 - 收尾失败不能把整轮打成异常
            logger.warning("收尾调用失败，改用结构化文案", exc_info=True)
            return None
        content = (response.content or "").strip()
        if not content:
            return None
        if self._is_tool_leak(content, response):
            logger.warning("收尾回复疑似泄漏工具调用语法，改用结构化文案")
            return None
        return content

    @classmethod
    def _build_stall_probe(
        cls,
        request_messages: list[dict],
        user_content: str,
        round_items: list[dict],
        attempts: list[dict] | None = None,
    ) -> list[dict]:
        """收尾请求：复用会话 system（行为约束、当前时间、长期记忆）+ 纯文本历史。

        复用 system 的前提是它不再列工具清单（见 context.build_system_prompt）：
        否则等于在收尾时提醒模型「你还有工具」，诱导它续写调用。

        结构：会话 system（由 `_plain_history` 从历史里带出）+ 纯文本历史 +
        本轮问题 + 末尾 system（记忆段 + 本轮工具不可用 + 失败事实）。末尾这条
        与本轮问题同生命周期，不写回会话。
        """
        last_user = max(
            (i for i, m in enumerate(request_messages) if m.get("role") == "user"),
            default=-1,
        )
        # 记忆段在最后一条 user 之后（_build_context 追加），这里取出来并入末尾 system
        tail_parts = [
            str(m.get("content") or "")
            for m in request_messages[max(last_user, 0) + 1:]
            if m.get("role") == "system" and str(m.get("content") or "").strip()
        ]
        tail_parts.append("【本轮】外部工具不可用，不要编造实时数据。")
        tail_parts.append(
            f"【工具状态】{cls._stall_fact(round_items, attempts)}。请向用户说明没拿到结果的原因。"
        )
        return [
            *cls._plain_history(request_messages),
            {"role": "user", "content": user_content},
            {"role": "system", "content": "\n\n".join(tail_parts)},
        ]

    @staticmethod
    def _plain_history(request_messages: list[dict]) -> list[dict]:
        """剥掉工具痕迹，只留本轮之前的纯文本对话（最多 STALL_HISTORY_MESSAGES 条）。

        - 丢掉 tool 消息与带 tool_calls 的 assistant 决策消息：留着就是「调用样本」，
          模型会续写，也会触发 DeepSeek 的 reasoning_content 校验；
        - 保留 system（会话约束）：它在最后一条 user 之前，是收尾唯一该继承的「规则」；
        - 合并相邻同角色：中间态剥掉后可能出现两个连续 user（"查天气" → "那南昌呢"）；
        - 只取最后一条 user 之前：本轮问题由调用方单独追加，避免重复；
        - 只重建 role/content：reasoning、status 等扩展字段一律不带。
        """
        last_user = max(
            (i for i, m in enumerate(request_messages) if m.get("role") == "user"),
            default=-1,
        )
        plain: list[dict] = []
        for m in request_messages[: max(last_user, 0)]:
            role = m.get("role")
            if role not in ("user", "assistant", "system") or m.get("tool_calls"):
                continue
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            if plain and plain[-1]["role"] == role:
                plain[-1]["content"] = f"{plain[-1]['content']}\n{content}"
            else:
                plain.append({"role": role, "content": content})
        # 截断时保留开头的 system：它是会话约束，不能被「最近 N 条」挤掉
        if plain and plain[0]["role"] == "system":
            return plain[:1] + plain[1:][-(STALL_HISTORY_MESSAGES - 1):]
        return plain[-STALL_HISTORY_MESSAGES:]

    @staticmethod
    def _stall_fact(
        round_items: list[dict], attempts: list[dict] | None = None
    ) -> str:
        """把失败事实压成一句话：收尾请求与兜底文案共用同一份描述。

        列出的是**跨轮累计**的每次尝试（tool + 参数 + 状态），不是只报最后一条：
        同一轮可能调了 search / weather / calculator，只说最后一个会让模型以为
        只试过一次。结果摘要只保留最后一次，避免整句被 detail 撑爆。
        """
        items = attempts or round_items or [{}]
        parts: list[str] = []
        for it in items:
            tool_name = it.get("tool", "工具")
            status = it.get("status", TOOL_STATUS_ERROR)
            args = it.get("args") or {}
            args_text = json.dumps(args, ensure_ascii=False) if args else ""
            if len(args_text) > 40:
                args_text = args_text[:40] + "…"
            retryable = "，可重试" if it.get("retryable") else ""
            parts.append(
                f"{tool_name}（参数 {args_text}，{status}{retryable}）"
                if args_text
                else f"{tool_name}（{status}{retryable}）"
            )
        last = items[-1]
        detail = str(last.get("result", "")).strip().replace("\n", " ").rstrip("。")
        if len(detail) > 80:
            detail = detail[:80] + "…"
        return (
            f"连续 {MAX_STALL_ROUNDS} 轮调用都没有拿到结果，共 {len(items)} 次尝试："
            + " → ".join(parts)
            + f"。最后一次返回：{detail}"
        )

    @classmethod
    def _stall_reply(cls, round_items: list[dict], attempts: list[dict] | None = None) -> str:
        """兜底文案：模型也不可用时的确定性回复。

        信息必须齐：试过哪些工具、各用什么参数、连续几轮、最近一次什么状态、能不能重试。
        失败原因本来就是结构化的，不该指望模型转述。
        """
        last = round_items[-1] if round_items else {}
        status = last.get("status", TOOL_STATUS_ERROR)
        if status == TOOL_STATUS_EMPTY:
            hint = "这不是网络故障，换个关键词通常能查到。"
        elif last.get("retryable"):
            hint = "属于临时故障，稍后重试通常能恢复。"
        else:
            hint = "这条路径暂时走不通，可以换个方式问。"
        return f"{cls._stall_fact(round_items, attempts)}。{hint}"

    @staticmethod
    def _is_tool_leak(content: str, response: LLMResponse) -> bool:
        """收尾回复里是否混进了工具调用语法。

        deepseek-flash 的工具调用走特殊 token，一旦上下文里出现 tool_calls 样本，
        模型就可能把调用语法当正文吐出来（形如 <｜｜ invoke name="...">）。
        这种内容不能给用户看，宁可退回结构化文案。
        """
        if response.tool_calls:
            return True
        return "<｜｜" in content or "DSML" in content

    @staticmethod
    async def _execute_tool(name: str, args: dict[str, str]) -> dict:
        """执行单个工具：异常兜底 + 超时兜底 + 耗时记录（handler 为 async，直接 await）。

        返回 status 三态之一：success / empty / error。
        handler 返回 str 时按 success 处理；返回 ToolResult 时按其自带状态，
        这样"没查到"（empty）不会被记成成功或失败。
        """
        start = time.perf_counter()
        retryable = False
        tool = get_tool(name)
        try:
            if tool is None:
                result, status = f"错误：未知工具「{name}」", TOOL_STATUS_ERROR
            else:
                # 工具 handler 是 async 函数，**args 展开参数字典后 await 调用；
                # wait_for 兜住"工具实现卡死"（联网接口无响应等），超时转 error result
                raw = await asyncio.wait_for(
                    tool.handler(**args), timeout=TOOL_TIMEOUT_SECONDS
                )
                if isinstance(raw, ToolResult):
                    result, status, retryable = raw.content, raw.status, raw.retryable
                else:
                    result, status = str(raw), TOOL_STATUS_SUCCESS
        except asyncio.TimeoutError:
            # 超时是暂时性失败：同参数再试一次有意义
            result, status = (
                f"错误：工具执行超时（超过 {TOOL_TIMEOUT_SECONDS:g}s）", TOOL_STATUS_ERROR
            )
            retryable = True
        except TypeError as e:
            # 参数不匹配（缺参/多参/类型错）→ 记 error，不阻断循环；换参数才有意义
            result, status = f"错误：工具参数不匹配：{e}", TOOL_STATUS_ERROR
        except Exception as e:  # noqa: BLE001 - 工具级兜底，不阻断循环
            result, status = f"错误：{type(e).__name__}: {e}", TOOL_STATUS_ERROR
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "tool": name,
            "args": dict(args),
            "result": result,
            "status": status,
            "retryable": retryable,
            "duration_ms": duration_ms,
        }
