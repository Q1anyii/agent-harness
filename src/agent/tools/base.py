"""工具注册表与统一接口。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

# 工具结果的三种状态：
#   success → 工具确实给出了答案
#   empty   → 工具正常跑完了，但答案就是"没有"（合法的空结果，不是故障）
#   error   → 工具没跑成（网络失败、参数不匹配、超时等）
# empty 与 error 必须分开：前者让调用方换输入再试，后者让调用方换路径或放弃。
TOOL_STATUS_SUCCESS = "success"
TOOL_STATUS_EMPTY = "empty"
TOOL_STATUS_ERROR = "error"


@dataclass(frozen=True)
class ToolResult:
    """工具的结构化返回值。

    历史实现里 handler 只能返回 str，"没查到"和"没查成"被迫挤进同一句文案，
    上层无从区分（只能靠字符串前缀猜）。返回 ToolResult 可显式表达状态。

    handler 仍允许返回纯 str（等价于 status=success），
    因此已有工具无需改动即可继续工作。
    """

    content: str
    status: str = TOOL_STATUS_SUCCESS
    retryable: bool = False


class ToolFetchError(Exception):
    """联网工具抓取失败。

    retryable 表示"同样的输入再试一次有没有可能成功"：
      超时/连接失败 → True；4xx/解析失败 → False。
    工具层不自己重试，只把判断结果交给上层。
    """

    def __init__(self, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class Tool:
    """一个可被 Agent 调用的工具。

    parameters 使用 JSON Schema 描述入参，供路由/前端/契约使用。
    handler 返回 str 时按 success 处理；需要区分空结果与失败时返回 ToolResult。
    """

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Awaitable[str | ToolResult]]


TOOL_REGISTRY: dict[str, Tool] = {}


def register(tool: Tool) -> None:
    if tool.name in TOOL_REGISTRY:
        raise ValueError(f"工具名重复注册: {tool.name}")
    TOOL_REGISTRY[tool.name] = tool


def get_tool(name: str) -> Tool | None:
    return TOOL_REGISTRY.get(name)


def get_all_tools() -> list[Tool]:
    return list(TOOL_REGISTRY.values())
