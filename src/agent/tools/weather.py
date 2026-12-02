"""天气查询工具（联网）：wttr.in 免费天气 API，无需 key。

架构说明：
- _fetch() 独立成模块级函数，便于测试 monkeypatch（保持离线确定性）；
  真实网络路径在 LLM_BACKEND=deepseek 联调时验证。
- 失败一律抛 ToolFetchError，由 run 转成三态之一；不再把异常压成 None。
  特别地：服务返回的 current_condition 为空结构时判 error 而不是"全是 ? 的成功"，
  否则界面会显示一张看似正常、实际没有数据的卡片。
"""
from __future__ import annotations

import httpx

from agent.constants import HTTP_TIMEOUT_SECONDS

from .base import (
    TOOL_STATUS_ERROR,
    TOOL_STATUS_SUCCESS,
    Tool,
    ToolFetchError,
    ToolResult,
    register,
)

_TIMEOUT_SECONDS = HTTP_TIMEOUT_SECONDS


async def _fetch(city: str) -> dict:
    """请求 wttr.in 并取出当前天气字段。

    返回 dict（可能是空 dict，表示结构里没有 current_condition，由 run 判空）；
    抛 ToolFetchError = 这次请求本身失败（超时/状态码/JSON 解析/结构类型不符）。
    """
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
            resp = await client.get(f"https://wttr.in/{city}?format=j1")
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as e:
        raise ToolFetchError("请求超时", retryable=True) from e
    except httpx.HTTPStatusError as e:
        code = e.response.status_code
        raise ToolFetchError(f"服务返回 HTTP {code}", retryable=code >= 500) from e
    except httpx.HTTPError as e:
        raise ToolFetchError(f"网络请求失败：{type(e).__name__}", retryable=True) from e
    except ValueError as e:
        # 返回体不是合法 JSON：服务形态变了或返回了错误页，重试通常无用
        raise ToolFetchError("返回内容不是合法 JSON", retryable=False) from e

    if not isinstance(data, dict):
        raise ToolFetchError("返回结构不是 JSON 对象", retryable=False)
    cond = (data.get("current_condition") or [None])[0]
    return cond or {}


async def run(city: str) -> ToolResult:
    # 1) 参数校验：空城市是调用方的问题，重试同参数不会变好
    if city is None or not str(city).strip():
        return ToolResult("错误：请指定要查询的城市", TOOL_STATUS_ERROR, retryable=False)
    name = str(city).strip()

    # 2) 联网查询当前天气：失败直接落 error，不再伪造成"暂无数据"
    try:
        cond = await _fetch(name)
    except ToolFetchError as e:
        return ToolResult(
            f"错误：天气查询失败（{e}）" + ("，可稍后重试" if e.retryable else "，请勿重试"),
            TOOL_STATUS_ERROR,
            retryable=e.retryable,
        )

    if not cond:
        # 结构里没有当前天气：不能当成功往下走，否则会拼出"北京 ，?℃"这种假数据
        return ToolResult(
            "错误：天气服务返回结构异常（缺少 current_condition，"
            "城市名可能不存在，或服务结构已变）",
            TOOL_STATUS_ERROR,
            retryable=False,
        )

    # 3) 组装可读文本：优先中文描述（lang_zh），缺失时退回英文描述
    desc = ""
    lang_zh = cond.get("lang_zh") or []
    if lang_zh:
        desc = lang_zh[0].get("value", "")
    if not desc:
        desc = (cond.get("weatherDesc") or [{}])[0].get("value", "")
    temp = cond.get("temp_C", "?")
    humidity = cond.get("humidity", "?")
    winddir = cond.get("winddir16Point", "?")
    windspeed = cond.get("windspeedKmph", "?")
    return ToolResult(
        f"天气查询（联网）：{name} {desc}，{temp}℃，"
        f"湿度 {humidity}%，{winddir}风 {windspeed} km/h",
        TOOL_STATUS_SUCCESS,
    )


register(Tool(
    name="weather",
    description="查询城市实时天气（联网，数据源 wttr.in）。",
    parameters={
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "城市名，例如 北京、上海、赣州"},
        },
        "required": ["city"],
    },
    handler=run,
))
