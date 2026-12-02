"""搜索工具（联网）：Bing 网页版 + BeautifulSoup 解析搜索结果，无需 key。

架构说明：
- _fetch() 只负责网络与失败分类；_parse() 是纯函数（HTML → 结果列表），便于离线测试。
- "没搜到"与"没搜成"必须分开：前者返回空列表（run 转 empty 状态），
  后者抛 ToolFetchError（run 转 error 状态，并带 retryable）。
  两者混成同一个 None 会让上层无法判断该换关键词还是该换路。
- 数据源原为 DuckDuckGo HTML 版。实测境内不可直连（ConnectTimeout）；
  挂代理后返回 HTTP 202 + anomaly 挑战页（页面里没有 .result__a），解析恒为空，
  表现为"每次都搜不到"。改用 Bing：境内可直连、无需 key，li.b_algo 结构稳定。
"""
from __future__ import annotations

import httpx
from bs4 import BeautifulSoup

from agent.constants import HTTP_TIMEOUT_SECONDS, SEARCH_MAX_RESULTS

from .base import (
    TOOL_STATUS_EMPTY,
    TOOL_STATUS_ERROR,
    TOOL_STATUS_SUCCESS,
    Tool,
    ToolFetchError,
    ToolResult,
    register,
)

_TIMEOUT_SECONDS = HTTP_TIMEOUT_SECONDS
_MAX_RESULTS = SEARCH_MAX_RESULTS

_SEARCH_URL = "https://cn.bing.com/search"
_HEADERS = {
    # 带完整浏览器指纹：简版 UA 更容易触发反爬
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9",
}


def _parse(html: str) -> list[dict]:
    """从 Bing 结果页解析出 标题/摘要。

    返回空列表 = 页面是正常结果页但没有条目；
    抛 ToolFetchError = 页面根本不是结果页（反爬拦截/结构改版）。
    """
    soup = BeautifulSoup(html, "html.parser")
    results = []
    for li in soup.select("li.b_algo")[:_MAX_RESULTS]:
        link = li.select_one("h2 a")
        if link is None:
            continue
        snippet_el = li.select_one(".b_caption p") or li.select_one("p")
        results.append({
            "title": link.get_text(" ", strip=True),
            "snippet": snippet_el.get_text(" ", strip=True) if snippet_el else "",
        })
    if not results and soup.select_one("#b_results") is None:
        # 没有结果容器，说明拿到的不是搜索结果页（验证页/错误页）
        raise ToolFetchError("返回页不是搜索结果页（可能被反爬拦截）", retryable=False)
    return results


async def _fetch(query: str) -> list[dict]:
    """抓取 Bing 搜索结果。

    返回空列表 = 真的没有匹配条目（合法空答案）；
    抛 ToolFetchError = 这次抓取本身失败了（超时/连接/状态码/非结果页）。
    """
    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT_SECONDS, follow_redirects=True
        ) as client:
            resp = await client.get(
                _SEARCH_URL,
                params={"q": query, "setlang": "zh-CN"},
                headers=_HEADERS,
            )
            resp.raise_for_status()
    except httpx.TimeoutException as e:
        # 超时是暂时的：同样的输入稍后重试有意义
        raise ToolFetchError("请求超时", retryable=True) from e
    except httpx.HTTPStatusError as e:
        # 4xx 多为请求本身不被接受（重试无用），5xx 是服务端抖动（可重试）
        code = e.response.status_code
        raise ToolFetchError(f"服务返回 HTTP {code}", retryable=code >= 500) from e
    except httpx.HTTPError as e:
        # 连接失败/DNS 等传输层问题
        raise ToolFetchError(f"网络请求失败：{type(e).__name__}", retryable=True) from e

    if resp.status_code != 200:
        # 2xx 里也可能不是正常页（如 202 表示"已接收、人机验证中"）
        raise ToolFetchError(
            f"服务返回 HTTP {resp.status_code}（非正常结果页）", retryable=False
        )
    return _parse(resp.text)


async def run(query: str) -> ToolResult:
    # 1) 参数校验：空关键词是调用方的问题，重试同参数不会变好
    if query is None or not str(query).strip():
        return ToolResult("错误：搜索关键词为空", TOOL_STATUS_ERROR, retryable=False)
    text = str(query).strip()

    # 2) 联网搜索：失败与空结果分成两条路
    try:
        results = await _fetch(text)
    except ToolFetchError as e:
        return ToolResult(
            f"错误：联网搜索失败（{e}）" + ("，可稍后重试" if e.retryable else "，请勿重试"),
            TOOL_STATUS_ERROR,
            retryable=e.retryable,
        )

    if not results:
        # 明确的"没有"：文案要告诉模型下一步该换关键词，而不是继续等网络
        return ToolResult(
            f"搜索结果（联网）：没有搜到与「{text}」相关的内容。"
            "这不是网络故障，可以换个关键词或换搜索角度重试。",
            TOOL_STATUS_EMPTY,
        )

    # 3) 组装文本：最多展示前 N 条 标题+摘要
    lines = [f"搜索结果（联网）：「{text}」"]
    for i, r in enumerate(results, 1):
        line = f"{i}. {r['title']}"
        if r["snippet"]:
            line += f" —— {r['snippet']}"
        lines.append(line)
    return ToolResult("\n".join(lines), TOOL_STATUS_SUCCESS)


register(Tool(
    name="search",
    description="联网搜索（数据源 Bing），返回相关网页标题与摘要。",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "搜索关键词，例如 agent、langgraph"},
        },
        "required": ["query"],
    },
    handler=run,
))
