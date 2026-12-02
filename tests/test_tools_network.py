"""联网工具单元测试：解析逻辑 + 三态（success / empty / error）+ 失败分类。

conftest 已把 _fetch 全局 patch 成假数据（离线确定性）；
本文件额外测失败路径时，用 monkeypatch 局部覆盖 _fetch：
  - 返回空列表/空结构 → 空结果
  - 抛 ToolFetchError    → 抓取失败（retryable 区分可重试性）
"""
from __future__ import annotations

import asyncio

import pytest

import agent.tools.search as search_mod
import agent.tools.weather as weather_mod
from agent.tools.base import TOOL_STATUS_EMPTY, TOOL_STATUS_ERROR, TOOL_STATUS_SUCCESS
from agent.tools.base import ToolFetchError


def _w(*args):
    return asyncio.run(weather_mod.run(*args))


def _s(*args):
    return asyncio.run(search_mod.run(*args))


async def _fake_weather_empty(city):
    return {}


async def _fake_search_empty(query):
    return []


async def _raise_timeout(*args):
    raise ToolFetchError("请求超时", retryable=True)


async def _raise_http_4xx(*args):
    raise ToolFetchError("服务返回 HTTP 403", retryable=False)


# ---------- search：Bing 结果页解析 ----------

_BING_HTML = """
<html><body><ol id="b_results">
  <li class="b_algo">
    <h2><a href="https://example.com/a">结果标题一</a></h2>
    <div class="b_caption"><p>摘要一。</p></div>
  </li>
  <li class="b_algo">
    <h2><a href="https://example.com/b">结果标题二</a></h2>
    <div class="b_caption"><p>摘要二。</p></div>
  </li>
</ol></body></html>
"""

_BING_CHALLENGE_HTML = """
<html><body><form id="img-form" action="//duckduckgo.com/anomaly.js"></form></body></html>
"""


def test_search_parse_bing_results():
    """正常结果页能解析出标题与摘要。"""
    results = search_mod._parse(_BING_HTML)
    assert len(results) == 2
    assert results[0]["title"] == "结果标题一"
    assert results[0]["snippet"] == "摘要一。"


def test_search_parse_non_result_page_raises():
    """没有结果容器的页面判为抓取失败，不能当成"没有结果"。"""
    with pytest.raises(ToolFetchError) as exc:
        search_mod._parse(_BING_CHALLENGE_HTML)
    assert exc.value.retryable is False


def test_search_parse_empty_result_page_is_empty():
    """结果页存在但没有条目：合法的空答案。"""
    assert search_mod._parse('<html><body><ol id="b_results"></ol></body></html>') == []


# ---------- weather：正常解析 ----------

def test_weather_run_formats_output():
    """联网返回字段应组装成可读中文文本。"""
    result = _w("北京")
    assert result.status == TOOL_STATUS_SUCCESS
    assert "天气查询（联网）：北京" in result.content
    assert "晴" in result.content
    assert "9℃" in result.content
    assert "湿度 59%" in result.content


def test_weather_run_empty_city():
    result = _w("   ")
    assert result.status == TOOL_STATUS_ERROR
    assert "错误" in result.content
    # 参数问题重试同输入不会变好
    assert result.retryable is False


# ---------- weather：失败与空结构 ----------

def test_weather_fetch_failure_fallback(monkeypatch):
    """抓取失败转 error，不抛异常也不伪造成"暂无数据"。"""
    monkeypatch.setattr(weather_mod, "_fetch", _raise_timeout)
    result = _w("北京")
    assert result.status == TOOL_STATUS_ERROR
    assert "天气查询失败" in result.content
    assert result.retryable is True


def test_weather_missing_current_condition_is_error(monkeypatch):
    """服务返回空结构时必须判失败：不能再拼出"北京 ，?℃"这种假成功。"""
    monkeypatch.setattr(weather_mod, "_fetch", _fake_weather_empty)
    result = _w("北京")
    assert result.status == TOOL_STATUS_ERROR
    assert "?" not in result.content
    assert result.retryable is False


# ---------- search：正常解析 ----------

def test_search_run_returns_results():
    result = _s("agent")
    assert result.status == TOOL_STATUS_SUCCESS
    assert "搜索结果（联网）：「agent」" in result.content
    assert "agent 相关结果一" in result.content
    assert "这是摘要一" in result.content


def test_search_run_empty_query():
    result = _s("  ")
    assert result.status == TOOL_STATUS_ERROR
    assert "错误" in result.content
    assert result.retryable is False


# ---------- search：空结果与失败必须分开 ----------

def test_search_empty_results_is_empty_status(monkeypatch):
    """无匹配是合法的空答案：状态 empty，不记失败。"""
    monkeypatch.setattr(search_mod, "_fetch", _fake_search_empty)
    result = _s("不存在的关键词xyz")
    assert result.status == TOOL_STATUS_EMPTY
    assert "没有搜到" in result.content
    # 文案要明确告知不是网络故障，引导换关键词而不是继续等网络
    assert "不是网络故障" in result.content


def test_search_timeout_is_retryable_error(monkeypatch):
    monkeypatch.setattr(search_mod, "_fetch", _raise_timeout)
    result = _s("agent")
    assert result.status == TOOL_STATUS_ERROR
    assert "联网搜索失败" in result.content
    assert result.retryable is True
    assert "可稍后重试" in result.content


def test_search_http_4xx_is_not_retryable(monkeypatch):
    monkeypatch.setattr(search_mod, "_fetch", _raise_http_4xx)
    result = _s("agent")
    assert result.status == TOOL_STATUS_ERROR
    assert result.retryable is False
    assert "请勿重试" in result.content
