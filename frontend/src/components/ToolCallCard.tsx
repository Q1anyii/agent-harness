import type { ToolCallBlock } from '../types'

// 状态 → 展示文案。三态：成功 / 无结果（合法的空答案）/ 失败
const STATUS_TEXT: Record<string, string> = {
  success: '成功',
  empty: '无结果',
  error: '失败',
}

// ② 工具调用子组件：AI 消息块内的一个工具卡片（名称/参数/结果/耗时/状态）
export default function ToolCallCard({ call }: { call: ToolCallBlock }) {
  const status = call.status ?? ''
  // 只给非成功态加配色类，成功态保持原样式
  const tone = status === 'error' || status === 'empty' ? status : ''
  return (
    <div className={`tool-card ${tone ? `tool-card-${tone}` : ''}`}>
      <div className="tool-card-head">
        <span className="tool-card-name">🔧 {call.name}</span>
        {call.duration_ms !== undefined && (
          <span className="tool-card-duration">{call.duration_ms} ms</span>
        )}
        {status && (
          <span className={`tool-card-status tool-card-status-${status}`}>
            {STATUS_TEXT[status] ?? status}
          </span>
        )}
      </div>
      <div className="tool-card-body">
        <div className="tool-card-args">参数：{JSON.stringify(call.args)}</div>
        {call.result !== undefined && (
          <div className="tool-card-result">结果：{call.result}</div>
        )}
      </div>
    </div>
  )
}
