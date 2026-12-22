import type { SceneProps } from "./types";

const CALLOUT: Record<string, [string, string]> = {
  tokens: ["请求进入", "T 个 token 一起进来，先算它们的 K/V"],
  prefill: ["prefill", "并行处理整段输入：一次前向，生成全部历史 K/V"],
  cache: ["KV Cache", "每层、每个头都缓存 K 和 V；后面不再重算"],
  decode: ["decode", "每生成一个 token，只追加一列 K/V，再读完整历史"],
  budget: ["显存账单", "缓存随层数 × 头数 × 序列长度线性增长"],
  tradeoff: ["取舍", "缓存换计算：省重算，但吃显存；batch 越大越紧"],
};

export default function MemoryScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.tokens;
  const is = (k: string) => focus === k;
  const budgetFill = is("budget") || is("tradeoff") ? 0.76 : 0.42;
  return (
    <div className={`scene scene--memory is-${focus}`} data-focus={focus}>
      <svg viewBox="0 0 720 540" role="img" aria-label="推理显存示意：token 请求经 prefill 写入 KV Cache，decode 逐步追加，最后受显存预算限制" className="scene-svg">
        <title>KV Cache：prefill、cache、decode 与显存预算</title>
        <defs>
          <marker id="mem-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--muted)" />
          </marker>
          <marker id="mem-arrow-hot" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
        </defs>

        <g className="mem-tokens">
          <text x="44" y="68" className="scene-mono">请求：T 个 token</text>
          {["T₁", "T₂", "T₃", "T₄"].map((t, i) => (
            <g key={t}>
              <rect x={48 + i * 66} y="92" width="54" height="36" rx="6" className="mem-token" />
              <text x={66 + i * 66} y="115" className="scene-mono mem-token-text">{t}</text>
            </g>
          ))}
          <text x="48" y="156" className="scene-muted">历史 token 的 K/V 不必重算</text>
        </g>

        <g className="mem-prefill">
          <line x1="316" y1="110" x2="354" y2="110" className="mem-link" markerEnd="url(#mem-arrow)" />
          <rect x="360" y="82" width="130" height="56" rx="8" className="mem-box mem-box--hot" />
          <text x="377" y="106" className="scene-mono mem-box-title">prefill</text>
          <text x="377" y="124" className="scene-muted">一次前向 · 并行</text>
        </g>

        <g className="mem-decode">
          <rect x="360" y="176" width="130" height="56" rx="8" className="mem-box mem-box--hot" />
          <text x="377" y="200" className="scene-mono mem-box-title">decode</text>
          <text x="377" y="218" className="scene-muted">逐 token · 追加</text>
          <line x1="490" y1="108" x2="490" y2="170" className="mem-link" markerEnd="url(#mem-arrow-hot)" />
          <line x1="490" y1="204" x2="524" y2="204" className="mem-link" markerEnd="url(#mem-arrow-hot)" />
        </g>

        <g className="mem-cache">
          <rect x="528" y="74" width="150" height="270" rx="10" className="mem-cache-panel" />
          <text x="542" y="100" className="scene-mono mem-cache-title">KV Cache</text>
          {[0, 1, 2, 3].map((i) => (
            <g key={i}>
              <rect x="542" y={114 + i * 52} width="34" height="38" rx="4" className="mem-k" />
              <rect x="582" y={114 + i * 52} width="34" height="38" rx="4" className="mem-v" />
              <text x="551" y={138 + i * 52} className="scene-mono mem-kv-label">K{i + 1}</text>
              <text x="591" y={138 + i * 52} className="scene-mono mem-kv-label">V{i + 1}</text>
              {i === 3 && <rect x="538" y={110 + i * 52} width="82" height="46" rx="6" className="mem-new" />}
            </g>
          ))}
          <text x="542" y="330" className="scene-muted">每层 × 每头 × 每 token</text>
        </g>

        <g className="mem-budget">
          <rect x="44" y="366" width="634" height="82" rx="10" className="mem-budget-panel" />
          <text x="60" y="394" className="scene-mono mem-budget-title">显存预算</text>
          <rect x="150" y="380" width="500" height="16" rx="8" className="mem-bar-track" />
          <rect x="150" y="380" width={500 * budgetFill} height="16" rx="8" className="mem-bar-fill" />
          <text x="150" y="430" className="scene-muted">权重 + KV Cache + 激活；KV 随 T 线性增长，decode 时最明显</text>
        </g>

        <g className="mem-tradeoff">
          <rect x="360" y="252" width="130" height="92" rx="8" className="mem-box" />
          <text x="378" y="278" className="scene-mono">省显存</text>
          <text x="378" y="302" className="scene-mono">省带宽</text>
          <text x="378" y="328" className="scene-muted">↔ 吞吐/并发</text>
          <line x1="360" y1="298" x2="338" y2="298" className="mem-link" markerEnd="url(#mem-arrow)" />
        </g>

        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · prefill 写入、decode 追加；数字仅为示意</p>
    </div>
  );
}
