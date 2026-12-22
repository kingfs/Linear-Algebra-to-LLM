import type { SceneProps } from "./types";

const CALLOUT: Record<string, [string, string]> = {
  pair: ["两个向量", "长度和方向都在，但排序只需要一个数"],
  shadow: ["投影", "u·v = |v| ×（u 在 v 上的影子）"],
  sign: ["符号", "θ > 90°：影子反向，点积为负"],
  scale: ["缩放", "u 拉长 2 倍，点积也变 2 倍"],
  cosine: ["余弦", "长度归一后，点积只剩 cos θ"],
  attention: ["Attention", "q·k_j 是一排匹配分，再除以 √d_k"],
};

export default function VectorScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.pair;
  const is = (k: string) => focus === k;
  return (
    <div className={`scene scene--vectors is-${focus}`} data-focus={focus}>
      <svg viewBox="0 0 720 540" role="img" aria-label="点积的几何示意：两个向量、投影、符号、缩放、余弦与 Attention 分数" className="scene-svg">
        <title>点积：投影、符号、缩放、余弦与 Attention 分数</title>
        <defs>
          <marker id="vec-arrow-u" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="vec-arrow-v" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink)" />
          </marker>
          <marker id="vec-arrow-sig" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="vec-arrow-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--muted)" />
          </marker>
        </defs>

        <g className="scene-grid" aria-hidden="true">
          <line x1="50" y1="390" x2="690" y2="390" className="scene-axis" />
          <line x1="200" y1="60" x2="200" y2="450" className="scene-axis" />
          <text x="52" y="378" className="scene-mono">x</text>
          <text x="212" y="78" className="scene-mono">y</text>
          <text x="186" y="414" className="scene-mono">O</text>
        </g>

        {/* 两个主角向量：始终保留，便于追踪每一步只变了什么 */}
        <g className="vec-vectors">
          <line x1="200" y1="390" x2="320" y2="210" className="vec-arrow vec-u" markerEnd="url(#vec-arrow-u)" />
          <line x1="200" y1="390" x2="520" y2="190" className="vec-arrow vec-v" markerEnd="url(#vec-arrow-v)" />
          <text x="325" y="200" className="scene-label scene-label--accent">u</text>
          <text x="530" y="184" className="scene-label">v</text>
          <path d="M 239 366 A 46 46 0 0 1 226 352" className="vec-angle" />
          <text x="238" y="348" className="scene-mono">θ</text>
        </g>

        {/* 投影 */}
        <g className="vec-shadow" aria-hidden={!is("shadow")}>
          <line x1="320" y1="210" x2="365" y2="287" className="vec-drop" />
          <line x1="200" y1="390" x2="365" y2="287" className="vec-proj" markerEnd="url(#vec-arrow-sig)" />
          <rect x="300" y="238" width="72" height="28" rx="6" className="vec-tag-bg" />
          <text x="312" y="257" className="scene-mono vec-tag-text">|u|cosθ</text>
          <circle cx="365" cy="287" r="5" className="vec-point" />
        </g>

        {/* 反方向向量 */}
        <g className="vec-neg" aria-hidden={!is("sign")}>
          <line x1="200" y1="390" x2="80" y2="230" className="vec-arrow vec-u2" markerEnd="url(#vec-arrow-sig)" />
          <text x="58" y="222" className="scene-label scene-label--signal">u′</text>
          <path d="M 249 354 A 60 60 0 0 0 143 316" className="vec-angle vec-angle--neg" />
          <text x="88" y="340" className="scene-mono vec-tag-text">θ &gt; 90°</text>
          <text x="48" y="462" className="scene-mono">u′·v &lt; 0</text>
        </g>

        {/* 缩放 */}
        <g className="vec-scale" aria-hidden={!is("scale")}>
          <line x1="200" y1="390" x2="440" y2="30" className="vec-arrow vec-u-scaled" markerEnd="url(#vec-arrow-sig)" />
          <text x="447" y="44" className="scene-label scene-label--signal">2u</text>
          <text x="286" y="256" className="scene-mono vec-tag-text">× 2</text>
          <text x="470" y="380" className="scene-mono">u·v → 2(u·v)</text>
        </g>

        {/* 归一化 */}
        <g className="vec-unit" aria-hidden={!is("cosine")}>
          <circle cx="200" cy="390" r="150" className="vec-circle" />
          <line x1="200" y1="390" x2="283" y2="265" className="vec-arrow vec-u-norm" markerEnd="url(#vec-arrow-u)" />
          <line x1="200" y1="390" x2="327" y2="311" className="vec-arrow vec-v-norm" markerEnd="url(#vec-arrow-v)" />
          <text x="288" y="256" className="scene-mono">u/|u|</text>
          <text x="334" y="312" className="scene-mono">v/|v|</text>
          <text x="346" y="414" className="scene-mono">dot = cos θ</text>
        </g>

        {/* Attention 面板 */}
        <g className="vec-attn" aria-hidden={!is("attention")}>
          <rect x="390" y="316" width="290" height="128" rx="10" className="vec-panel" />
          <text x="406" y="340" className="scene-mono vec-panel-title">score = q · k_j</text>
          {[
            ["k₁", 0.22, 54],
            ["k₂", 0.78, 186],
            ["k₃", 0.46, 110],
            ["k₄", 0.12, 30],
          ].map(([label, , w], i) => (
            <g key={String(label)}>
              <text x="406" y={364 + i * 20} className="scene-mono vec-bar-label">{label}</text>
              <rect x="438" y={354 + i * 20} width="206" height="9" rx="4" className="vec-bar-track" />
              <rect x="438" y={354 + i * 20} width={Number(w)} height="9" rx="4" className={i === 1 ? "vec-bar-fill vec-bar-fill--hot" : "vec-bar-fill"} />
            </g>
          ))}
          <text x="566" y="428" className="scene-mono vec-panel-note">/ √d_k</text>
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 点积的几何直觉与 Attention 打分</p>
    </div>
  );
}
