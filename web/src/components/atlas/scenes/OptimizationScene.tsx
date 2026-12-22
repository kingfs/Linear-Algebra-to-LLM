import type { SceneProps } from "./types";

const CALLOUT: Record<string, [string, string]> = {
  landscape: ["损失地形", "点在山谷里：不是一步就能到最低点"],
  gradient: ["梯度", "负梯度指向最陡下降方向，与等高线垂直"],
  step: ["一步", "沿负梯度走一步，损失下降；步子大小由学习率决定"],
  "step-size": ["步长", "太小走不动，太大来回震荡——学习率在两者之间"],
  curvature: ["曲率", "二阶信息描述山谷在横向与纵向上的弯曲差异"],
  stability: ["稳定性", "条件数 κ 放大误差；病态山谷会拖慢迭代"],
};

export default function OptimizationScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.landscape;
  return (
    <div className={`scene scene--optimization is-${focus}`} data-focus={focus}>
      <svg viewBox="0 0 720 540" role="img" aria-label="优化地形示意：等高线、梯度、一步、步长、曲率与条件数" className="scene-svg">
        <title>优化地形：梯度、步长、曲率与稳定性</title>
        <defs>
          <marker id="opt-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="opt-arrow-u" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
        </defs>

        <g className="scene-grid" aria-hidden="true">
          <text x="44" y="48" className="scene-mono">min f(x)</text>
          <text x="560" y="48" className="scene-mono">等高线 f = 常数</text>
        </g>

        {/* 细长山谷的等高线 */}
        <g className="opt-landscape">
          <g transform="rotate(-24 390 255)">
            <ellipse cx="390" cy="255" rx="262" ry="148" className="opt-contour" />
            <ellipse cx="390" cy="255" rx="198" ry="108" className="opt-contour" />
            <ellipse cx="390" cy="255" rx="130" ry="68" className="opt-contour" />
            <ellipse cx="390" cy="255" rx="64" ry="30" className="opt-contour opt-contour--min" />
            <line x1="128" y1="255" x2="652" y2="255" className="opt-valley" />
          </g>
          <circle cx="390" cy="255" r="6" className="opt-min" />
          <text x="402" y="246" className="scene-mono">x*</text>
        </g>

        {/* 起点 + 梯度 */}
        <g className="opt-start">
          <circle cx="170" cy="140" r="7" className="opt-point" />
          <text x="132" y="124" className="scene-mono">x₀</text>
        </g>
        <g className="opt-gradient">
          <line x1="170" y1="140" x2="268" y2="206" className="opt-gradient-arrow" markerEnd="url(#opt-arrow)" />
          <line x1="170" y1="140" x2="98" y2="212" className="opt-tangent" />
          <text x="256" y="194" className="scene-mono opt-hot">−∇f(x₀)</text>
          <text x="76" y="234" className="scene-muted">切线</text>
        </g>

        {/* 一步 */}
        <g className="opt-step">
          <line x1="170" y1="140" x2="260" y2="330" className="opt-step-arrow" markerEnd="url(#opt-arrow)" />
          <circle cx="260" cy="330" r="7" className="opt-point opt-point--u" />
          <text x="270" y="346" className="scene-mono">x₁</text>
          <text x="50" y="330" className="scene-muted">沿负梯度走一步</text>
        </g>

        {/* 步长对比 */}
        <g className="opt-step-size">
          <path d="M170 140 L185 178 L199 160 L212 190 L224 174 L236 200" className="opt-path-small" />
          <path d="M170 140 L345 70 L150 300 L420 120 L190 360" className="opt-path-large" />
          <text x="60" y="70" className="scene-mono opt-good">η 小：慢</text>
          <text x="330" y="62" className="scene-mono opt-hot">η 大：震荡</text>
        </g>

        {/* 曲率 / 牛顿方向 */}
        <g className="opt-curvature">
          <g transform="rotate(-24 390 255)">
            <ellipse cx="390" cy="255" rx="130" ry="68" className="opt-hessian" />
            <line x1="260" y1="255" x2="520" y2="255" className="opt-axis" markerEnd="url(#opt-arrow-u)" />
            <line x1="390" y1="187" x2="390" y2="323" className="opt-axis" markerEnd="url(#opt-arrow-u)" />
          </g>
          <text x="520" y="178" className="scene-mono">λmax</text>
          <text x="404" y="330" className="scene-mono">λmin</text>
          <line x1="260" y1="330" x2="382" y2="266" className="opt-newton" markerEnd="url(#opt-arrow-u)" />
          <text x="286" y="354" className="scene-mono opt-good">牛顿步</text>
        </g>

        {/* 稳定性 / 条件数 */}
        <g className="opt-stability">
          <rect x="430" y="330" width="230" height="92" rx="10" className="opt-panel" />
          <text x="446" y="356" className="scene-mono opt-panel-title">κ = λmax / λmin</text>
          <rect x="446" y="374" width="196" height="10" rx="5" className="opt-bar-track" />
          <rect x="446" y="374" width="158" height="10" rx="5" className="opt-bar-fill" />
          <text x="446" y="406" className="scene-muted">κ 越大，山谷越细长，迭代越慢</text>
        </g>

        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 细长山谷中的梯度下降与条件数</p>
    </div>
  );
}
