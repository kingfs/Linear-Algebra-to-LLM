import type { SceneProps } from "./types";

const CALLOUT: Record<string, [string, string]> = {
  circle: ["单位圆", "所有长度为 1 的方向组成一个圆"],
  rotate: ["Vᵀ", "先转到输入的正交方向，形状不变"],
  stretch: ["Σ", "沿两根轴拉伸：σ₁ = 2.4，σ₂ = 1"],
  ellipse: ["U", "再转到输出方向：椭圆半轴就是奇异值"],
  rank1: ["截断", "只留 σ₁：平面被压成一条线段"],
  lora: ["LoRA", "ΔW = BA，r ≪ d：把更新限制在低秩子空间"],
};

export default function TransformScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.circle;
  return (
    <div className={`scene scene--transform is-${focus}`} data-focus={focus}>
      <svg viewBox="0 0 720 540" role="img" aria-label="SVD 几何示意：单位圆经过旋转、拉伸、再旋转变成椭圆，截断秩 1 后变成线段" className="scene-svg">
        <title>SVD：旋转—拉伸—旋转，单位圆变成椭圆</title>
        <defs>
          <marker id="tf-arrow-u" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="tf-arrow-v" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
        </defs>

        <g className="scene-grid" aria-hidden="true">
          {[-3, -2, -1, 0, 1, 2, 3].map((i) => (
            <g key={i}>
              <line x1={360 + i * 70} y1="40" x2={360 + i * 70} y2="480" className={i === 0 ? "scene-axis" : "tf-grid-line"} />
              <line x1="150" y1={260 + i * 70} x2="570" y2={260 + i * 70} className={i === 0 ? "scene-axis" : "tf-grid-line"} />
            </g>
          ))}
          <text x="578" y="266" className="scene-mono">x</text>
          <text x="366" y="52" className="scene-mono">y</text>
        </g>

        <g className="tf-circle-wrap">
          <circle cx="360" cy="260" r="70" className="tf-circle" />
          <text x="378" y="184" className="scene-mono">|x| = 1</text>
        </g>

        <g className="tf-v-axes">
          <g transform="rotate(35 360 260)">
            <line x1="360" y1="260" x2="550" y2="260" className="tf-axis-v" markerEnd="url(#tf-arrow-v)" />
            <line x1="360" y1="260" x2="360" y2="70" className="tf-axis-v" markerEnd="url(#tf-arrow-v)" />
            <text x="554" y="256" className="scene-mono scene-label--signal">v₁</text>
            <text x="368" y="66" className="scene-mono scene-label--signal">v₂</text>
          </g>
        </g>

        <g className="tf-stretch">
          <ellipse cx="360" cy="260" rx="168" ry="70" className="tf-ellipse" />
          <line x1="360" y1="260" x2="528" y2="260" className="tf-sigma" />
          <text x="500" y="246" className="scene-mono">σ₁ = 2.4</text>
          <line x1="360" y1="260" x2="360" y2="330" className="tf-sigma" />
          <text x="372" y="344" className="scene-mono">σ₂ = 1</text>
        </g>

        <g className="tf-ellipse-final">
          <g transform="rotate(-20 360 260)">
            <ellipse cx="360" cy="260" rx="168" ry="70" className="tf-ellipse tf-ellipse--final" />
            <line x1="360" y1="260" x2="528" y2="260" className="tf-u-axis" markerEnd="url(#tf-arrow-u)" />
            <line x1="360" y1="260" x2="360" y2="330" className="tf-u-axis" markerEnd="url(#tf-arrow-u)" />
            <text x="510" y="246" className="scene-mono scene-label--accent">σ₁u₁</text>
            <text x="374" y="348" className="scene-mono scene-label--accent">σ₂u₂</text>
          </g>
        </g>

        <g className="tf-rank1">
          <line x1="202" y1="202" x2="518" y2="318" className="tf-rank-line" markerEnd="url(#tf-arrow-u)" />
          <circle cx="202" cy="202" r="5" className="tf-point" />
          <circle cx="518" cy="318" r="5" className="tf-point" />
          <text x="446" y="190" className="scene-mono">只保留 σ₁</text>
        </g>

        <g className="tf-lora">
          <rect x="410" y="64" width="270" height="128" rx="10" className="tf-panel" />
          <text x="426" y="92" className="scene-mono tf-panel-title">LoRA：ΔW = B A</text>
          <text x="426" y="122" className="scene-mono">B : d × r</text>
          <text x="426" y="146" className="scene-mono">A : r × d，r ≪ d</text>
          <text x="426" y="172" className="scene-muted">W&apos; = W + BA</text>
          <rect x="552" y="104" width="112" height="24" rx="4" className="tf-lora-b" />
          <rect x="552" y="136" width="76" height="24" rx="4" className="tf-lora-a" />
          <text x="610" y="121" className="scene-mono tf-lora-label">r 列</text>
        </g>

        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · A = UΣVᵀ 的几何；σ₁ = 2.4，σ₂ = 1</p>
    </div>
  );
}
