import type { SceneProps } from "./types";

const CALLOUT: Record<string, [string, string]> = {
  points: ["原始数据点", "每个点是一个样本；先看这团云的形状"],
  center: ["中心化", "减去均值，把原点搬到数据中心"],
  covariance: ["协方差矩阵", "椭圆的粗细与朝向，由协方差矩阵决定"],
  axes: ["主成分方向", "对准特征向量；λ₁ ≥ λ₂ 是对应的方差"],
  transform: ["换到主成分坐标", "旋转坐标轴，让方差方向对齐坐标轴"],
  result: ["只保留主要方向", "丢掉小特征值方向 → 降到 1 维，同时尽量保留方差"],
};

type Pt = [number, number];
const RAW: Pt[] = [
  [-152, -18], [-126, 30], [-98, -46], [-82, 24], [-62, -14], [-42, 42],
  [-28, -34], [-10, 6], [6, -24], [22, 14], [42, -6], [58, 36],
  [78, -28], [94, 10], [112, 44], [128, -16], [144, 22], [162, -4],
  [-132, 58], [-70, 72], [-18, -64], [32, 62], [104, -52], [152, 48],
];
const ANGLE = (-22 * Math.PI) / 180;
const COS = Math.cos(ANGLE);
const SIN = Math.sin(ANGLE);
const CX = 360;
const CY = 250;
const rotated: Pt[] = RAW.map(([x, y]) => [x * COS - y * SIN, x * SIN + y * COS]);
const onLine: Pt[] = rotated.map(([x]) => [x, 0]);
const whitened: Pt[] = rotated.map(([x, y]) => [x / 1.9, y * 1.5]);

export default function DistributionScene({ focus, copy, config }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.points;
  const mode = config?.mode === "whitening" ? "whitening" : config?.mode === "gaussian" ? "gaussian" : "pca";
  return (
    <div className={`scene scene--distribution dist-mode-${mode} is-${focus}`} data-focus={focus}>
      <svg viewBox="0 0 720 540" role="img" aria-label="数据分布示意：原始点云、中心化、协方差椭圆、主成分轴、旋转与降维" className="scene-svg">
        <title>数据分布：中心化、协方差、主成分与白化</title>
        <defs>
          <marker id="dist-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="dist-arrow-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
        </defs>

        <g className="scene-grid" aria-hidden="true">
          <line x1="60" y1={CY} x2="660" y2={CY} className="scene-axis" />
          <line x1={CX} y1="60" x2={CX} y2="440" className="scene-axis" />
          <text x="648" y={CY - 8} className="scene-mono">x₁</text>
          <text x={CX + 10} y="72" className="scene-mono">x₂</text>
        </g>

        <g className="dist-origin">
          {rotated.map(([x, y], i) => (
            <g key={i}>
              <circle cx={CX + x} cy={CY + y} r="4.5" className="dist-point" />
            </g>
          ))}
          <circle cx={CX} cy={CY} r="6" className="dist-mean" />
          <text x="376" y="238" className="scene-mono">μ</text>
        </g>

        <g className="dist-center">
          {rotated.slice(0, 10).map(([x, y], i) => (
            <line key={i} x1={CX} y1={CY} x2={CX + x} y2={CY + y} className="dist-spoke" />
          ))}
          <circle cx={CX} cy={CY} r="17" className="dist-center-ring" />
        </g>

        <g className="dist-covariance">
          <g transform={`rotate(-22 ${CX} ${CY})`}>
            <ellipse cx={CX} cy={CY} rx="190" ry="74" className="dist-ellipse" />
          </g>
          <text x="540" y="128" className="scene-mono">Σ</text>
        </g>

        <g className="dist-axes">
          <g transform={`rotate(-22 ${CX} ${CY})`}>
            <line x1={CX} y1={CY} x2={CX + 206} y2={CY} className="dist-axis1" markerEnd="url(#dist-arrow)" />
            <line x1={CX} y1={CY} x2={CX} y2={CY - 136} className="dist-axis2" markerEnd="url(#dist-arrow-s)" />
            <text x={CX + 168} y={CY - 12} className="scene-mono opt-hot">PC1 · λ₁ 大</text>
            <text x={CX + 10} y={CY - 142} className="scene-mono">PC2 · λ₂ 小</text>
          </g>
        </g>

        <g className="dist-transform">
          <g transform={`rotate(-22 ${CX} ${CY})`}>
            <line x1={CX - 230} y1={CY} x2={CX + 230} y2={CY} className="dist-rotated-axis" />
            <line x1={CX} y1={CY - 150} x2={CX} y2={CY + 150} className="dist-rotated-axis" />
          </g>
          {rotated.map(([x, y], i) => (
            <circle key={i} cx={CX + x} cy={CY + y} r="4" className="dist-point dist-point--rot" />
          ))}
          <text x="64" y="76" className="scene-mono">旋转到主成分坐标</text>
        </g>

        <g className="dist-result dist-result--pca">
          <line x1={CX - 230} y1={CY} x2={CX + 230} y2={CY} className="dist-result-line" />
          {onLine.map(([x], i) => (
            <circle key={i} cx={CX + x} cy={CY} r="4" className="dist-point dist-point--proj" />
          ))}
          <text x="430" y="430" className="scene-muted">丢掉 PC2：压到一条线，损失小方差</text>
        </g>

        <g className="dist-result dist-result--whiten">
          <circle cx={CX} cy={CY} r="86" className="dist-whiten-circle" />
          <g transform={`rotate(-22 ${CX} ${CY})`}>
            {whitened.map(([x, y], i) => (
              <circle key={i} cx={CX + x} cy={CY + y} r="4" className="dist-point dist-point--proj" />
            ))}
          </g>
          <text x="400" y="430" className="scene-muted">除以 √λ：各方向方差拉平 → 单位各向同性</text>
        </g>

        <g className="dist-result dist-result--gaussian">
          <g transform={`rotate(-22 ${CX} ${CY})`}>
            {[0.42, 0.7, 1].map((scale) => (
              <ellipse key={scale} cx={CX} cy={CY} rx={190 * scale} ry={74 * scale} className="dist-gauss-ring" />
            ))}
          </g>
          <text x="388" y="432" className="scene-muted">等高线：Σ 决定椭圆形状，均值决定中心</text>
        </g>

        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 协方差椭圆与主成分；点云为示意数据</p>
    </div>
  );
}
