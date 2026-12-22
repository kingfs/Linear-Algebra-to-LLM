import type { SceneProps } from "./types";
import "./NormScene.css";

const FOCI = ["vector", "measure", "center", "scale", "compare", "result"] as const;

const FOCUS_LABEL: Record<string, string> = {
  vector: "原始向量",
  measure: "测范数",
  center: "中心化",
  scale: "缩放",
  compare: "换把尺子",
  result: "结果",
};

const CALLOUT: Record<string, [string, string]> = {
  vector: ["原始向量", "x = (2, 4, 4, 2)：先看四个分量"],
  measure: ["测范数", "‖x‖₂ = √(2²+4²+4²+2²) = √40 ≈ 6.32"],
  center: ["中心化", "减均值 μ = 3 → (−1, 1, 1, −1)"],
  scale: ["缩放", "乘 2 长度翻倍；除 ‖x‖₂ 长度归一"],
  compare: ["换把尺子", "L1=12、L2≈6.32、L∞=4；LN vs RMSN"],
  result: ["结果", "LN 零均值；RMSN 保留均值 ≈ 0.95"],
};

/* x = (2, 4, 4, 2)：L1 = 12、L2 = √40 ≈ 6.32、L∞ = 4；μ = 3、σ = 1。
   柱状图基线 y=330，26 px / 单位；均值线 y=252。 */
const VALUES = [2, 4, 4, 2];
const SUB = ["x₁", "x₂", "x₃", "x₄"];
const CENTERED = [-1, 1, 1, -1];
const DOUBLE = [4, 8, 8, 4];
const RMSN = [0.63, 1.26, 1.26, 0.63];
const X_CENTERS = [132, 208, 284, 360];
const BAR_W = 52;
const BASE_Y = 330;
const MEAN_Y = 252;
const SCALE = 26;
const barX = (i: number) => X_CENTERS[i] - BAR_W / 2;
const barTop = (v: number) => BASE_Y - v * SCALE;

export default function NormScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.vector;
  const is = (k: string) => focus === k;
  const activeIndex = (FOCI as readonly string[]).indexOf(focus);
  const stepNo = activeIndex >= 0 ? activeIndex + 1 : 1;

  return (
    <div className={`scene scene--norm is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="向量范数与归一化示意：x=(2,4,4,2) 的柱状图、L1/L2/L∞ 三种尺子、减均值中心化与距离平移不变、缩放齐次性、LN 与 RMSN 的对比输出"
        className="scene-svg"
      >
        <title>范数、距离与 LayerNorm / RMSNorm：同一向量的不同长度与归一化</title>
        <defs>
          <marker id="norm-arrow-sig" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
        </defs>

        {/* 顶部标题 */}
        <text x="44" y="34" className="norm-head">向量范数 · 长度、距离与归一化</text>
        <text x="678" y="34" textAnchor="end" className="norm-step">
          STEP {String(stepNo).padStart(2, "0")} / 06 · {FOCUS_LABEL[focus] || focus}
        </text>

        {/* ---------- 左侧：向量柱状图 ---------- */}
        <rect x="40" y="64" width="400" height="372" rx="12" className="norm-card" />
        <text x="60" y="92" className="norm-chart-title">x = (2, 4, 4, 2)</text>
        <text x="420" y="92" textAnchor="end" className="norm-chart-sub">4 维特征向量</text>

        <g className="norm-grid" aria-hidden="true">
          {[2, 4, 6].map((v) => (
            <line key={v} x1="84" y1={BASE_Y - v * SCALE} x2="414" y2={BASE_Y - v * SCALE} className="norm-gridline" />
          ))}
          {[2, 4, 6].map((v) => (
            <text key={v} x="76" y={BASE_Y - v * SCALE + 3} textAnchor="end" className="norm-tick">{v}</text>
          ))}
          <text x="76" y={BASE_Y + 3} textAnchor="end" className="norm-tick">0</text>
          <line x1="84" y1={BASE_Y} x2="414" y2={BASE_Y} className="norm-axis" />
        </g>

        {/* 原始向量柱 */}
        <g className="norm-bars">
          {VALUES.map((v, i) => (
            <rect key={i} x={barX(i)} y={barTop(v)} width={BAR_W} height={v * SCALE} rx="4" className="norm-bar" />
          ))}
        </g>
        <g className="norm-bar-labels">
          {VALUES.map((v, i) => (
            <text key={i} x={X_CENTERS[i]} y={barTop(v) - 8} textAnchor="middle" className="norm-bar-value">{v}</text>
          ))}
        </g>
        {SUB.map((label, i) => (
          <text key={label} x={X_CENTERS[i]} y="352" textAnchor="middle" className="norm-comp-label">{label}</text>
        ))}

        {/* 1 拍：原始向量，标出四个分量 */}
        <g className="norm-layer norm-layer--vector" aria-hidden={!is("vector")}>
          <path d="M 106 366 L 106 376 L 386 376 L 386 366" className="norm-brace" />
          <text x="246" y="400" textAnchor="middle" className="norm-note norm-note--hot">
            4 个分量 → 一个向量（还没量长度）
          </text>
        </g>

        {/* 2 拍：测范数，用尺子量出 L2 长度 */}
        <g className="norm-layer norm-layer--measure" aria-hidden={!is("measure")}>
          <text x="100" y="384" className="norm-note norm-note--hot">尺子：‖x‖₂ = √40 ≈ 6.32</text>
          <rect x="100" y="394" width="240" height="10" rx="5" className="norm-gauge-track" />
          <rect x="100" y="394" width="152" height="10" rx="5" className="norm-gauge-fill" />
          {[0, 2, 4, 6, 8, 10].map((u) => (
            <g key={u}>
              <line x1={100 + u * 24} y1="392" x2={100 + u * 24} y2="406" className="norm-gauge-tick" />
              <text x={100 + u * 24} y="420" textAnchor="middle" className="norm-tick">{u}</text>
            </g>
          ))}
        </g>

        {/* 3 拍：中心化，把柱子搬到均值线上 */}
        <g className="norm-layer norm-layer--center" aria-hidden={!is("center")}>
          <line x1="84" y1={MEAN_Y} x2="414" y2={MEAN_Y} className="norm-mean-line" />
          <text x="410" y={MEAN_Y - 8} textAnchor="end" className="norm-note norm-note--hot">μ = 3 → 0</text>
          {CENTERED.map((v, i) => {
            const top = v > 0 ? MEAN_Y - v * SCALE : MEAN_Y;
            return (
              <g key={i}>
                <rect x={barX(i)} y={top} width={BAR_W} height={Math.abs(v) * SCALE} rx="4" className="norm-center-bar" />
                <text
                  x={X_CENTERS[i]}
                  y={v > 0 ? top - 8 : top + Math.abs(v) * SCALE + 12}
                  textAnchor="middle"
                  className="norm-center-value"
                >
                  {v < 0 ? `−${Math.abs(v)}` : v}
                </text>
              </g>
            );
          })}
          <text x="100" y="410" className="norm-note norm-note--hot">x − μ1 = (−1, 1, 1, −1)，均值归 0</text>
        </g>

        {/* 4 拍：缩放，2x 的轮廓与长度 */}
        <g className="norm-layer norm-layer--scale" aria-hidden={!is("scale")}>
          {DOUBLE.map((v, i) => (
            <g key={i}>
              <rect x={barX(i)} y={barTop(v)} width={BAR_W} height={v * SCALE} rx="4" className="norm-double-bar" />
              <text x={X_CENTERS[i]} y={barTop(v) - 8} textAnchor="middle" className="norm-double-value">{v}</text>
            </g>
          ))}
          <text x="410" y="128" textAnchor="end" className="norm-note norm-note--hot">2x = (4, 8, 8, 4)</text>
          <text x="100" y="408" className="norm-note norm-note--hot">‖2x‖₂ = 2‖x‖₂ = 2√40 ≈ 12.65</text>
        </g>

        {/* 5 拍：L1 / L2 / L∞ 的单位球 */}
        <g className="norm-layer norm-layer--compare" aria-hidden={!is("compare")}>
          <text x="66" y="366" className="norm-note">单位球（半径 1）</text>
          <circle cx="126" cy="390" r="18" className="norm-ball norm-ball--l2" />
          <path d="M 222 372 L 240 390 L 222 408 L 204 390 Z" className="norm-ball norm-ball--l1" />
          <rect x="300" y="372" width="36" height="36" rx="2" className="norm-ball norm-ball--linf" />
          <text x="126" y="426" textAnchor="middle" className="norm-ball-label">L2 圆</text>
          <text x="222" y="426" textAnchor="middle" className="norm-ball-label">L1 菱形</text>
          <text x="318" y="426" textAnchor="middle" className="norm-ball-label">L∞ 方</text>
          <text x="360" y="392" className="norm-note">同一向量</text>
          <text x="360" y="408" className="norm-note">三种长度</text>
        </g>

        {/* 6 拍：LN 输出（中心化后的柱子）+ 结果摘要 */}
        <g className="norm-layer norm-layer--result" aria-hidden={!is("result")}>
          <line x1="84" y1={MEAN_Y} x2="414" y2={MEAN_Y} className="norm-mean-line" />
          <text x="410" y={MEAN_Y - 8} textAnchor="end" className="norm-note norm-note--hot">LN 输出 = 0 线</text>
          {CENTERED.map((v, i) => {
            const top = v > 0 ? MEAN_Y - v * SCALE : MEAN_Y;
            return (
              <g key={i}>
                <rect x={barX(i)} y={top} width={BAR_W} height={Math.abs(v) * SCALE} rx="4" className="norm-center-bar" />
                <text
                  x={X_CENTERS[i]}
                  y={v > 0 ? top - 8 : top + Math.abs(v) * SCALE + 12}
                  textAnchor="middle"
                  className="norm-center-value"
                >
                  {v < 0 ? `−${Math.abs(v)}` : v}
                </text>
              </g>
            );
          })}
          <text x="100" y="402" className="norm-note norm-note--hot">LN = 中心化再除 σ → 均值 0 · 方差 1</text>
          <text x="100" y="422" className="norm-note">RMSN 不移动中心，只把尺度归一</text>
        </g>

        {/* ---------- 右侧：读数面板（每拍切换） ---------- */}
        <rect x="456" y="64" width="228" height="372" rx="12" className="norm-card norm-card--panel" />

        {/* 面板：原始向量 */}
        <g className="norm-panel-group norm-panel-group--vector" aria-hidden={!is("vector")}>
          <text x="472" y="94" className="norm-panel-title">原始向量</text>
          <text x="472" y="113" className="norm-panel-sub">4 个特征，一个 token</text>
          <line x1="472" y1="126" x2="668" y2="126" className="norm-divider" />
          <text x="472" y="152" className="norm-panel-mono norm-panel-mono--hot">x = (2, 4, 4, 2)</text>
          {VALUES.map((v, i) => (
            <g key={i}>
              <rect x={472 + i * 48} y="168" width="40" height="34" rx="6" className="norm-chip" />
              <text x={492 + i * 48} y="190" textAnchor="middle" className="norm-chip-text">{v}</text>
              <text x={492 + i * 48} y="218" textAnchor="middle" className="norm-panel-small">{SUB[i]}</text>
            </g>
          ))}
          <line x1="472" y1="236" x2="668" y2="236" className="norm-divider" />
          <text x="472" y="262" className="norm-panel-text">维度 n = 4</text>
          <text x="472" y="286" className="norm-panel-text">均值 μ = (2+4+4+2)/4 = 3</text>
          <text x="472" y="310" className="norm-panel-text">Σxᵢ² = 4+16+16+4 = 40</text>
          <text x="472" y="334" className="norm-panel-text">L2 长度 = √40 ≈ 6.32</text>
          <line x1="472" y1="352" x2="668" y2="352" className="norm-divider" />
          <text x="472" y="378" className="norm-panel-note">范数：把向量压成一个非负数的尺子</text>
        </g>

        {/* 面板：三种范数 */}
        <g className="norm-panel-group norm-panel-group--measure" aria-hidden={!is("measure")}>
          <text x="472" y="94" className="norm-panel-title">三种尺子</text>
          <text x="472" y="113" className="norm-panel-sub">同一个 x，三种长度</text>
          <line x1="472" y1="126" x2="668" y2="126" className="norm-divider" />
          <text x="472" y="150" className="norm-panel-mono">L1 = Σ|xᵢ|</text>
          <text x="668" y="150" textAnchor="end" className="norm-panel-mono norm-panel-mono--hot">12</text>
          <rect x="472" y="158" width="196" height="8" rx="4" className="norm-meter-track" />
          <rect x="472" y="158" width="180" height="8" rx="4" className="norm-meter-fill" />
          <text x="472" y="192" className="norm-panel-mono">L2 = √Σxᵢ²</text>
          <text x="668" y="192" textAnchor="end" className="norm-panel-mono norm-panel-mono--hot">≈ 6.32</text>
          <rect x="472" y="200" width="196" height="8" rx="4" className="norm-meter-track" />
          <rect x="472" y="200" width="95" height="8" rx="4" className="norm-meter-fill norm-meter-fill--sig" />
          <text x="472" y="234" className="norm-panel-mono">L∞ = max|xᵢ|</text>
          <text x="668" y="234" textAnchor="end" className="norm-panel-mono norm-panel-mono--hot">4</text>
          <rect x="472" y="242" width="196" height="8" rx="4" className="norm-meter-track" />
          <rect x="472" y="242" width="60" height="8" rx="4" className="norm-meter-fill norm-meter-fill--faint" />
          <line x1="472" y1="266" x2="668" y2="266" className="norm-divider" />
          <text x="472" y="290" className="norm-panel-mono">L1 = 2+4+4+2 = 12</text>
          <text x="472" y="312" className="norm-panel-mono">L2 = √(4+16+16+4)</text>
          <text x="472" y="334" className="norm-panel-mono norm-panel-mono--hot">   = √40 ≈ 6.32</text>
          <text x="472" y="356" className="norm-panel-mono">L∞ = max(2,4,4,2) = 4</text>
          <text x="472" y="384" className="norm-panel-note">L∞ ≤ L2 ≤ L1：三种「大」不一样</text>
        </g>

        {/* 面板：中心化 */}
        <g className="norm-panel-group norm-panel-group--center" aria-hidden={!is("center")}>
          <text x="472" y="94" className="norm-panel-title">中心化</text>
          <text x="472" y="113" className="norm-panel-sub">减去均值：把中心挪到 0</text>
          <line x1="472" y1="126" x2="668" y2="126" className="norm-divider" />
          <text x="472" y="150" className="norm-panel-mono">μ = 3</text>
          <text x="472" y="176" className="norm-panel-mono">y = x − μ1</text>
          <text x="472" y="200" className="norm-panel-mono norm-panel-mono--hot">  = (−1, 1, 1, −1)</text>
          {CENTERED.map((v, i) => (
            <g key={i}>
              <rect x={472 + i * 48} y="214" width="40" height="32" rx="6" className={v < 0 ? "norm-chip norm-chip--neg" : "norm-chip norm-chip--pos"} />
              <text x={492 + i * 48} y="235" textAnchor="middle" className="norm-chip-text">{v < 0 ? "−1" : "1"}</text>
            </g>
          ))}
          <text x="472" y="272" className="norm-panel-small">均值 0 · 平方和 2 · σ = 1</text>
          <line x1="472" y1="288" x2="668" y2="288" className="norm-divider" />
          <text x="472" y="312" className="norm-panel-mono">d(x, z) = ‖x − z‖₂</text>
          <text x="472" y="336" className="norm-panel-mono">d(x−μ1, z−μ1)</text>
          <text x="472" y="358" className="norm-panel-mono norm-panel-mono--hot">  = ‖x − z‖₂ = d(x, z)</text>
          <text x="472" y="386" className="norm-panel-note">平移不改距离：中心化不丢相对位置</text>
        </g>

        {/* 面板：缩放 */}
        <g className="norm-panel-group norm-panel-group--scale" aria-hidden={!is("scale")}>
          <text x="472" y="94" className="norm-panel-title">缩放</text>
          <text x="472" y="113" className="norm-panel-sub">乘常数、除长度：方向不变</text>
          <line x1="472" y1="126" x2="668" y2="126" className="norm-divider" />
          <text x="472" y="150" className="norm-panel-mono">2x = (4, 8, 8, 4)</text>
          <text x="472" y="176" className="norm-panel-mono">‖2x‖₂ = 2‖x‖₂</text>
          <text x="472" y="200" className="norm-panel-mono norm-panel-mono--hot">      = 2√40 ≈ 12.65</text>
          <line x1="472" y1="220" x2="668" y2="220" className="norm-divider" />
          <text x="472" y="246" className="norm-panel-mono">x / ‖x‖₂ =</text>
          <text x="472" y="270" className="norm-panel-mono norm-panel-mono--hot">(0.32, 0.63, 0.63, 0.32)</text>
          <text x="472" y="294" className="norm-panel-small">长度 1 · 方向不变</text>
          <line x1="472" y1="312" x2="668" y2="312" className="norm-divider" />
          <text x="472" y="338" className="norm-panel-text">齐次性：‖c·x‖ = |c|·‖x‖</text>
          <text x="472" y="362" className="norm-panel-note">放大 2 倍 → 长度也放大 2 倍</text>
          <text x="472" y="386" className="norm-panel-note">L1、L∞ 也有同样的齐次性</text>
        </g>

        {/* 面板：L1/L2/L∞ 与 LN/RMSN 对比 */}
        <g className="norm-panel-group norm-panel-group--compare" aria-hidden={!is("compare")}>
          <text x="472" y="94" className="norm-panel-title">换把尺子</text>
          <text x="472" y="113" className="norm-panel-sub">L1 / L2 / L∞ 与 LN / RMSN</text>
          <line x1="472" y1="126" x2="668" y2="126" className="norm-divider" />
          <text x="472" y="150" className="norm-panel-mono">L1 = 12</text>
          <text x="668" y="150" textAnchor="end" className="norm-panel-mono norm-panel-mono--hot">12</text>
          <rect x="472" y="158" width="196" height="8" rx="4" className="norm-meter-track" />
          <rect x="472" y="158" width="180" height="8" rx="4" className="norm-meter-fill" />
          <text x="472" y="190" className="norm-panel-mono">L2 ≈ 6.32</text>
          <text x="668" y="190" textAnchor="end" className="norm-panel-mono norm-panel-mono--hot">6.32</text>
          <rect x="472" y="198" width="196" height="8" rx="4" className="norm-meter-track" />
          <rect x="472" y="198" width="95" height="8" rx="4" className="norm-meter-fill norm-meter-fill--sig" />
          <text x="472" y="230" className="norm-panel-mono">L∞ = 4</text>
          <text x="668" y="230" textAnchor="end" className="norm-panel-mono norm-panel-mono--hot">4</text>
          <rect x="472" y="238" width="196" height="8" rx="4" className="norm-meter-track" />
          <rect x="472" y="238" width="60" height="8" rx="4" className="norm-meter-fill norm-meter-fill--faint" />
          <line x1="472" y1="260" x2="668" y2="260" className="norm-divider" />
          <text x="472" y="284" className="norm-panel-mono">LN = (x−μ)/σ，σ = 1</text>
          <text x="472" y="306" className="norm-panel-mono norm-panel-mono--hot">  → (−1,1,1,−1)</text>
          <text x="472" y="330" className="norm-panel-mono">RMSN = x/RMS，RMS ≈ 3.16</text>
          <text x="472" y="352" className="norm-panel-mono norm-panel-mono--hot">  → (0.63,1.26,1.26,0.63)</text>
          <line x1="472" y1="368" x2="668" y2="368" className="norm-divider" />
          <text x="472" y="392" className="norm-panel-note">LN 去均值；RMSN 只调尺度</text>
        </g>

        {/* 面板：结果 */}
        <g className="norm-panel-group norm-panel-group--result" aria-hidden={!is("result")}>
          <text x="472" y="94" className="norm-panel-title">结果</text>
          <text x="472" y="113" className="norm-panel-sub">同一个 x，两种归一化</text>
          <line x1="472" y1="126" x2="668" y2="126" className="norm-divider" />
          <text x="472" y="148" className="norm-panel-mono norm-panel-mono--hot">LN(x) = (x − μ) / σ</text>
          <line x1="466" y1="190" x2="592" y2="190" className="norm-zero-line" />
          {CENTERED.map((v, i) => (
            <rect
              key={i}
              x={478 + i * 26}
              y={v > 0 ? 190 - 20 : 190}
              width="16"
              height="20"
              rx="3"
              className={v < 0 ? "norm-mini-bar norm-mini-bar--sig" : "norm-mini-bar"}
            />
          ))}
          {CENTERED.map((v, i) => (
            <text key={i} x={486 + i * 26} y="226" textAnchor="middle" className="norm-mini-label">
              {v < 0 ? "−1" : "1"}
            </text>
          ))}
          <text x="472" y="246" className="norm-panel-text">均值 0 · 方差 1</text>
          <line x1="472" y1="262" x2="668" y2="262" className="norm-divider" />
          <text x="472" y="286" className="norm-panel-mono norm-panel-mono--hot">RMSN(x) = x / RMS</text>
          <line x1="466" y1="330" x2="592" y2="330" className="norm-zero-line" />
          {RMSN.map((v, i) => (
            <rect
              key={i}
              x={478 + i * 26}
              y={330 - v * 22}
              width="16"
              height={v * 22}
              rx="3"
              className="norm-mini-bar"
            />
          ))}
          {RMSN.map((v, i) => (
            <text key={i} x={486 + i * 26} y="350" textAnchor="middle" className="norm-mini-label">{v}</text>
          ))}
          <text x="472" y="372" className="norm-panel-text">保留均值 ≈ 0.95，只调尺度</text>
          <line x1="472" y1="388" x2="668" y2="388" className="norm-divider" />
          <text x="472" y="410" className="norm-panel-note">LN 去掉共模偏移；RMSN 省掉均值</text>
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · x = (2, 4, 4, 2) 的 L1/L2/L∞ 与 LayerNorm / RMSNorm 输出</p>
    </div>
  );
}
