import type { SceneProps } from "./types";
import "./EigenScene.css";

const CALLOUT: Record<string, [string, string]> = {
  grid: ["网格", "先把 A 作用在整个平面上：网格会整体拉伸、剪切"],
  vector: ["选向量", "取非零向量 x₀ = (1, 0)：先看 A 把它送到哪"],
  transform: ["被转歪", "Ax₀ = (2, 1) 偏了约 26.6°：多数方向都会被转歪"],
  direction: ["不转向", "换 v = (1, 1)：Av = (3, 3) 与 v 共线，方向没变"],
  scale: ["缩放倍数", "Av = 3v，Aw = 1w：特征值 3 与 1 就是两个方向的缩放"],
  diagonal: ["对角化", "P 的列是 v、w；换到特征基后，A 变成 Λ = diag(3, 1)"],
};

/* A = [[2, 1], [1, 2]]：λ₁=3（v=(1,1)），λ₂=1（w=(1,-1)），det=3。 */
const V_GRID = [-4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8];
const H_GRID = [-3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8];
const MAP_V = [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8];
const MAP_H = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8];

const ux = (x: number) => 196 + x * 44;
const uy = (y: number) => 356 - y * 44;
const mx = (x: number, y: number) => ux(2 * x + y);
const my = (x: number, y: number) => uy(x + 2 * y);

export default function EigenScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.grid;
  return (
    <div className={`scene scene--eigen is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="特征值与特征向量示意：网格随 A 剪切；x₀=(1,0) 被送到 (2,1) 并偏离原方向；v=(1,1) 与 w=(1,−1) 分别被缩放 3 倍和 1 倍，保持方向不变；在特征基下 A 变成对角矩阵 diag(3,1)"
        className="scene-svg"
      >
        <title>特征值与特征向量：网格变换、方向不变、缩放倍数与对角化</title>
        <defs>
          <marker id="eig-arrow-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="eig-arrow-signal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="eig-arrow-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink)" />
          </marker>
          <marker id="eig-arrow-axis" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink-faint)" />
          </marker>
          <clipPath id="eig-plot-clip">
            <rect x="64" y="46" width="442" height="416" rx="8" />
          </clipPath>
        </defs>

        {/* 顶部标题 */}
        <g className="eig-headline eig-headline--grid">
          <text x="70" y="31" className="eig-headline-text">先把平面看成一张网格：A = [[2, 1], [1, 2]]</text>
        </g>
        <g className="eig-headline eig-headline--vector">
          <text x="70" y="31" className="eig-headline-text">挑一个非零向量 x₀ = (1, 0) 来试</text>
        </g>
        <g className="eig-headline eig-headline--transform">
          <text x="70" y="31" className="eig-headline-text">乘上 A：网格被剪切，x₀ 被转离 x 轴</text>
        </g>
        <g className="eig-headline eig-headline--direction">
          <text x="70" y="31" className="eig-headline-text">换一个方向试试：v = (1, 1) 居然没转向</text>
        </g>
        <g className="eig-headline eig-headline--scale">
          <text x="70" y="31" className="eig-headline-text">两条不转向的直线：一条 ×3，一条 ×1</text>
        </g>
        <g className="eig-headline eig-headline--diagonal">
          <text x="70" y="31" className="eig-headline-text">A = P Λ P⁻¹：换到特征基，只剩对角缩放</text>
        </g>

        {/* 原网格 */}
        <g className="eig-orig-grid" aria-hidden="true">
          <g clipPath="url(#eig-plot-clip)">
            {V_GRID.map((i) => (
              <line key={`ev-${i}`} x1={ux(i)} y1="46" x2={ux(i)} y2="462" className="eig-grid-line" />
            ))}
            {H_GRID.map((j) => (
              <line key={`eh-${j}`} x1="64" y1={uy(j)} x2="506" y2={uy(j)} className="eig-grid-line" />
            ))}
          </g>
          <line x1="64" y1={uy(0)} x2="494" y2={uy(0)} className="scene-axis" markerEnd="url(#eig-arrow-axis)" />
          <line x1={ux(0)} y1="462" x2={ux(0)} y2="52" className="scene-axis" markerEnd="url(#eig-arrow-axis)" />
          <text x="498" y={uy(0) + 5} className="scene-mono">x</text>
          <text x={ux(0) + 8} y="51" className="scene-mono">y</text>
          <text x="162" y="372" className="scene-mono">O</text>
        </g>

        {/* A 作用后的网格 */}
        <g className="eig-mapped-grid" aria-hidden="true" clipPath="url(#eig-plot-clip)">
          {MAP_V.map((i) => (
            <line
              key={`emv-${i}`}
              x1={mx(i, -3.5)}
              y1={my(i, -3.5)}
              x2={mx(i, 8.5)}
              y2={my(i, 8.5)}
              className={i === 0 ? "eig-mapped-line eig-mapped-axis" : "eig-mapped-line"}
            />
          ))}
          {MAP_H.map((j) => (
            <line
              key={`emh-${j}`}
              x1={mx(-4.5, j)}
              y1={my(-4.5, j)}
              x2={mx(8.5, j)}
              y2={my(8.5, j)}
              className={j === 0 ? "eig-mapped-line eig-mapped-axis" : "eig-mapped-line"}
            />
          ))}
        </g>

        {/* 两条特征方向 */}
        <g className="eig-eigline1">
          <line x1="100" y1="452" x2="470" y2="82" className="eig-line eig-line--1" />
          <text x="444" y="124" className="eig-line-label eig-line-label--1">λ₁ 方向</text>
        </g>
        <g className="eig-eigline2">
          <line x1="88" y1="248" x2="300" y2="460" className="eig-line eig-line--2" />
          <text x="112" y="262" className="eig-line-label eig-line-label--2">λ₂ 方向</text>
        </g>

        {/* 特征基下的 1×1 方格 → 3×1 平行四边形 */}
        <g className="eig-diag">
          <path d="M 196 356 L 240 312 L 284 356 L 240 400 Z" className="eig-box eig-box--basis" />
          <path d="M 196 356 L 328 224 L 372 268 L 240 400 Z" className="eig-box eig-box--image" />
          <text x="228" y="362" className="eig-box-text">1 × 1</text>
          <text x="282" y="320" className="eig-box-text eig-box-text--image">3 × 1</text>
          <text x="380" y="284" className="eig-note">A 作用后</text>
        </g>

        {/* 试向量 x₀ 与 Ax₀ */}
        <g className="eig-x0">
          <line x1={ux(0)} y1={uy(0)} x2={ux(1)} y2={uy(0)} className="eig-arrow eig-arrow--x0" markerEnd="url(#eig-arrow-accent)" />
          <circle cx={ux(1)} cy={uy(0)} r="4.5" className="eig-point eig-point--x0" />
          <text x="248" y="376" className="eig-vec-label eig-vec-label--accent">x₀ = (1, 0)</text>
        </g>
        <g className="eig-ax0">
          <line x1={ux(0)} y1={uy(0)} x2={ux(2)} y2={uy(1)} className="eig-arrow eig-arrow--ax0" markerEnd="url(#eig-arrow-signal)" />
          <circle cx={ux(2)} cy={uy(1)} r="4.5" className="eig-point eig-point--signal" />
          <text x="292" y="306" className="eig-vec-label eig-vec-label--signal">Ax₀ = (2, 1)</text>
        </g>
        <g className="eig-turn">
          <path d="M 251 356 A 55 55 0 0 0 245 331" className="eig-turn-arc" markerEnd="url(#eig-arrow-signal)" />
          <text x="258" y="350" className="eig-turn-text">26.6°</text>
        </g>

        {/* 特征向量 v, w 及其像 */}
        <g className="eig-v">
          <line x1={ux(0)} y1={uy(0)} x2={ux(1)} y2={uy(1)} className="eig-arrow eig-arrow--v" markerEnd="url(#eig-arrow-accent)" />
          <circle cx={ux(1)} cy={uy(1)} r="4.5" className="eig-point eig-point--v" />
          <text x="232" y="296" textAnchor="end" className="eig-vec-label eig-vec-label--accent">v = (1, 1)</text>
        </g>
        <g className="eig-w">
          <line x1={ux(0)} y1={uy(0)} x2={ux(1)} y2={uy(-1)} className="eig-arrow eig-arrow--w" markerEnd="url(#eig-arrow-ink)" />
          <circle cx={ux(1)} cy={uy(-1)} r="4.5" className="eig-point eig-point--w" />
          <text x="272" y="404" className="eig-vec-label eig-vec-label--ink">w = (1, −1)</text>
        </g>
        <g className="eig-av">
          <line x1={ux(0)} y1={uy(0)} x2={ux(3)} y2={uy(3)} className="eig-arrow eig-arrow--av" markerEnd="url(#eig-arrow-signal)" />
          <circle cx={ux(3)} cy={uy(3)} r="5.5" className="eig-point eig-point--av" />
          <text x="350" y="218" className="eig-vec-label eig-vec-label--signal">Av = (3, 3) = 3v</text>
        </g>

        {/* 方向不变标记 */}
        <g className="eig-same-dir">
          <rect x="250" y="164" width="110" height="26" rx="8" className="eig-tag-bg" />
          <text x="259" y="182" className="eig-tag-text">Av 与 v 同向</text>
        </g>

        {/* 缩放倍数标注 */}
        <g className="eig-lambda1">
          <text x="336" y="238" className="eig-lambda-text">λ₁ = 3，×3</text>
        </g>
        <g className="eig-aw">
          <text x="282" y="430" className="eig-lambda-text eig-lambda-text--ink">λ₂ = 1，Aw = w</text>
        </g>

        {/* 右侧信息面板 */}
        <g className="eig-panel-frame">
          <rect x="518" y="54" width="190" height="404" rx="12" className="eig-panel-bg" />
          <text x="536" y="86" className="eig-panel-title">A : ℝ² → ℝ²</text>
          <text x="536" y="144" className="eig-panel-text">A =</text>
          <path d="M 588 112 L 579 112 L 579 164 L 588 164" className="eig-matrix-bracket" />
          <path d="M 646 112 L 655 112 L 655 164 L 646 164" className="eig-matrix-bracket" />
          <text x="602" y="134" className="eig-matrix-num">2</text>
          <text x="630" y="134" className="eig-matrix-num">1</text>
          <text x="602" y="158" className="eig-matrix-num">1</text>
          <text x="630" y="158" className="eig-matrix-num">2</text>
          <text x="536" y="190" className="eig-panel-formula">det(A − λI) = 0</text>
          <text x="536" y="211" className="eig-panel-formula">(2 − λ)² − 1 = 0</text>
          <line x1="536" y1="226" x2="692" y2="226" className="eig-panel-rule" />
        </g>

        <g className="eig-panel eig-panel--grid">
          <text x="536" y="250" className="eig-panel-kicker">网格</text>
          <text x="536" y="278" className="eig-panel-text">把 A 作用在整个平面上</text>
          <text x="536" y="304" className="eig-panel-text">网格线仍映成网格线</text>
          <text x="536" y="330" className="eig-panel-text">多数方向都会被推歪</text>
          <text x="536" y="358" className="eig-panel-muted">有方向留在原直线吗？</text>
        </g>

        <g className="eig-panel eig-panel--vector">
          <text x="536" y="250" className="eig-panel-kicker">选向量</text>
          <text x="536" y="282" className="eig-panel-big eig-panel-big--accent">x₀ = (1, 0)</text>
          <text x="536" y="310" className="eig-panel-text">先取一个非零向量</text>
          <text x="536" y="336" className="eig-panel-text">问题：A x₀ 落在哪？</text>
          <text x="536" y="364" className="eig-panel-muted">它会留在 x 轴上吗？</text>
        </g>

        <g className="eig-panel eig-panel--transform">
          <text x="536" y="250" className="eig-panel-kicker">映射</text>
          <text x="536" y="278" className="eig-panel-mid">x₀ = (1, 0)</text>
          <text x="536" y="304" className="eig-panel-mid">Ax₀ = (2, 1)</text>
          <text x="536" y="332" className="eig-panel-text">方向偏了约 26.6°</text>
          <text x="536" y="358" className="eig-panel-text">不是特征方向 → 被转歪</text>
          <text x="536" y="386" className="eig-panel-muted">网格一起被剪切</text>
        </g>

        <g className="eig-panel eig-panel--direction">
          <text x="536" y="250" className="eig-panel-kicker">不转向的方向</text>
          <text x="536" y="278" className="eig-panel-mid">v = (1, 1)</text>
          <text x="536" y="304" className="eig-panel-mid">Av = (3, 3) = 3v</text>
          <text x="536" y="332" className="eig-panel-text">Av 与 v 共线</text>
          <text x="536" y="360" className="eig-panel-muted">v 是特征向量，λ₁ = 3</text>
        </g>

        <g className="eig-panel eig-panel--scale">
          <text x="536" y="250" className="eig-panel-kicker">特征值 = 缩放</text>
          <text x="536" y="278" className="eig-panel-text">Av = 3v  → λ₁ = 3</text>
          <text x="536" y="304" className="eig-panel-text">Aw = 1w → λ₂ = 1</text>
          <text x="536" y="332" className="eig-panel-muted">v = (1,1)，w = (1,−1)</text>
          <text x="536" y="358" className="eig-panel-muted">λ₁ + λ₂ = 4 = tr A</text>
          <text x="536" y="384" className="eig-panel-muted">λ₁λ₂ = 3 = det A</text>
        </g>

        <g className="eig-panel eig-panel--diagonal">
          <text x="536" y="250" className="eig-panel-kicker">对角化</text>
          <text x="536" y="278" className="eig-panel-mid">P = [v  w]</text>
          <text x="536" y="304" className="eig-panel-formula">  = [[1, 1], [1, −1]]</text>
          <text x="536" y="332" className="eig-panel-mid">Λ = diag(3, 1)</text>
          <text x="536" y="360" className="eig-panel-mid">A = P Λ P⁻¹</text>
          <text x="536" y="388" className="eig-panel-muted">换到特征基：只剩对角缩放</text>
        </g>

        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · A = [[2,1],[1,2]] 的特征方向 v=(1,1)、w=(1,−1)，特征值 3 与 1</p>
    </div>
  );
}
