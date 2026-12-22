import type { SceneProps } from "./types";
import "./LinearMapScene.css";

const CALLOUT: Record<string, [string, string]> = {
  input: ["输入", "x = (1, 2)：它是两列的用量，不是逐项相乘"],
  basis: ["基向量", "e₁ ↦ a₁=(2,1)，e₂ ↦ a₂=(1,3)：列 = 基向量的像"],
  columns: ["列组合", "1·(2,1) + 2·(1,3) = (4,7)：输出是两列的加权和"],
  combine: ["行点积", "行₁·x = 2·1+1·2 = 4，行₂·x = 1·1+3·2 = 7：还是 (4,7)"],
  transform: ["整体变换", "A = [[2,1],[1,3]] 把单位方格送到由 a₁、a₂ 张成的平行四边形"],
  inverse: ["逆映射", "A⁻¹b = (1,2) = x；接近奇异时别硬乘逆矩阵，先正则化"],
};

/* A = [[2, 1], [1, 3]]，x = (1, 2) → Ax = (4, 7)，det A = 5。 */
const V_GRID = [-3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8];
const H_GRID = [-2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const MAP_V = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8];
const MAP_H = [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

const ux = (x: number) => 188 + x * 42;
const uy = (y: number) => 392 - y * 42;
const mx = (x: number, y: number) => ux(2 * x + y);
const my = (x: number, y: number) => uy(x + 3 * y);

export default function LinearMapScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.input;
  return (
    <div className={`scene scene--linear-map is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="线性映射示意：输入向量 x=(1,2)，矩阵 A 的两列是基向量的像，列组合与行点积给出同一个 Ax=(4,7)，单位方格被映成平行四边形，逆矩阵把输出送回输入"
        className="scene-svg"
      >
        <title>线性映射：输入、基向量、列、行点积、整体变换与逆映射</title>
        <defs>
          <marker id="lm-arrow-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="lm-arrow-signal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="lm-arrow-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink)" />
          </marker>
          <marker id="lm-arrow-axis" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink-faint)" />
          </marker>
          <clipPath id="lm-plot-clip">
            <rect x="64" y="46" width="442" height="416" rx="8" />
          </clipPath>
        </defs>

        {/* 顶部随步骤切换的标题 */}
        <g className="lm-headline lm-headline--input">
          <text x="70" y="31" className="lm-headline-text">A : ℝ² → ℝ² · 输入 x = (1, 2)</text>
        </g>
        <g className="lm-headline lm-headline--basis">
          <text x="70" y="31" className="lm-headline-text">e₁ ↦ a₁，e₂ ↦ a₂：列就是基向量的像</text>
        </g>
        <g className="lm-headline lm-headline--columns">
          <text x="70" y="31" className="lm-headline-text">列组合：1·a₁ + 2·a₂ = b</text>
        </g>
        <g className="lm-headline lm-headline--combine">
          <text x="70" y="31" className="lm-headline-text">行点积：每一行与 x 点积，得到同一个 b</text>
        </g>
        <g className="lm-headline lm-headline--transform">
          <text x="70" y="31" className="lm-headline-text">整个网格随 A 变形；单位方格 → 平行四边形</text>
        </g>
        <g className="lm-headline lm-headline--inverse">
          <text x="70" y="31" className="lm-headline-text">A⁻¹ 存在：把 b = (4, 7) 送回 x = (1, 2)</text>
        </g>

        {/* 原网格与坐标轴 */}
        <g className="lm-orig-grid" aria-hidden="true">
          <g clipPath="url(#lm-plot-clip)">
            {V_GRID.map((i) => (
              <line key={`gv-${i}`} x1={ux(i)} y1="46" x2={ux(i)} y2="462" className="lm-grid-line" />
            ))}
            {H_GRID.map((j) => (
              <line key={`gh-${j}`} x1="64" y1={uy(j)} x2="506" y2={uy(j)} className="lm-grid-line" />
            ))}
          </g>
          <line x1="64" y1={uy(0)} x2="494" y2={uy(0)} className="scene-axis" markerEnd="url(#lm-arrow-axis)" />
          <line x1={ux(0)} y1="462" x2={ux(0)} y2="52" className="scene-axis" markerEnd="url(#lm-arrow-axis)" />
          <text x="498" y={uy(0) + 5} className="scene-mono">x</text>
          <text x={ux(0) + 8} y="51" className="scene-mono">y</text>
          <text x={ux(0) - 17} y={uy(0) + 17} className="scene-mono">O</text>
        </g>

        {/* A 作用后的网格 */}
        <g className="lm-mapped-grid" aria-hidden="true" clipPath="url(#lm-plot-clip)">
          {MAP_V.map((i) => (
            <line
              key={`mv-${i}`}
              x1={mx(i, -2.5)}
              y1={my(i, -2.5)}
              x2={mx(i, 9.5)}
              y2={my(i, 9.5)}
              className={i === 0 ? "lm-mapped-line lm-mapped-axis" : "lm-mapped-line"}
            />
          ))}
          {MAP_H.map((j) => (
            <line
              key={`mh-${j}`}
              x1={mx(-3.5, j)}
              y1={my(-3.5, j)}
              x2={mx(8.5, j)}
              y2={my(8.5, j)}
              className={j === 0 ? "lm-mapped-line lm-mapped-axis" : "lm-mapped-line"}
            />
          ))}
        </g>

        {/* 单位方格（原像） */}
        <g className="lm-unit-orig">
          <path d="M 188 392 L 230 392 L 230 350 L 188 350 Z" className="lm-unit-square" />
          <text x="240" y="386" className="lm-note">单位方格</text>
        </g>

        {/* 两列张成的平行四边形（单位方格的像） */}
        <path d="M 188 392 L 272 350 L 314 224 L 230 266 Z" className="lm-span-shape" />

        {/* 列组合：1·a₁ + 2·a₂ = b */}
        <g className="lm-combine">
          <path d="M 188 392 L 272 350 L 356 98 L 272 140 Z" className="lm-combine-shape" />
          <line x1={ux(0)} y1={uy(0)} x2={ux(2)} y2={uy(6)} className="lm-term lm-term--a2" />
          <line x1={ux(2)} y1={uy(6)} x2={ux(4)} y2={uy(7)} className="lm-term lm-term--a1" />
          <text x="282" y="160" className="lm-term-label lm-term-label--a2">2a₂</text>
          <text x="316" y="132" className="lm-term-label lm-term-label--a1">a₁</text>
        </g>

        {/* 基向量 e₁, e₂ */}
        <g className="lm-basis">
          <line x1={ux(0)} y1={uy(0)} x2={ux(1)} y2={uy(0)} className="lm-arrow lm-arrow--e" markerEnd="url(#lm-arrow-accent)" />
          <line x1={ux(0)} y1={uy(0)} x2={ux(0)} y2={uy(1)} className="lm-arrow lm-arrow--e" markerEnd="url(#lm-arrow-accent)" />
          <text x="238" y="410" className="lm-vec-label lm-vec-label--accent">e₁ = (1, 0)</text>
          <text x="176" y="342" textAnchor="end" className="lm-vec-label lm-vec-label--accent">e₂ = (0, 1)</text>
        </g>

        {/* 输入向量 x */}
        <g className="lm-input">
          <line x1={ux(0)} y1={uy(0)} x2={ux(1)} y2={uy(2)} className="lm-arrow lm-arrow--x" markerEnd="url(#lm-arrow-accent)" />
          <circle cx={ux(1)} cy={uy(2)} r="4.5" className="lm-point lm-point--x" />
          <text x="180" y="318" textAnchor="end" className="lm-vec-label lm-vec-label--accent">x = (1, 2)</text>
        </g>

        {/* A 的两列 */}
        <g className="lm-columns">
          <line x1={ux(0)} y1={uy(0)} x2={ux(2)} y2={uy(1)} className="lm-arrow lm-arrow--a" markerEnd="url(#lm-arrow-signal)" />
          <line x1={ux(0)} y1={uy(0)} x2={ux(1)} y2={uy(3)} className="lm-arrow lm-arrow--a" markerEnd="url(#lm-arrow-signal)" />
          <circle cx={ux(2)} cy={uy(1)} r="4.5" className="lm-point lm-point--a" />
          <circle cx={ux(1)} cy={uy(3)} r="4.5" className="lm-point lm-point--a" />
          <text x="280" y="370" className="lm-vec-label lm-vec-label--signal">a₁ = (2, 1)</text>
          <text x="184" y="240" textAnchor="end" className="lm-vec-label lm-vec-label--signal">a₂ = (1, 3)</text>
        </g>

        {/* 输出 b = Ax */}
        <g className="lm-output">
          <line x1={ux(0)} y1={uy(0)} x2={ux(4)} y2={uy(7)} className="lm-arrow lm-arrow--b" markerEnd="url(#lm-arrow-ink)" />
          <circle cx={ux(4)} cy={uy(7)} r="5.5" className="lm-point lm-point--b" />
          <text x="366" y="92" className="lm-vec-label lm-vec-label--ink">b = Ax = (4, 7)</text>
        </g>

        {/* 逆映射：b 回到 x */}
        <g className="lm-inverse">
          <path d="M 352 100 C 442 172, 386 340, 242 314" className="lm-inv-arrow" markerEnd="url(#lm-arrow-signal)" />
          <rect x="400" y="148" width="46" height="24" rx="7" className="lm-tag-bg" />
          <text x="409" y="165" className="lm-tag-text">A⁻¹</text>
          <circle cx={ux(1)} cy={uy(2)} r="10" className="lm-return-ring" />
          <text x="256" y="338" className="lm-vec-label lm-vec-label--accent">← 回到 x</text>
        </g>

        {/* 行点积视角：卡在左上角，避开列组合平行四边形 */}
        <g className="lm-row-card">
          <rect x="66" y="62" width="182" height="138" rx="10" className="lm-card-bg" />
          <text x="78" y="84" className="lm-card-title">按行看：行 · x</text>
          <text x="78" y="112" className="lm-card-text">行₁ = (2, 1)</text>
          <text x="78" y="134" className="lm-card-text">2·1 + 1·2 = 4</text>
          <text x="204" y="134" className="lm-card-result">→ 4</text>
          <text x="78" y="160" className="lm-card-text">行₂ = (1, 3)</text>
          <text x="78" y="182" className="lm-card-text">1·1 + 3·2 = 7</text>
          <text x="204" y="182" className="lm-card-result">→ 7</text>
        </g>

        {/* 右侧信息面板 */}
        <g className="lm-panel-frame">
          <rect x="518" y="54" width="190" height="404" rx="12" className="lm-panel-bg" />
          <text x="536" y="86" className="lm-panel-title">A : ℝ² → ℝ²</text>
          <text x="536" y="144" className="lm-panel-text">A =</text>
          <path d="M 588 112 L 579 112 L 579 164 L 588 164" className="lm-matrix-bracket" />
          <path d="M 646 112 L 655 112 L 655 164 L 646 164" className="lm-matrix-bracket" />
          <text x="602" y="134" className="lm-matrix-num">2</text>
          <text x="630" y="134" className="lm-matrix-num">1</text>
          <text x="602" y="158" className="lm-matrix-num">1</text>
          <text x="630" y="158" className="lm-matrix-num">3</text>
          <text x="536" y="192" className="lm-panel-muted">det A = 2·3 − 1·1 = 5</text>
          <line x1="536" y1="208" x2="692" y2="208" className="lm-panel-rule" />
        </g>

        <g className="lm-panel lm-panel--input">
          <text x="536" y="234" className="lm-panel-kicker">输入</text>
          <text x="536" y="266" className="lm-panel-big lm-panel-big--accent">x = (1, 2)</text>
          <text x="536" y="294" className="lm-panel-text">x 是两个系数：1 与 2</text>
          <text x="536" y="320" className="lm-panel-text">它决定两列各用多少</text>
          <text x="536" y="346" className="lm-panel-muted">不是逐项相乘</text>
          <text x="536" y="372" className="lm-panel-muted">先看 A 的两列是什么</text>
        </g>

        <g className="lm-panel lm-panel--basis">
          <text x="536" y="234" className="lm-panel-kicker">基向量</text>
          <text x="536" y="262" className="lm-panel-mid">e₁ = (1, 0)</text>
          <text x="536" y="288" className="lm-panel-mid">e₂ = (0, 1)</text>
          <text x="536" y="316" className="lm-panel-mid">A e₁ = a₁ = (2, 1)</text>
          <text x="536" y="342" className="lm-panel-mid">A e₂ = a₂ = (1, 3)</text>
          <text x="536" y="372" className="lm-panel-muted">列 = 基向量的像</text>
        </g>

        <g className="lm-panel lm-panel--columns">
          <text x="536" y="234" className="lm-panel-kicker">列组合</text>
          <text x="536" y="262" className="lm-panel-mid">a₁ = (2, 1)</text>
          <text x="536" y="288" className="lm-panel-mid">a₂ = (1, 3)</text>
          <text x="536" y="316" className="lm-panel-mid">1·a₁ + 2·a₂</text>
          <text x="536" y="344" className="lm-panel-mid">= (2,1) + (2,6)</text>
          <text x="536" y="376" className="lm-panel-big lm-panel-big--signal">= (4, 7)</text>
        </g>

        <g className="lm-panel lm-panel--combine">
          <text x="536" y="234" className="lm-panel-kicker">行点积</text>
          <text x="536" y="262" className="lm-panel-text">行₁·x = 2·1 + 1·2 = 4</text>
          <text x="536" y="290" className="lm-panel-text">行₂·x = 1·1 + 3·2 = 7</text>
          <text x="536" y="322" className="lm-panel-big lm-panel-big--signal">→ Ax = (4, 7)</text>
          <text x="536" y="352" className="lm-panel-muted">列组合与行点积</text>
          <text x="536" y="376" className="lm-panel-muted">是同一个和的不同分组</text>
        </g>

        <g className="lm-panel lm-panel--transform">
          <text x="536" y="234" className="lm-panel-kicker">整体变换</text>
          <text x="536" y="262" className="lm-panel-text">单位方格 → 平行四边形</text>
          <text x="536" y="290" className="lm-panel-text">顶点：O, a₁, a₁+a₂, a₂</text>
          <text x="536" y="318" className="lm-panel-mid">a₁ + a₂ = (3, 4)</text>
          <text x="536" y="348" className="lm-panel-mid">b = Ax = (4, 7)</text>
          <text x="536" y="376" className="lm-panel-muted">线性映射保持原点不动</text>
        </g>

        <g className="lm-panel lm-panel--inverse">
          <text x="536" y="234" className="lm-panel-kicker">逆映射</text>
          <text x="536" y="262" className="lm-panel-formula">A⁻¹ = 1/5·[[3,−1],[−1,2]]</text>
          <text x="536" y="294" className="lm-panel-big lm-panel-big--signal">A⁻¹b = (1, 2)</text>
          <text x="536" y="322" className="lm-panel-text">= x，回到输入向量</text>
          <text x="536" y="350" className="lm-panel-muted">det A = 5 ≠ 0 → 可逆</text>
          <text x="536" y="376" className="lm-panel-muted">近奇异：κ 放大扰动</text>
        </g>

        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · A = [[2,1],[1,3]] 把 x=(1,2) 送到 (4,7)；列组合 = 行点积</p>
    </div>
  );
}
