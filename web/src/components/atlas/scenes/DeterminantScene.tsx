import type { SceneProps } from "./types";
import "./DeterminantScene.css";

const CALLOUT: Record<string, [string, string]> = {
  square: ["单位方格", "基准面积 = 1；接下来只看 A 把它换成多大"],
  transform: ["乘上 A", "A = [[3,1],[1,2]]：方格 → 由 a₁=(3,1)、a₂=(1,2) 张成的平行四边形"],
  columns: ["两条边", "a₁ = (3,1)、a₂ = (1,2) 张成平行四边形，面积 |a₁ × a₂| = 5"],
  area: ["面积", "det A = 3·2 − 1·1 = 5：平行四边形恰好装下 5 个单位方格"],
  sign: ["定向", "B = diag(1,−1)·A：det B = −5，面积仍是 5 但定向翻转"],
  singular: ["退化", "C = [[1,2],[2,4]] 两列共线 ⇒ det = 0：面积 0，映射不可逆"],
};

/* A = [[3, 1], [1, 2]]，det = 5；B = diag(1,-1)A，det = -5；C = [[1,2],[2,4]]，det = 0。 */
const V_GRID = [-4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const H_GRID = [-4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8];
const MAP_V = [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const MAP_H = [-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8];

const ux = (x: number) => 188 + x * 38;
const uy = (y: number) => 320 - y * 38;
const mx = (x: number, y: number) => ux(3 * x + y);
const my = (x: number, y: number) => uy(x + 2 * y);

const AREA_CELLS = [0, 1, 2, 3, 4];

export default function DeterminantScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.square;
  return (
    <div className={`scene scene--determinant is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="行列式示意：单位方格经过矩阵 A 变成由两列张成的平行四边形，面积等于 det A 的绝对值；负行列式翻转定向，det 为零时网格被压成一条直线"
        className="scene-svg"
      >
        <title>行列式：单位方格、两列张成的平行四边形、面积、定向与退化</title>
        <defs>
          <marker id="det-arrow-signal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="det-arrow-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="det-arrow-axis" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink-faint)" />
          </marker>
          <clipPath id="det-plot-clip">
            <rect x="64" y="46" width="442" height="416" rx="8" />
          </clipPath>
        </defs>

        {/* 顶部标题 */}
        <g className="det-headline det-headline--square">
          <text x="70" y="31" className="det-headline-text">单位方格：基准面积 = 1</text>
        </g>
        <g className="det-headline det-headline--transform">
          <text x="70" y="31" className="det-headline-text">乘上 A：方格变成由两列张成的平行四边形</text>
        </g>
        <g className="det-headline det-headline--columns">
          <text x="70" y="31" className="det-headline-text">两列就是平行四边形的两条邻边</text>
        </g>
        <g className="det-headline det-headline--area">
          <text x="70" y="31" className="det-headline-text">面积 = |det A| = 5 个单位方格</text>
        </g>
        <g className="det-headline det-headline--sign">
          <text x="70" y="31" className="det-headline-text">det B = −5：面积仍是 5，定向翻转</text>
        </g>
        <g className="det-headline det-headline--singular">
          <text x="70" y="31" className="det-headline-text">det C = 0：两列共线，面积坍缩为 0</text>
        </g>

        {/* 原网格 */}
        <g className="det-orig-grid" aria-hidden="true">
          <g clipPath="url(#det-plot-clip)">
            {V_GRID.map((i) => (
              <line key={`dv-${i}`} x1={ux(i)} y1="46" x2={ux(i)} y2="462" className="det-grid-line" />
            ))}
            {H_GRID.map((j) => (
              <line key={`dh-${j}`} x1="64" y1={uy(j)} x2="506" y2={uy(j)} className="det-grid-line" />
            ))}
          </g>
          <line x1="64" y1={uy(0)} x2="494" y2={uy(0)} className="scene-axis" markerEnd="url(#det-arrow-axis)" />
          <line x1={ux(0)} y1="462" x2={ux(0)} y2="52" className="scene-axis" markerEnd="url(#det-arrow-axis)" />
          <text x="498" y={uy(0) + 5} className="scene-mono">x</text>
          <text x={ux(0) + 8} y="51" className="scene-mono">y</text>
          <text x={ux(0) - 17} y={uy(0) + 17} className="scene-mono">O</text>
        </g>

        {/* A 作用后的网格 */}
        <g className="det-mapped-grid" aria-hidden="true" clipPath="url(#det-plot-clip)">
          {MAP_V.map((i) => (
            <line
              key={`dmv-${i}`}
              x1={mx(i, -4.5)}
              y1={my(i, -4.5)}
              x2={mx(i, 8.5)}
              y2={my(i, 8.5)}
              className={i === 0 ? "det-mapped-line det-mapped-axis" : "det-mapped-line"}
            />
          ))}
          {MAP_H.map((j) => (
            <line
              key={`dmh-${j}`}
              x1={mx(-4.5, j)}
              y1={my(-4.5, j)}
              x2={mx(9.5, j)}
              y2={my(9.5, j)}
              className={j === 0 ? "det-mapped-line det-mapped-axis" : "det-mapped-line"}
            />
          ))}
        </g>

        {/* 单位方格 */}
        <g className="det-square">
          <path d="M 188 320 L 226 320 L 226 282 L 188 282 Z" className="det-square-shape" />
        </g>
        <text x="196" y="306" className="det-square-text det-square-text--cell">1 × 1</text>
        <text x="180" y="300" textAnchor="end" className="det-note det-square-ref">原方格</text>
        <text x="236" y="304" className="det-square-cap">面积 = 1</text>

        {/* A 的两列与平行四边形 */}
        <path d="M 188 320 L 302 282 L 340 206 L 226 244 Z" className="det-para-pos" />
        <g className="det-cols-pos">
          <line x1={ux(0)} y1={uy(0)} x2={ux(3)} y2={uy(1)} className="det-col-line" markerEnd="url(#det-arrow-signal)" />
          <line x1={ux(0)} y1={uy(0)} x2={ux(1)} y2={uy(2)} className="det-col-line" markerEnd="url(#det-arrow-signal)" />
          <circle cx={ux(3)} cy={uy(1)} r="4.5" className="det-point" />
          <circle cx={ux(1)} cy={uy(2)} r="4.5" className="det-point" />
          <text x="312" y="278" className="det-vec-label det-vec-label--signal">a₁ = (3, 1)</text>
          <text x="218" y="238" textAnchor="end" className="det-vec-label det-vec-label--signal">a₂ = (1, 2)</text>
          <text x="350" y="202" className="det-note">a₁ + a₂ = (4, 3)</text>
        </g>

        {/* 镜像矩阵 B 的平行四边形：面积相同、定向相反 */}
        <path d="M 188 320 L 302 358 L 340 434 L 226 396 Z" className="det-para-neg" />
        <g className="det-cols-neg">
          <line x1={ux(0)} y1={uy(0)} x2={ux(3)} y2={uy(-1)} className="det-col-line det-col-line--neg" markerEnd="url(#det-arrow-signal)" />
          <line x1={ux(0)} y1={uy(0)} x2={ux(1)} y2={uy(-2)} className="det-col-line det-col-line--neg" markerEnd="url(#det-arrow-signal)" />
          <circle cx={ux(3)} cy={uy(-1)} r="4.5" className="det-point" />
          <circle cx={ux(1)} cy={uy(-2)} r="4.5" className="det-point" />
          <text x="312" y="354" className="det-vec-label det-vec-label--signal">b₁ = (3, −1)</text>
          <text x="182" y="378" textAnchor="end" className="det-vec-label det-vec-label--signal">b₂ = (1, −2)</text>
          <text x="350" y="452" className="det-note">b₁ + b₂ = (4, −3)</text>
        </g>

        {/* 定向图标 */}
        <g className="det-orient-pos">
          <circle cx="452" cy="104" r="32" className="det-orient-bg" />
          <path d="M 474 104 A 22 22 0 1 0 436 120" className="det-orient-arc det-orient-arc--pos" markerEnd="url(#det-arrow-accent)" />
          <rect x="406" y="140" width="92" height="20" rx="6" className="det-orient-tag" />
          <text x="452" y="154" textAnchor="middle" className="det-orient-text det-orient-text--pos">逆时针 = 正</text>
        </g>
        <g className="det-orient-neg">
          <circle cx="452" cy="104" r="32" className="det-orient-bg" />
          <path d="M 430 104 A 22 22 0 1 1 468 120" className="det-orient-arc det-orient-arc--neg" markerEnd="url(#det-arrow-signal)" />
          <rect x="406" y="140" width="92" height="20" rx="6" className="det-orient-tag" />
          <text x="452" y="154" textAnchor="middle" className="det-orient-text det-orient-text--neg">顺时针 = 负</text>
        </g>

        {/* 5 个单位方格 = 面积 5 */}
        <g className="det-strip">
          <rect x="68" y="58" width="244" height="54" rx="10" className="det-strip-bg" />
          {AREA_CELLS.map((i) => (
            <rect key={i} x={80 + i * 26} y="74" width="22" height="22" rx="4" className="det-strip-cell" />
          ))}
          <text x="218" y="90" className="det-strip-text det-strip-text--pos">= 5 格</text>
          <text x="218" y="90" className="det-strip-text det-strip-text--neg">大小 5，定向 −</text>
        </g>

        {/* det = 0：两列共线，压到直线 y = 2x */}
        <g className="det-sing">
          <line x1={ux(0)} y1={uy(0)} x2={ux(3)} y2={uy(6)} className="det-sing-line" />
          <line x1={ux(0)} y1={uy(0)} x2={ux(1)} y2={uy(2)} className="det-col-line" markerEnd="url(#det-arrow-signal)" />
          <line x1={ux(0)} y1={uy(0)} x2={ux(2)} y2={uy(4)} className="det-col-line det-col-line--dash" markerEnd="url(#det-arrow-signal)" />
          <circle cx={ux(1)} cy={uy(2)} r="4.5" className="det-point" />
          <circle cx={ux(2)} cy={uy(4)} r="4.5" className="det-point" />
          <text x="244" y="240" className="det-vec-label det-vec-label--signal">c₁ = (1, 2)</text>
          <text x="274" y="160" className="det-vec-label det-vec-label--signal">c₂ = (2, 4)</text>
          <rect x="336" y="96" width="112" height="28" rx="8" className="det-sing-tag" />
          <text x="348" y="115" className="det-sing-tag-text">面积 = 0</text>
        </g>

        {/* 右侧信息面板 */}
        <g className="det-panel-frame">
          <rect x="518" y="54" width="190" height="404" rx="12" className="det-panel-bg" />
          <text x="536" y="86" className="det-panel-title">det A：面积与定向</text>
          <text x="536" y="116" className="det-panel-formula">det A = ad − bc</text>
          <text x="536" y="142" className="det-panel-formula">|det A| = 面积倍数</text>
          <text x="536" y="168" className="det-panel-formula">det A 的符号 = 定向</text>
          <line x1="536" y1="188" x2="692" y2="188" className="det-panel-rule" />
        </g>

        <g className="det-panel det-panel--square">
          <text x="536" y="214" className="det-panel-kicker">单位方格</text>
          <text x="536" y="242" className="det-panel-text">边长 1，面积 = 1</text>
          <text x="536" y="268" className="det-panel-text">先盯住这个基准方格</text>
          <text x="536" y="298" className="det-panel-mid">det I = 1</text>
          <text x="536" y="328" className="det-panel-muted">每个小区域都按同一倍率缩放</text>
          <text x="536" y="354" className="det-panel-muted">A 的两列是它的两条邻边</text>
        </g>

        <g className="det-panel det-panel--transform">
          <text x="536" y="214" className="det-panel-kicker">乘上 A</text>
          <text x="536" y="242" className="det-panel-mid">A = [[3, 1], [1, 2]]</text>
          <text x="536" y="270" className="det-panel-mid">a₁ = (3, 1)</text>
          <text x="536" y="294" className="det-panel-mid">a₂ = (1, 2)</text>
          <text x="536" y="324" className="det-panel-formula">det A = 3·2 − 1·1 = 5</text>
          <text x="536" y="352" className="det-panel-text">面积放大 5 倍</text>
        </g>

        <g className="det-panel det-panel--columns">
          <text x="536" y="214" className="det-panel-kicker">两条邻边</text>
          <text x="536" y="242" className="det-panel-mid">a₁ = (3, 1)</text>
          <text x="536" y="268" className="det-panel-mid">a₂ = (1, 2)</text>
          <text x="536" y="298" className="det-panel-mid">det A = |a₁ × a₂|</text>
          <text x="536" y="326" className="det-panel-formula">= |3·2 − 1·1| = 5</text>
          <text x="536" y="356" className="det-panel-muted">两列共线 ⇔ det = 0</text>
        </g>

        <g className="det-panel det-panel--area">
          <text x="536" y="214" className="det-panel-kicker">面积</text>
          <text x="536" y="242" className="det-panel-mid">平行四边形 = 5 格</text>
          <text x="536" y="270" className="det-panel-text">det A = 3·2 − 1·1</text>
          <text x="536" y="302" className="det-panel-big det-panel-big--signal">= 5</text>
          <text x="536" y="334" className="det-panel-text">|det A| = 5 倍面积</text>
          <text x="536" y="362" className="det-panel-muted">有向面积：det A = +5</text>
        </g>

        <g className="det-panel det-panel--sign">
          <text x="536" y="214" className="det-panel-kicker">定向</text>
          <text x="536" y="242" className="det-panel-formula">B = diag(1, −1) · A</text>
          <text x="536" y="268" className="det-panel-formula">  = [[3, 1], [−1, −2]]</text>
          <text x="536" y="296" className="det-panel-formula">det B = −6 + 1 = −5</text>
          <text x="536" y="324" className="det-panel-text">面积仍是 5 格</text>
          <text x="536" y="358" className="det-panel-big det-panel-big--signal">有向面积 = −5</text>
          <text x="536" y="386" className="det-panel-muted">顺时针：定向翻转</text>
        </g>

        <g className="det-panel det-panel--singular">
          <text x="536" y="214" className="det-panel-kicker">退化</text>
          <text x="536" y="242" className="det-panel-formula">C = [[1, 2], [2, 4]]</text>
          <text x="536" y="270" className="det-panel-text">c₂ = 2c₁，两列共线</text>
          <text x="536" y="298" className="det-panel-formula">det C = 1·4 − 2·2 = 0</text>
          <text x="536" y="332" className="det-panel-big det-panel-big--signal">面积 = 0</text>
          <text x="536" y="362" className="det-panel-muted">压到直线 y = 2x，不可逆</text>
          <text x="536" y="388" className="det-panel-muted">至少一个方向被压没</text>
        </g>

        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · A = [[3,1],[1,2]]，det A = 5；负号记定向，0 表示被压扁</p>
    </div>
  );
}
