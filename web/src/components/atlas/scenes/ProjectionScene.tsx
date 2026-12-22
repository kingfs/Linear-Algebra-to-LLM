import type { SceneProps } from "./types";
import "./ProjectionScene.css";

const FOCI = ["vectors", "project", "residual", "orthogonal", "normalize", "result"] as const;

const FOCUS_LABEL: Record<string, string> = {
  vectors: "两向量",
  project: "投影",
  residual: "残差",
  orthogonal: "正交判定",
  normalize: "单位化",
  result: "结果",
};

const CALLOUT: Record<string, [string, string]> = {
  vectors: ["两向量", "v = (4, 2)，u = (1, 3)：先看 u 落在 v 哪边"],
  project: ["投影", "proj = (u·v/‖v‖²)v = ½v = (2, 1)"],
  residual: ["残差", "r = u − proj = (−1, 2)，长度 ‖r‖ = √5"],
  orthogonal: ["正交判定", "r·v = (−1)(4)+(2)(2) = 0 ⇒ r ⊥ v"],
  normalize: ["单位化", "q₁ = v/√20，q₂ = r/√5：长度都变 1"],
  result: ["结果", "u = √5 q₁ + √5 q₂：正交基下系数即坐标"],
};

/* 平面坐标：原点 O=(170, 385)，48 px / 单位。
   v=(4,2) → (362, 289)；u=(1,3) → (218, 241)；proj=(2,1) → (266, 337)；
   r=u−proj=(−1,2)（从 proj 到 u）；r 从原点画 → (122, 289)。
   q₁=v/‖v‖ → (212.9, 363.5)；q₂=r/‖r‖ → (148.5, 342.1)，半径 48 的单位圆。 */
const OX = 170;
const OY = 385;
const S = 48;
const px = (x: number) => OX + x * S;
const py = (y: number) => OY - y * S;

const O_X = OX;
const O_Y = OY;
const V_X = px(4);
const V_Y = py(2);
const U_X = px(1);
const U_Y = py(3);
const P_X = px(2);
const P_Y = py(1);
const R_X = px(-1);
const R_Y = py(2);
const Q1_X = OX + S * 0.8944;
const Q1_Y = OY - S * 0.4472;
const Q2_X = OX - S * 0.4472;
const Q2_Y = OY - S * 0.8944;
const ARC_X1 = OX + 60 * 0.8944;
const ARC_Y1 = OY - 60 * 0.4472;
const ARC_X2 = OX + 60 * 0.3162;
const ARC_Y2 = OY - 60 * 0.9487;

export default function ProjectionScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.vectors;
  const is = (k: string) => focus === k;
  const activeIndex = (FOCI as readonly string[]).indexOf(focus);
  const stepNo = activeIndex >= 0 ? activeIndex + 1 : 1;

  return (
    <div className={`scene scene--projection is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="投影与 Gram–Schmidt 示意：v=(4,2) 与 u=(1,3)，u 在 v 上的投影为 (2,1)，残差 r=(-1,2) 与 v 正交，单位化得到 q1=(0.894,0.447) 与 q2=(-0.447,0.894)，u=√5 q1+√5 q2"
        className="scene-svg"
      >
        <title>投影与 Gram–Schmidt：两向量、投影、残差、正交判定、单位化与结果</title>
        <defs>
          <marker id="proj-arrow-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="proj-arrow-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink)" />
          </marker>
          <marker id="proj-arrow-sig" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
        </defs>

        {/* 顶部标题 */}
        <text x="44" y="34" className="proj-head">投影与 Gram–Schmidt · 正交分解</text>
        <text x="678" y="34" textAnchor="end" className="proj-step">
          STEP {String(stepNo).padStart(2, "0")} / 06 · {FOCUS_LABEL[focus] || focus}
        </text>
        <text x="56" y="64" className="proj-plot-title">平面 R² · v = (4, 2)，u = (1, 3)</text>

        {/* 坐标网格 */}
        <g className="proj-grid" aria-hidden="true">
          {[-2, -1, 0, 1, 2, 3, 4, 5, 6].map((x) => (
            <line key={`vx-${x}`} x1={px(x)} y1={py(5)} x2={px(x)} y2={py(0)} className="proj-grid-line" />
          ))}
          {[0, 1, 2, 3, 4, 5].map((y) => (
            <line key={`hy-${y}`} x1={px(-2)} y1={py(y)} x2={px(6)} y2={py(y)} className="proj-grid-line" />
          ))}
          <line x1={px(-2)} y1={py(0)} x2="466" y2={py(0)} className="proj-axis" />
          <line x1={px(0)} y1={py(0)} x2={px(0)} y2="138" className="proj-axis" />
          <text x="468" y={py(0) + 16} className="proj-axis-label">x</text>
          <text x={px(0) + 10} y="146" className="proj-axis-label">y</text>
          <text x={px(0) - 10} y={py(0) + 15} textAnchor="end" className="proj-axis-label">O</text>
        </g>

        {/* 基础两向量（单位化后淡出） */}
        <g className="proj-vu">
          <line x1={O_X} y1={O_Y} x2={V_X} y2={V_Y} className="proj-arrow proj-arrow--v" markerEnd="url(#proj-arrow-accent)" />
          <line x1={O_X} y1={O_Y} x2={U_X} y2={U_Y} className="proj-arrow proj-arrow--u" markerEnd="url(#proj-arrow-ink)" />
          <g className="proj-vu-labels">
            <text x={V_X + 10} y={V_Y + 6} className="proj-vec-label proj-vec-label--accent">v = (4, 2)</text>
            <text x={U_X + 8} y={U_Y - 8} className="proj-vec-label">u = (1, 3)</text>
          </g>
        </g>

        {/* 1 拍：两向量与夹角 */}
        <g className="proj-layer proj-layer--vectors" aria-hidden={!is("vectors")}>
          <path d={`M ${ARC_X1} ${ARC_Y1} A 60 60 0 0 0 ${ARC_X2} ${ARC_Y2}`} className="proj-angle" />
          <text x="208" y="352" className="proj-angle-label">θ</text>
          <text x="56" y="452" className="proj-caption">先把 u 拆成「沿 v 的影子」和「垂直于 v 的残差」</text>
        </g>

        {/* 2 拍：投影 */}
        <g className="proj-layer proj-layer--project" aria-hidden={!is("project")}>
          <line x1={U_X} y1={U_Y} x2={P_X} y2={P_Y} className="proj-drop" />
          <line x1={O_X} y1={O_Y} x2={P_X} y2={P_Y} className="proj-arrow proj-arrow--proj" markerEnd="url(#proj-arrow-sig)" />
          <circle cx={P_X} cy={P_Y} r="5" className="proj-point" />
          <text x={P_X + 10} y={P_Y + 6} className="proj-vec-label proj-vec-label--sig">proj = (2, 1)</text>
          <text x="296" y="326" className="proj-note">½ v</text>
          <text x="56" y="452" className="proj-caption">把 u 沿 v 方向量出影子：proj = (u·v / ‖v‖²) v = ½v</text>
        </g>

        {/* 3 拍：残差 */}
        <g className="proj-layer proj-layer--residual" aria-hidden={!is("residual")}>
          <line x1={O_X} y1={O_Y} x2={P_X} y2={P_Y} className="proj-arrow proj-arrow--proj-dim" markerEnd="url(#proj-arrow-sig)" />
          <line x1={P_X} y1={P_Y} x2={U_X} y2={U_Y} className="proj-arrow proj-arrow--res" markerEnd="url(#proj-arrow-sig)" />
          <circle cx={P_X} cy={P_Y} r="4.5" className="proj-point" />
          <circle cx={U_X} cy={U_Y} r="4.5" className="proj-point proj-point--ink" />
          <text x={P_X + 10} y={P_Y + 16} className="proj-note">proj</text>
          <text x={U_X + 24} y={U_Y + 20} className="proj-vec-label proj-vec-label--sig">r = (−1, 2)</text>
          <text x={U_X + 24} y={U_Y + 38} className="proj-note">‖r‖ = √5 ≈ 2.24</text>
          <text x="56" y="452" className="proj-caption">从 u 里减去影子：r = u − proj = (−1, 2)，这就是误差</text>
        </g>

        {/* 4 拍：正交判定 */}
        <g className="proj-layer proj-layer--orthogonal" aria-hidden={!is("orthogonal")}>
          <line x1={O_X} y1={O_Y} x2={P_X} y2={P_Y} className="proj-arrow proj-arrow--proj-dim" markerEnd="url(#proj-arrow-sig)" />
          <line x1={O_X} y1={O_Y} x2={V_X} y2={V_Y} className="proj-arrow proj-arrow--v-hot" markerEnd="url(#proj-arrow-accent)" />
          <line x1={P_X} y1={P_Y} x2={U_X} y2={U_Y} className="proj-arrow proj-arrow--res" markerEnd="url(#proj-arrow-sig)" />
          <path d="M 276.7 331.6 L 271.4 321.2 L 260.6 326.3" className="proj-rightangle" />
          <circle cx={P_X} cy={P_Y} r="5" className="proj-point" />
          <text x="282" y="306" className="proj-vec-label proj-vec-label--sig">r ⊥ v</text>
          <text x="56" y="452" className="proj-caption">r·v = (−1)(4) + (2)(2) = 0：残差与 v 垂直，影子才是最近点</text>
        </g>

        {/* 5 拍：单位化 */}
        <g className="proj-layer proj-layer--normalize" aria-hidden={!is("normalize")}>
          <circle cx={O_X} cy={O_Y} r={S} className="proj-unit-circle" />
          <line x1={O_X} y1={O_Y} x2={Q1_X} y2={Q1_Y} className="proj-arrow proj-arrow--q1" markerEnd="url(#proj-arrow-accent)" />
          <line x1={O_X} y1={O_Y} x2={Q2_X} y2={Q2_Y} className="proj-arrow proj-arrow--q2" markerEnd="url(#proj-arrow-sig)" />
          <text x={Q1_X + 12} y={Q1_Y + 4} className="proj-vec-label proj-vec-label--accent">q₁</text>
          <text x={Q2_X - 12} y={Q2_Y - 6} textAnchor="end" className="proj-vec-label proj-vec-label--sig">q₂</text>
          <text x="56" y="452" className="proj-caption">分别除以自身长度：q₁ = v/√20，q₂ = r/√5，都落在单位圆上</text>
        </g>

        {/* 6 拍：结果——正交基下的正方形分解 */}
        <g className="proj-layer proj-layer--result" aria-hidden={!is("result")}>
          <circle cx={O_X} cy={O_Y} r={S} className="proj-unit-circle proj-unit-circle--soft" />
          <polygon points={`${O_X},${O_Y} ${P_X},${P_Y} ${U_X},${U_Y} ${R_X},${R_Y}`} className="proj-square" />
          <line x1={O_X} y1={O_Y} x2={P_X} y2={P_Y} className="proj-arrow proj-arrow--q1" markerEnd="url(#proj-arrow-accent)" />
          <line x1={O_X} y1={O_Y} x2={R_X} y2={R_Y} className="proj-arrow proj-arrow--q2" markerEnd="url(#proj-arrow-sig)" />
          <line x1={O_X} y1={O_Y} x2={U_X} y2={U_Y} className="proj-arrow proj-arrow--u-hot" markerEnd="url(#proj-arrow-ink)" />
          <text x={U_X + 10} y={U_Y - 8} className="proj-vec-label">u</text>
          <text x="238" y="370" className="proj-vec-label proj-vec-label--accent">√5 q₁</text>
          <text x="118" y="346" textAnchor="end" className="proj-vec-label proj-vec-label--sig">√5 q₂</text>
          <text x="56" y="452" className="proj-caption">u = √5 q₁ + √5 q₂：正交基下，投影系数就是坐标</text>
        </g>

        {/* 右侧读数面板 */}
        <rect x="478" y="64" width="206" height="372" rx="12" className="proj-card" />

        <g className="proj-panel-group proj-panel-group--vectors" aria-hidden={!is("vectors")}>
          <text x="492" y="94" className="proj-panel-title">两向量</text>
          <text x="492" y="113" className="proj-panel-sub">先固定 v，看 u 落在哪</text>
          <line x1="492" y1="126" x2="670" y2="126" className="proj-divider" />
          <text x="492" y="152" className="proj-panel-mono">v = (4, 2)</text>
          <text x="492" y="176" className="proj-panel-mono">u = (1, 3)</text>
          <text x="492" y="200" className="proj-panel-mono">u·v = 4 + 6 = 10</text>
          <text x="492" y="224" className="proj-panel-mono">‖v‖² = 16 + 4 = 20</text>
          <text x="492" y="248" className="proj-panel-mono">‖u‖² = 1 + 9 = 10</text>
          <line x1="492" y1="266" x2="670" y2="266" className="proj-divider" />
          <text x="492" y="290" className="proj-panel-text">u 沿 v 方向的分量</text>
          <text x="492" y="312" className="proj-panel-mono proj-panel-mono--hot">= (u·v / ‖v‖²) v</text>
          <text x="492" y="340" className="proj-panel-text">分母是 v 的长度的平方</text>
          <text x="492" y="364" className="proj-panel-note">点积给出“在 v 上有多长”</text>
          <text x="492" y="392" className="proj-panel-note">下一步：把这个影子画出来</text>
        </g>

        <g className="proj-panel-group proj-panel-group--project" aria-hidden={!is("project")}>
          <text x="492" y="94" className="proj-panel-title">投影</text>
          <text x="492" y="113" className="proj-panel-sub">沿 v 方向量出影子</text>
          <line x1="492" y1="126" x2="670" y2="126" className="proj-divider" />
          <text x="492" y="152" className="proj-panel-mono proj-panel-mono--hot">proj = (10/20)·v</text>
          <text x="492" y="176" className="proj-panel-mono proj-panel-mono--hot">     = ½·(4, 2)</text>
          <text x="492" y="200" className="proj-panel-mono proj-panel-mono--hot">     = (2, 1)</text>
          <line x1="492" y1="220" x2="670" y2="220" className="proj-divider" />
          <text x="492" y="244" className="proj-panel-text">投影点正好在 v 的中点</text>
          <text x="492" y="268" className="proj-panel-mono">u·v = 10，‖v‖² = 20</text>
          <text x="492" y="292" className="proj-panel-mono">u·v / ‖v‖ = 10/√20</text>
          <text x="492" y="316" className="proj-panel-mono">          ≈ 2.24</text>
          <text x="492" y="344" className="proj-panel-text">影子长度 = 投影系数 × ‖v‖</text>
          <text x="492" y="372" className="proj-panel-note">{"proj 是 u 在 span{v} 里最近的点"}</text>
          <text x="492" y="396" className="proj-panel-note">虚线是从 u 落到 v 上的垂线</text>
        </g>

        <g className="proj-panel-group proj-panel-group--residual" aria-hidden={!is("residual")}>
          <text x="492" y="94" className="proj-panel-title">残差</text>
          <text x="492" y="113" className="proj-panel-sub">u 减去影子，剩下多少？</text>
          <line x1="492" y1="126" x2="670" y2="126" className="proj-divider" />
          <text x="492" y="152" className="proj-panel-mono proj-panel-mono--hot">r = u − proj</text>
          <text x="492" y="176" className="proj-panel-mono proj-panel-mono--hot">  = (1, 3) − (2, 1)</text>
          <text x="492" y="200" className="proj-panel-mono proj-panel-mono--hot">  = (−1, 2)</text>
          <text x="492" y="226" className="proj-panel-mono">‖r‖ = √(1² + 2²)</text>
          <text x="492" y="250" className="proj-panel-mono">    = √5 ≈ 2.24</text>
          <line x1="492" y1="270" x2="670" y2="270" className="proj-divider" />
          <text x="492" y="294" className="proj-panel-text">u = proj + r：影子 + 残差</text>
          <text x="492" y="318" className="proj-panel-mono">proj = (2, 1)</text>
          <text x="492" y="342" className="proj-panel-mono">r = (−1, 2)</text>
          <text x="492" y="370" className="proj-panel-note">{"‖r‖ 就是 u 到 span{v} 的距离"}</text>
          <text x="492" y="394" className="proj-panel-note">换别的点都更远：这是最小误差</text>
        </g>

        <g className="proj-panel-group proj-panel-group--orthogonal" aria-hidden={!is("orthogonal")}>
          <text x="492" y="94" className="proj-panel-title">正交判定</text>
          <text x="492" y="113" className="proj-panel-sub">残差真的与 v 垂直吗？</text>
          <line x1="492" y1="126" x2="670" y2="126" className="proj-divider" />
          <text x="492" y="152" className="proj-panel-mono">r · v = (−1)(4) + (2)(2)</text>
          <text x="492" y="178" className="proj-panel-mono proj-panel-mono--hot">      = −4 + 4 = 0</text>
          <text x="492" y="204" className="proj-panel-mono proj-panel-mono--hot">⇒ r ⊥ v</text>
          <line x1="492" y1="224" x2="670" y2="224" className="proj-divider" />
          <text x="492" y="248" className="proj-panel-text">误差里不再含 v 的方向</text>
          <text x="492" y="272" className="proj-panel-text">所以投影点是最近点</text>
          <text x="492" y="300" className="proj-panel-mono">u = proj + r</text>
          <text x="492" y="324" className="proj-panel-mono">  = (2, 1) + (−1, 2)</text>
          <text x="492" y="352" className="proj-panel-note">直角记号标在投影点处</text>
          <text x="492" y="376" className="proj-panel-note">若 r·v ≠ 0，就还能再往 v 挪</text>
          <text x="492" y="400" className="proj-panel-note">直到误差不再含 v 的分量</text>
        </g>

        <g className="proj-panel-group proj-panel-group--normalize" aria-hidden={!is("normalize")}>
          <text x="492" y="94" className="proj-panel-title">单位化</text>
          <text x="492" y="113" className="proj-panel-sub">把两条轴的长度变成 1</text>
          <line x1="492" y1="126" x2="670" y2="126" className="proj-divider" />
          <text x="492" y="152" className="proj-panel-mono">‖v‖ = √20 ≈ 4.47</text>
          <text x="492" y="176" className="proj-panel-mono">q₁ = v/‖v‖</text>
          <text x="492" y="198" className="proj-panel-mono proj-panel-mono--hot">   = (0.894, 0.447)</text>
          <text x="492" y="224" className="proj-panel-mono">‖r‖ = √5 ≈ 2.24</text>
          <text x="492" y="248" className="proj-panel-mono">q₂ = r/‖r‖</text>
          <text x="492" y="270" className="proj-panel-mono proj-panel-mono--hot">   = (−0.447, 0.894)</text>
          <line x1="492" y1="290" x2="670" y2="290" className="proj-divider" />
          <text x="492" y="314" className="proj-panel-mono">q₁·q₂ = 0，长度都为 1</text>
          <text x="492" y="340" className="proj-panel-text">得到一组标准正交基</text>
          <text x="492" y="366" className="proj-panel-text">方向不变，只把尺子定成 1</text>
          <text x="492" y="394" className="proj-panel-note">分子分母同除一个正数，方向保留</text>
        </g>

        <g className="proj-panel-group proj-panel-group--result" aria-hidden={!is("result")}>
          <text x="492" y="94" className="proj-panel-title">结果</text>
          <text x="492" y="113" className="proj-panel-sub">Gram–Schmidt 的产物</text>
          <line x1="492" y1="126" x2="670" y2="126" className="proj-divider" />
          <text x="492" y="152" className="proj-panel-mono">q₁ = (0.894, 0.447)</text>
          <text x="492" y="176" className="proj-panel-mono">q₂ = (−0.447, 0.894)</text>
          <line x1="492" y1="194" x2="670" y2="194" className="proj-divider" />
          <text x="492" y="218" className="proj-panel-mono">u = (u·q₁)q₁ + (u·q₂)q₂</text>
          <text x="492" y="242" className="proj-panel-mono">u·q₁ = 10/√20 = √5</text>
          <text x="492" y="266" className="proj-panel-mono">u·q₂ = 5/√5 = √5</text>
          <text x="492" y="290" className="proj-panel-mono proj-panel-mono--hot">u = √5 q₁ + √5 q₂</text>
          <text x="492" y="314" className="proj-panel-mono">  ≈ 2.24 q₁ + 2.24 q₂</text>
          <line x1="492" y1="332" x2="670" y2="332" className="proj-divider" />
          <text x="492" y="356" className="proj-panel-text">正交基下，投影系数就是坐标</text>
          <text x="492" y="382" className="proj-panel-mono">Q = [q₁ q₂]</text>
          <text x="492" y="404" className="proj-panel-mono">u = Q · (√5, √5)</text>
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · v=(4,2)、u=(1,3) 的投影、残差与 Gram–Schmidt 单位化</p>
    </div>
  );
}
