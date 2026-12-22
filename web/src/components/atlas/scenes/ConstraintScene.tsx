import type { SceneProps } from "./types";
import "./ConstraintScene.css";

const CALLOUT: Record<string, [string, string]> = {
  landscape: ["地形", "f = x²+y² 的等高线是同心圆；无约束最低点在原点"],
  constraint: ["约束", "x+y ≥ 1 把可行域切到直线右上侧：原点不可行"],
  tangent: ["相切", "等高线与约束线相切：沿边界走，f 不再下降"],
  kkt: ["KKT", "最优点处 ∇f + μ∇h = 0：梯度被约束法向顶住"],
  optimum: ["最优点", "x* = (1/2, 1/2)，f* = 1/2，乘子 μ* = 1"],
  sensitivity: ["敏感度", "μ = dp*/db：b 每加 1 单位，最优值增约 1"],
};

const HEADLINE: Record<string, string> = {
  landscape: "先看地形：f = x² + y² 的等高线是一圈圈同心圆",
  constraint: "加上约束 x + y ≥ 1：可行域只剩直线右上侧",
  tangent: "等高线与约束线相切：切点就是约束下的最低点",
  kkt: "KKT：可行方向变少，∇f 由约束法向抵消",
  optimum: "最优点 x* = (1/2, 1/2)：原点到边界的最近点",
  sensitivity: "灵敏度：乘子 μ 是约束右端 b 的影子价格",
};

const PANEL: Record<string, [string, boolean?][]> = {
  landscape: [
    ["等高线 = f 的等值线"],
    ["无约束最优：(0, 0)"],
    ["f(0, 0) = 0", true],
    ["但 (0, 0) 在可行域外"],
    ["先记住这片地形"],
  ],
  constraint: [
    ["可行域：x + y ≥ 1", true],
    ["边界：x + y = 1", true],
    ["原点不可行"],
    ["目标：在可行域里"],
    ["找 f 的最小值"],
  ],
  tangent: [
    ["等高线 f = 1/2", true],
    ["圆心 (0,0)，半径 1/√2"],
    ["与边界相切于"],
    ["(1/2, 1/2)", true],
    ["切点处：沿切线 f 不变"],
    ["沿边界走 f 不再降"],
  ],
  kkt: [
    ["L = f + μh", true],
    ["h = 1 − x − y ≤ 0", true],
    ["∇f + μ∇h = 0", true],
    ["μ ≥ 0, h ≤ 0, μh = 0", true],
    ["本例：μ = 1, h = 0", true],
    ["约束起作用（active）"],
  ],
  optimum: [
    ["x* = (1/2, 1/2)", true],
    ["f* = 1/2", true],
    ["μ* = 1", true],
    ["原点 (0, 0) 不可行"],
    ["x* 是原点在边界上"],
    ["的最近点，距离 1/√2"],
  ],
  sensitivity: [
    ["x + y ≥ b 的最优值"],
    ["p*(b) = b²/2", true],
    ["dp*/db = b = μ*", true],
    ["b = 1 时斜率 = 1", true],
    ["b: 1 → 1.2", true],
    ["p*: 0.50 → 0.72", true],
  ],
};

const NOTE: Record<string, [string, string[]]> = {
  landscape: ["接下来", ["加约束 x + y ≥ 1", "看可行域如何切掉原点", "最优点也被迫搬家"]],
  constraint: ["几何读法", ["约束线把平面切成两半", "只有右上方可行", "原点被挡在边界外"]],
  tangent: ["为什么是切点", ["若等高线斜穿过边界", "沿边界还能往更低处走", "直到等高线与边界相切"]],
  kkt: ["为什么能扔 92%", ["SVM 的 12 万条约束", "仅约 8% 乘子 > 0", "其余互补松弛 ⇒ 乘子 = 0"]],
  optimum: ["乘子 λ / μ 是什么", ["它不是约束本身的值", "而是放松约束的", "影子价格（敏感度）"]],
  sensitivity: ["RLHF 里的同一个 β", ["KL 约束 ≤ ε", "β = 每单位 KL 换的奖励", "调 β 比调 ε 更好扫"]],
};

/* 问题：min x²+y² s.t. x+y ≥ 1；最优 x*=(1/2,1/2)，f*=1/2，μ*=1。 */
const OX = 200;
const OY = 330;
const U = 110;
const px = (x: number) => OX + x * U;
const py = (y: number) => OY - y * U;

const XS = px(0.5);
const YS = py(0.5);
const CONTOURS = [0.25, 0.5, 1, 1.6, 2.5, 3.6].map((c) => Math.sqrt(c) * U);
const HL_R = Math.sqrt(0.5) * U;

const bX = (b: number) => 88 + ((b - 0.6) / 0.9) * 130;
const pY = (p: number) => 426 - p * 54;
const CURVE_PTS = Array.from({ length: 16 }, (_, k) => {
  const b = 0.62 + (0.74 * k) / 15;
  return `${bX(b).toFixed(1)},${pY((b * b) / 2).toFixed(1)}`;
}).join(" ");

export default function ConstraintScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.landscape;
  const headline = HEADLINE[focus] || HEADLINE.landscape;
  const lines = PANEL[focus] || PANEL.landscape;
  const note = NOTE[focus] || NOTE.landscape;
  const originNote =
    focus === "landscape"
      ? "无约束最优 (0,0)"
      : ["constraint", "tangent", "kkt", "optimum"].includes(focus)
        ? "原点：不可行"
        : "";
  const is = (k: string) => focus === k;

  return (
    <div className={`scene scene--constraint is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="约束优化示意：f=x²+y² 的等高线；约束 x+y≥1 的可行域与边界；等高线与边界相切于 (1/2,1/2)；KKT 条件 ∇f+μ∇h=0；最优点与约束右端 b 的灵敏度"
        className="scene-svg"
      >
        <title>约束优化：等高线、约束、相切、KKT、最优点与灵敏度</title>
        <defs>
          <marker id="cst-arrow-sig" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="cst-arrow-acc" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <clipPath id="cst-clip">
            <rect x="56" y="58" width="408" height="392" rx="10" />
          </clipPath>
        </defs>

        <text x="58" y="38" className="cst-headline">{headline}</text>
        <text x="680" y="38" className="cst-tag" textAnchor="end">min f s.t. x + y ≥ b</text>

        {/* 坐标轴 */}
        <g className="cst-grid" aria-hidden="true">
          <line x1="56" y1="330" x2="464" y2="330" className="cst-axis" />
          <line x1="200" y1="58" x2="200" y2="450" className="cst-axis" />
        </g>
        <text x="456" y="320" className="cst-axis-label" textAnchor="end" aria-hidden="true">x</text>
        <text x="210" y="74" className="cst-axis-label" aria-hidden="true">y</text>

        {/* 可行域与等高线 */}
        <g clipPath="url(#cst-clip)">
          <polygon points="56,58 464,58 464,450 430,450 56,76" className="cst-feasible" aria-hidden="true" />
          <g className="cst-contours" aria-hidden="true">
            {CONTOURS.map((r) => (
              <circle key={r} cx={OX} cy={OY} r={r} className="cst-contour" />
            ))}
          </g>
          <g className="cst-boundary" aria-hidden={!["constraint", "tangent", "kkt", "optimum", "sensitivity"].includes(focus)}>
            <line x1="56" y1="76" x2="430" y2="450" className="cst-boundary-line" />
          </g>
        </g>

        {/* 约束相关标签 */}
        <g className="cst-constraint-layer" aria-hidden={!["constraint", "tangent", "kkt", "optimum", "sensitivity"].includes(focus)}>
          <text x="94" y="100" className="cst-line-label cst-line-label--base">x + y = 1</text>
          <text x="292" y="94" className="cst-feasible-label">可行域 x + y ≥ 1</text>
        </g>

        {/* 目标等高线高亮：f = 1/2 */}
        <circle
          cx={OX}
          cy={OY}
          r={HL_R}
          className="cst-contour-hl"
          aria-hidden={!["tangent", "kkt", "optimum"].includes(focus)}
        />

        {/* 无约束最优点 */}
        <g className="cst-origin" aria-hidden={false}>
          <circle cx={OX} cy={OY} r="16" className="cst-origin-glow" aria-hidden="true" />
          <circle cx={OX} cy={OY} r="5.5" className="cst-origin-dot" />
          <text x="180" y="354" className="cst-origin-o">O</text>
          {originNote ? (
            <text x="216" y="356" className="cst-origin-note">{originNote}</text>
          ) : null}
        </g>

        {/* 相切视角：沿边界下降、切线、直角标记 */}
        <g className="cst-tangent" aria-hidden={!is("tangent")}>
          <circle cx="134" cy="154" r="4.5" className="cst-a-dot" />
          <text x="116" y="144" className="cst-note-text">A</text>
          <line x1="144" y1="164" x2="208" y2="228" className="cst-walk-arrow" markerEnd="url(#cst-arrow-sig)" />
          <text x="68" y="196" className="cst-note-text">沿边界走，f 下降 ↓</text>
          <line x1="205" y1="225" x2="305" y2="325" className="cst-tangent-line" />
          <path d="M 263.5 283.5 L 270.6 276.4 L 262.1 267.9" className="cst-right-angle" />
          <text x="300" y="344" className="cst-note-text">切线方向 (1, −1)</text>
        </g>

        {/* 梯度：∇f 与 ∇h */}
        <g className="cst-grad-f" aria-hidden={!["tangent", "kkt"].includes(focus)}>
          <line x1={XS} y1={YS} x2="315" y2="215" className="cst-grad-arrow" markerEnd="url(#cst-arrow-sig)" />
          <text x="300" y="203" className="cst-grad-label">∇f = (1, 1)</text>
        </g>
        <g className="cst-grad-h" aria-hidden={!is("kkt")}>
          <line x1={XS} y1={YS} x2="211" y2="319" className="cst-grad-arrow cst-grad-arrow--acc" markerEnd="url(#cst-arrow-acc)" />
          <text x="188" y="306" className="cst-grad-label cst-grad-label--acc" textAnchor="end">∇h = (−1, −1)</text>
        </g>

        {/* 最优点标记 */}
        <g className="cst-xstar" aria-hidden={!["tangent", "kkt", "optimum", "sensitivity"].includes(focus)}>
          <circle cx={XS} cy={YS} r="13" className="cst-opt-ring" aria-hidden="true" />
          <circle cx={XS} cy={YS} r="6" className="cst-opt-dot" />
        </g>
        <g className="cst-opt-extra cst-opt-extra--optimum" aria-hidden={!is("optimum")}>
          <line x1="284" y1="258" x2="265" y2="272" className="cst-badge-line" />
          <rect x="282" y="230" width="124" height="30" rx="8" className="cst-badge" />
          <text x="344" y="250" className="cst-badge-text" textAnchor="middle">x* = (1/2, 1/2)</text>
          <line x1={OX} y1={OY} x2={XS} y2={YS} className="cst-dist-line" />
          <text x="240" y="312" className="cst-note-text">d = 1/√2</text>
        </g>
        <g className="cst-opt-extra cst-opt-extra--kkt" aria-hidden={!is("kkt")}>
          <text x="328" y="250" className="cst-note-text">∇f = −μ∇h</text>
        </g>

        {/* 灵敏度：移动约束 b */}
        <g className="cst-sens" aria-hidden={!is("sensitivity")}>
          <line x1="57" y1="99" x2="409" y2="451" className="cst-line-b08" />
          <line x1="57" y1="55" x2="453" y2="451" className="cst-line-b12" />
          <g transform="rotate(45 292 334)">
            <rect x="288" y="317" width="58" height="18" rx="6" className="cst-sens-pill cst-sens-pill--acc" />
            <text x="296" y="330" className="cst-sens-label cst-sens-label--acc">b = 0.8</text>
          </g>
          <g transform="rotate(45 300 298)">
            <rect x="296" y="281" width="58" height="18" rx="6" className="cst-sens-pill cst-sens-pill--sig" />
            <text x="304" y="294" className="cst-sens-label cst-sens-label--sig">b = 1.2</text>
          </g>
          <g transform="rotate(45 352 372)">
            <rect x="348" y="355" width="58" height="18" rx="6" className="cst-sens-pill cst-sens-pill--base" />
            <text x="356" y="368" className="cst-sens-label cst-sens-label--base">b = 1</text>
          </g>
          <circle cx={px(0.4)} cy={py(0.4)} r="5" className="cst-pt-b08" />
          <circle cx={px(0.6)} cy={py(0.6)} r="5" className="cst-pt-b12" />
          <line x1="230" y1="300" x2="278" y2="252" className="cst-sens-arrow" markerEnd="url(#cst-arrow-sig)" />
          <text x="286" y="250" className="cst-note-text">b ↑</text>
        </g>

        {/* p*(b) 小图 */}
        <g className="cst-mini" aria-hidden={!is("sensitivity")}>
          <rect x="64" y="342" width="170" height="106" rx="10" className="cst-mini-bg" />
          <text x="76" y="361" className="cst-mini-title">p*(b) = b² / 2</text>
          <line x1="88" y1="426" x2="220" y2="426" className="cst-mini-axis" />
          <line x1="88" y1="426" x2="88" y2="370" className="cst-mini-axis" />
          <polyline points={CURVE_PTS} className="cst-curve" />
          <line x1={bX(0.8)} y1={pY(0.3)} x2={bX(1.2)} y2={pY(0.7)} className="cst-mini-tangent" />
          <circle cx={bX(0.8)} cy={pY(0.32)} r="3.5" className="cst-pt-b08" />
          <circle cx={bX(1)} cy={pY(0.5)} r="4" className="cst-opt-dot" />
          <circle cx={bX(1.2)} cy={pY(0.72)} r="3.5" className="cst-pt-b12" />
          <text x={bX(0.8)} y="440" className="cst-mini-tick" textAnchor="middle">0.8</text>
          <text x={bX(1)} y="440" className="cst-mini-tick" textAnchor="middle">1</text>
          <text x={bX(1.2)} y="440" className="cst-mini-tick" textAnchor="middle">1.2</text>
          <text x="224" y="430" className="cst-mini-tick">b</text>
          <text x="72" y="376" className="cst-mini-tick">p*</text>
        </g>

        {/* 右侧说明面板 */}
        <g className="cst-panel">
          <rect x="482" y="56" width="198" height="394" rx="12" className="cst-panel-bg" />
          <text x="498" y="80" className="cst-panel-kicker">约束优化 · LAGRANGE</text>
          <text x="498" y="104" className="cst-panel-formula">min f(x,y) = x² + y²</text>
          <text x="498" y="124" className="cst-panel-formula cst-panel-formula--soft">s.t. x + y ≥ 1</text>
          <line x1="498" y1="136" x2="664" y2="136" className="cst-panel-divider" />
          {lines.map(([t, mono], i) => (
            <text key={`${t}-${i}`} x="498" y={160 + i * 22} className={mono ? "cst-p-line cst-p-mono" : "cst-p-line"}>
              {t}
            </text>
          ))}
          <rect x="498" y="308" width="166" height="120" rx="10" className="cst-note-bg" />
          <text x="510" y="330" className="cst-note-title">{note[0]}</text>
          {note[1].map((t, i) => (
            <text key={`${t}-${i}`} x="510" y={356 + i * 24} className="cst-note-line">{t}</text>
          ))}
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · min x²+y² s.t. x+y≥1：等高线、相切、KKT 与影子价格</p>
    </div>
  );
}
