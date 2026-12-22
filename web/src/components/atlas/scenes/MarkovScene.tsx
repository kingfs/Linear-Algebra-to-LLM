import type { SceneProps } from "./types";
import "./MarkovScene.css";

const CALLOUT: Record<string, [string, string]> = {
  states: ["状态", "把工单压成两个状态：P 处理中、W 待客户确认"],
  transition: ["转移", "每行和 = 1：从某状态出发，下一步一定落在某状态"],
  step: ["走一步", "π₁ = π₀P：新分布 = 旧分布按行加权混合"],
  iterate: ["迭代", "π_t = π₀Pᵗ：反复左乘，分布越来越像 π"],
  stationary: ["稳态", "πP = π：每个节点流入 = 流出，π = (2/3, 1/3)"],
  mixing: ["混合时间", "偏差按 |λ₂|ᵗ = 0.7ᵗ 衰减；约 10 天进入 ±1%"],
};

const HEADLINE: Record<string, string> = {
  states: "两个状态：P 处理中 / W 待客户确认",
  transition: "转移矩阵 P：每行和 = 1，行是「从谁出发」",
  step: "走一步：π₁ = π₀P（今天分布 × 转移矩阵）",
  iterate: "反复左乘：π_t = π₀Pᵗ 逼近稳态",
  stationary: "稳态 π = (2/3, 1/3)：流入 = 流出",
  mixing: "混合时间：偏差按 |λ₂|ᵗ = 0.7ᵗ 衰减",
};

/* 两状态工单链：P=[[0.9,0.1],[0.2,0.8]]，从 π₀=(1,0) 出发，πₜ(P)=2/3+(1/3)·0.7ᵗ。 */
const PI_STAR = 2 / 3;
const piP = (t: number) => PI_STAR + (0.7 ** t) / 3;

const CH_X0 = 442;
const CH_X1 = 666;
const CH_Y0 = 432;
const CH_TOP = 318;
const Y_MIN = 0.62;
const Y_MAX = 1.02;
const tx = (t: number) => CH_X0 + (t / 12) * (CH_X1 - CH_X0);
const vy = (v: number) => CH_Y0 - ((v - Y_MIN) / (Y_MAX - Y_MIN)) * (CH_Y0 - CH_TOP);

const CURVE_PTS = Array.from({ length: 13 }, (_, t) => `${tx(t).toFixed(1)},${vy(piP(t)).toFixed(1)}`).join(" ");
const Y_TICKS: [number, string][] = [
  [1.0, "1.0"],
  [0.8, "0.8"],
  [PI_STAR, "2/3"],
];

type MarkovFocus = {
  eq: string;
  title: string;
  p: number;
  pctP: string;
  pctW: string;
  note1: string;
  note2: string;
  dots: number[];
  dotLabel?: string;
};

const FOCUS: Record<string, MarkovFocus> = {
  states: {
    eq: "π₀ = (1, 0)",
    title: "起点分布 π₀",
    p: 1,
    pctP: "100%",
    pctW: "0%",
    note1: "π₀ = (1, 0)：今天从 P 出发",
    note2: "W 的 0.2 回流，把工单拉回 P",
    dots: [0],
    dotLabel: "1.00",
  },
  transition: {
    eq: "每行和 = 1",
    title: "起点分布 π₀",
    p: 1,
    pctP: "100%",
    pctW: "0%",
    note1: "从 P 出发：0.9 留 P、0.1 去 W",
    note2: "从 W 出发：0.2 回 P、0.8 留 W",
    dots: [0],
    dotLabel: "1.00",
  },
  step: {
    eq: "π₁ = π₀P",
    title: "走一步后的 π₁",
    p: piP(1),
    pctP: "90.0%",
    pctW: "10.0%",
    note1: "π₁(P) = 1×0.9 + 0×0.2 = 0.9",
    note2: "π₁(W) = 1×0.1 + 0×0.8 = 0.1",
    dots: [0, 1],
    dotLabel: "0.90",
  },
  iterate: {
    eq: "π_t = π₀Pᵗ",
    title: "第 5 步的 π₅",
    p: piP(5),
    pctP: "72.3%",
    pctW: "27.7%",
    note1: "π₂=(0.830, 0.170)，π₃=(0.781, 0.219)…",
    note2: "偏差按 0.7ᵗ 缩小，逐步贴近 π",
    dots: [0, 1, 2, 3, 4, 5],
    dotLabel: "0.72",
  },
  stationary: {
    eq: "πP = π",
    title: "稳态 π",
    p: PI_STAR,
    pctP: "66.7%",
    pctW: "33.3%",
    note1: "πP = π：流入每个节点的概率 = 流出",
    note2: "π = (2/3, 1/3)，与起点 π₀ 无关",
    dots: [],
  },
  mixing: {
    eq: "‖πₜ−π‖ ∝ 0.7ᵗ",
    title: "第 10 步的 π₁₀",
    p: piP(10),
    pctP: "67.6%",
    pctW: "32.4%",
    note1: "|πₜ(P)−2/3| = (1/3)·0.7ᵗ < 1%",
    note2: "t ≥ 10 天：上线 3 天评估还太早",
    dots: [10, 11, 12],
    dotLabel: "0.68",
  },
};

const CELLS: [number, number, string][] = [
  [0, 0, "0.9"],
  [0, 1, "0.1"],
  [1, 0, "0.2"],
  [1, 1, "0.8"],
];

export default function MarkovScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.states;
  const headline = HEADLINE[focus] || HEADLINE.states;
  const cfg = FOCUS[focus] || FOCUS.states;
  const is = (k: string) => focus === k;
  const startBadge = is("states") ? "起点" : "当前";
  const showStart = is("states") || is("transition") || is("step");

  const lastDot = cfg.dots.length ? cfg.dots[cfg.dots.length - 1] : -1;
  const dotLx = lastDot >= 0 ? tx(lastDot) : 0;
  const dotLy = lastDot >= 0 ? vy(cfg.p) : 0;
  const labelAnchorEnd = is("mixing");
  const labelX = dotLx + (is("mixing") ? -10 : is("states") || is("transition") ? 10 : 9);
  const labelY = is("states") || is("transition") ? dotLy + 20 : dotLy - 10;

  return (
    <div className={`scene scene--markov is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="马尔可夫链示意：两个状态 P 与 W 的转移概率；转移矩阵 P=[[0.9,0.1],[0.2,0.8]]；从 π₀=(1,0) 出发逐步左乘，πₜ(P) 收敛到 2/3；偏差按 0.7ᵗ 衰减，约 10 天进入 1%"
        className="scene-svg"
      >
        <title>马尔可夫链：状态、转移矩阵、迭代、稳态与混合时间</title>
        <defs>
          <marker id="mk-arrow-p" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="mk-arrow-w" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
        </defs>

        <text x="56" y="38" className="mk-headline">{headline}</text>
        <text x="680" y="38" className="mk-tag" textAnchor="end">|λ₂| = 0.7</text>

        {/* 状态图 */}
        <g className="mk-graph">
          <path d="M 99.1 143 C 46 122, 46 202, 99.1 181" className="mk-edge mk-edge--pp" markerEnd="url(#mk-arrow-p)" />
          <path d="M 324.9 143 C 378 122, 378 202, 324.9 181" className="mk-edge mk-edge--ww" markerEnd="url(#mk-arrow-w)" />
          <path d="M 166.4 145.9 Q 212 108 257.6 145.9" className="mk-edge mk-edge--pw" markerEnd="url(#mk-arrow-p)" />
          <path d="M 257.6 178.1 Q 212 216 166.4 178.1" className="mk-edge mk-edge--wp" markerEnd="url(#mk-arrow-w)" />

          <text x="60" y="124" className="mk-elabel mk-elabel--pp" textAnchor="middle">0.9</text>
          <text x="362" y="124" className="mk-elabel mk-elabel--ww" textAnchor="middle">0.8</text>
          <text x="212" y="118" className="mk-elabel mk-elabel--pw" textAnchor="middle">0.1</text>
          <text x="212" y="218" className="mk-elabel mk-elabel--wp" textAnchor="middle">0.2</text>

          <g className="mk-node mk-node--p">
            <circle cx="132" cy="162" r="38" />
            <text x="132" y="160" className="mk-node-key" textAnchor="middle">P</text>
            <text x="132" y="179" className="mk-node-name" textAnchor="middle">处理中</text>
          </g>
          <g className="mk-node mk-node--w">
            <circle cx="292" cy="162" r="38" />
            <text x="292" y="160" className="mk-node-key" textAnchor="middle">W</text>
            <text x="292" y="179" className="mk-node-name" textAnchor="middle">待确认</text>
          </g>

          {showStart ? (
            <g className="mk-start">
              <rect x="104" y="96" width="56" height="22" rx="11" />
              <text x="132" y="112" textAnchor="middle">{startBadge}</text>
            </g>
          ) : null}

          <g className="mk-balance" aria-hidden={!is("stationary")}>
            <rect x="138" y="232" width="148" height="24" rx="12" />
            <text x="212" y="248" textAnchor="middle">每个节点：流入 = 流出</text>
          </g>
        </g>

        {/* 转移矩阵面板 */}
        <g className="mk-matrix-panel">
          <rect x="390" y="58" width="290" height="190" rx="12" className="mk-panel-bg" />
          <text x="408" y="84" className="mk-panel-title">转移矩阵 P</text>
          <text x="408" y="103" className="mk-panel-sub">行 = 当前状态，列 = 下一状态</text>
          <text x="530" y="128" className="mk-axis-label" textAnchor="middle">到 P</text>
          <text x="590" y="128" className="mk-axis-label" textAnchor="middle">到 W</text>
          <text x="484" y="163" className="mk-axis-label" textAnchor="end">从 P</text>
          <text x="484" y="205" className="mk-axis-label" textAnchor="end">从 W</text>
          {CELLS.map(([r, c, v]) => (
            <g key={`${r}-${c}`} className={`mk-cell mk-cell--${r}${c}`}>
              <rect x={502 + c * 60} y={138 + r * 42} width="56" height="38" rx="6" />
              <text x={530 + c * 60} y={163 + r * 42} textAnchor="middle">{v}</text>
            </g>
          ))}
          <text x="560" y="240" className="mk-eq" textAnchor="middle">{cfg.eq}</text>
        </g>

        {/* 分布条 */}
        <g className="mk-bars">
          <text x="58" y="288" className="mk-bars-title">{cfg.title}</text>
          <g className="mk-target" aria-hidden={!["iterate", "stationary", "mixing"].includes(focus)}>
            <line x1="234.7" y1="304" x2="234.7" y2="394" />
            <text x="234.7" y="302" textAnchor="middle">稳态 2/3</text>
          </g>
          <text x="62" y="336" className="mk-bar-key mk-bar-key--p">P</text>
          <rect x="88" y="318" width="220" height="24" rx="6" className="mk-track" />
          <rect x="88" y="318" width={Math.max(cfg.p * 220, 6)} height="24" rx="6" className="mk-fill mk-fill--p" />
          <text x="318" y="335" className="mk-val">{cfg.pctP}</text>
          <text x="62" y="378" className="mk-bar-key mk-bar-key--w">W</text>
          <rect x="88" y="360" width="220" height="24" rx="6" className="mk-track" />
          <rect x="88" y="360" width={Math.max((1 - cfg.p) * 220, 6)} height="24" rx="6" className="mk-fill mk-fill--w" />
          <text x="318" y="377" className="mk-val">{cfg.pctW}</text>
          <text x="58" y="416" className="mk-note mk-note--1">{cfg.note1}</text>
          <text x="58" y="438" className="mk-note mk-note--2">{cfg.note2}</text>
        </g>

        {/* π_t 收敛图 */}
        <g className="mk-chart">
          <rect x="390" y="276" width="290" height="176" rx="12" className="mk-panel-bg" />
          <text x="408" y="300" className="mk-panel-title">π_t(P) 沿 0.7ᵗ 收敛到 2/3</text>
          <line x1="438" y1="432" x2="666" y2="432" className="mk-chart-axis" />
          <line x1="438" y1="318" x2="438" y2="436" className="mk-chart-axis" />
          {Y_TICKS.map(([v, label]) => (
            <g key={label}>
              <line x1="442" y1={vy(v)} x2="666" y2={vy(v)} className={label === "2/3" ? "mk-asym" : "mk-gridline"} />
              <text x="432" y={vy(v) + 4} className="mk-tick" textAnchor="end">{label}</text>
            </g>
          ))}
          {[0, 3, 6, 9, 12].map((t) => (
            <text key={t} x={tx(t)} y="447" className="mk-tick" textAnchor={t === 12 ? "end" : "middle"}>
              {t === 12 ? "12 天" : String(t)}
            </text>
          ))}

          <g className="mk-band" aria-hidden={!is("mixing")}>
            <rect x="442" y={vy(PI_STAR + 0.01)} width="224" height={vy(PI_STAR - 0.01) - vy(PI_STAR + 0.01)} />
            <text x="446" y={vy(PI_STAR + 0.01) - 4} className="mk-band-label">±1% 带</text>
          </g>
          <g className="mk-t10" aria-hidden={!is("mixing")}>
            <line x1={tx(10)} y1="338" x2={tx(10)} y2="432" />
            <text x={tx(10) - 7} y="334" textAnchor="end">10 天</text>
          </g>

          <polyline points={CURVE_PTS} className="mk-curve" />
          {Array.from({ length: 13 }, (_, t) => {
            const on = cfg.dots.includes(t);
            return (
              <circle
                key={t}
                cx={tx(t)}
                cy={vy(piP(t))}
                r={on ? 4.4 : 2.4}
                className={on ? "mk-dot mk-dot--on" : "mk-dot"}
              />
            );
          })}
          {cfg.dotLabel ? (
            <text x={labelX} y={labelY} className="mk-dot-label" textAnchor={labelAnchorEnd ? "end" : "start"}>
              {cfg.dotLabel}
            </text>
          ) : null}
          <circle cx="660" cy={vy(PI_STAR)} r="5.5" className="mk-star" aria-hidden={!is("stationary")} />
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 两状态工单链：P=[[0.9,0.1],[0.2,0.8]]，π=(2/3,1/3)</p>
    </div>
  );
}
