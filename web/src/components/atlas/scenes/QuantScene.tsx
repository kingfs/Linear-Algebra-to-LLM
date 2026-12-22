import type { SceneProps } from "./types";
import "./QuantScene.css";

const CALLOUT: Record<string, [string, string]> = {
  float: ["浮点权重", "fp16 每权重 16 bit：连续取值、间距随指数变化；7B 权重约 14 GB"],
  scale: ["定步长", "4-bit 对称：s = max|x| / 7；整个矩阵共用一个 s，刻度间距就是 s"],
  quantize: ["量化", "q = round(x / s)：每个值吸到最近的整数刻度，再用 4 bit 存"],
  dequantize: ["反量化", "x̂ = s · q：用时把整数乘回步长，值只能落在网格点上"],
  error: ["误差", "|x̂ − x| ≤ s/2 ≈ 0.071；小值相对误差更大，0.10 的误差已达 43%"],
  block: ["分块缩放", "每块 / 每通道用自己的 s，小值不被大值抹平；代价是元数据变多"],
};

type Sample = {
  x: number;
  label: string;
  ratio: string;
  q: number;
  qLabel: string;
  xhat: string;
  errLabel: string;
  errValue: number;
};

const SAMPLES: Sample[] = [
  { x: -1, label: "−1.00", ratio: "−7.00", q: -7, qLabel: "−7", xhat: "−1.000", errLabel: "0", errValue: 0 },
  { x: -0.62, label: "−0.62", ratio: "−4.34", q: -4, qLabel: "−4", xhat: "−0.571", errLabel: "0.049", errValue: 0.048571 },
  { x: 0.1, label: "0.10", ratio: "0.70", q: 1, qLabel: "1", xhat: "0.143", errLabel: "0.043", errValue: 0.042857 },
  { x: 0.37, label: "0.37", ratio: "2.59", q: 3, qLabel: "3", xhat: "0.429", errLabel: "0.059", errValue: 0.058571 },
  { x: 1, label: "1.00", ratio: "7.00", q: 7, qLabel: "7", xhat: "1.000", errLabel: "0", errValue: 0 },
];

const TICKS = Array.from({ length: 15 }, (_, i) => i - 7);
const X = (v: number) => 370 + v * 280;
const TICK = (q: number) => 370 + q * 40;
const qLabel = (q: number) => (q < 0 ? `−${Math.abs(q)}` : String(q));
const MAX_ERR = 1 / 14;

export default function QuantScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.float;
  return (
    <div className={`scene scene--quant is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="量化示意：浮点连续值、4-bit 整数网格、量化与反量化、误差上界与分块缩放"
        className="scene-svg"
      >
        <title>量化：步长、整数网格、反量化、误差与分块缩放</title>
        <defs>
          <marker id="q-arrow-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
        </defs>

        <g className="q-head">
          <text x="44" y="48" className="q-title">量化：用 4-bit 整数 + 缩放因子近似浮点</text>
          <text x="678" y="48" textAnchor="end" className="q-kicker">对称量化 · q ∈ [−8, 7]</text>
        </g>

        {/* 存储位宽：fp16 16 bit ↔ int4 4 bit + s */}
        <g className="q-bits-float">
          <text x="44" y="86" className="q-bits-label">fp16：16 bit / 权重</text>
          {Array.from({ length: 16 }, (_, i) => (
            <rect key={`b16-${i}`} x={180 + i * 12} y="68" width="9" height="18" rx="2" className="q-bit-cell" />
          ))}
          <text x="676" y="86" textAnchor="end" className="q-bits-mem">7B 权重 ≈ 14 GB</text>
        </g>
        <g className="q-bits-int4">
          <text x="44" y="86" className="q-bits-label">int4：4 bit / 权重 + 每块一个 s</text>
          {Array.from({ length: 4 }, (_, i) => (
            <rect key={`b4-${i}`} x={300 + i * 14} y="68" width="11" height="18" rx="2" className="q-bit-cell q-bit-cell--int4" />
          ))}
          <text x="676" y="86" textAnchor="end" className="q-bits-mem">7B 权重 ≈ 3.5 GB</text>
        </g>

        {/* 量程括号：max|x| = 1.00 */}
        <g className="q-range">
          <line x1="90" y1="122" x2="650" y2="122" className="q-range-line" />
          <line x1="90" y1="116" x2="90" y2="128" className="q-range-line" />
          <line x1="650" y1="116" x2="650" y2="128" className="q-range-line" />
          <text x="370" y="110" textAnchor="middle" className="q-range-label">量程 max|x| = 1.00</text>
        </g>

        {/* 数轴与原始浮点样本 */}
        <g className="q-ruler">
          <line x1="68" y1="214" x2="672" y2="214" className="q-axis" />
          {SAMPLES.map((s) => (
            <g key={`x-${s.q}`}>
              <circle cx={X(s.x)} cy="172" r="5.5" className="q-x-dot" />
              <text x={X(s.x)} y="150" textAnchor="middle" className="q-x-label">{s.label}</text>
            </g>
          ))}
        </g>

        {/* 整数刻度网格 */}
        <g className="q-grid">
          {TICKS.map((q) => (
            <g key={`tick-${q}`}>
              <line x1={TICK(q)} y1="214" x2={TICK(q)} y2="226" className="q-tick" />
              <text x={TICK(q)} y="242" textAnchor="middle" className={`q-grid-label${q === 0 ? " q-grid-label--zero" : ""}`}>{qLabel(q)}</text>
            </g>
          ))}
        </g>

        {/* 最近刻度吸附 */}
        <g className="q-snap">
          {SAMPLES.map((s) => (
            <line key={`snap-${s.q}`} x1={X(s.x)} y1="180" x2={TICK(s.q)} y2="206" className="q-snap-arrow" markerEnd="url(#q-arrow-s)" />
          ))}
        </g>

        {/* 反量化后的点：落在刻度上 */}
        <g className="q-xhat">
          {SAMPLES.map((s) => (
            <circle key={`xhat-${s.q}`} cx={TICK(s.q)} cy="214" r="5.5" className="q-xhat-dot" />
          ))}
        </g>

        {/* 误差段：|x̂ − x| */}
        <g className="q-err-hl">
          {SAMPLES.filter((s) => s.errValue > 0).map((s) => (
            <g key={`err-${s.q}`}>
              <line x1={X(s.x)} y1="214" x2={TICK(s.q)} y2="214" className="q-err-seg" />
              <text x={(X(s.x) + TICK(s.q)) / 2} y="198" textAnchor="middle" className="q-err-label">{s.errLabel}</text>
            </g>
          ))}
        </g>

        {/* 步长括号：相邻两个刻度之间的距离 */}
        <g className="q-s-bracket">
          <line x1="370" y1="256" x2="410" y2="256" className="q-s-line" />
          <line x1="370" y1="251" x2="370" y2="261" className="q-s-line" />
          <line x1="410" y1="251" x2="410" y2="261" className="q-s-line" />
          <text x="390" y="278" textAnchor="middle" className="q-s-label">s = 1/7 ≈ 0.143</text>
        </g>

        {/* 面板 1：浮点 */}
        <g className="q-sheet q-sheet--float">
          <rect x="44" y="286" width="634" height="166" rx="10" className="q-sheet-bg" />
          <text x="62" y="314" className="q-sheet-title">浮点：连续取值，fp16 每个权重 16 bit</text>
          <text x="62" y="338" className="q-sheet-sub">没有固定刻度：相邻可表示数的间距随指数变化；7B 权重约 14 GB</text>
          <text x="62" y="364" className="q-note">fp16 的位布局：符号 1 · 指数 5 · 尾数 10</text>
          <rect x="62" y="374" width="80" height="34" rx="6" className="q-layout q-layout--sign" />
          <text x="102" y="395" textAnchor="middle" className="q-layout-text">符号 1</text>
          <rect x="150" y="374" width="170" height="34" rx="6" className="q-layout q-layout--exp" />
          <text x="235" y="395" textAnchor="middle" className="q-layout-text">指数 5</text>
          <rect x="328" y="374" width="300" height="34" rx="6" className="q-layout q-layout--mant" />
          <text x="478" y="395" textAnchor="middle" className="q-layout-text">尾数 10</text>
          <text x="62" y="434" className="q-note">连续值仍要舍入到 fp16 可表示的数；量化则把刻度换成等距整数网格</text>
        </g>

        {/* 面板 2：定步长 */}
        <g className="q-sheet q-sheet--scale">
          <rect x="44" y="286" width="634" height="166" rx="10" className="q-sheet-bg" />
          <text x="62" y="314" className="q-sheet-title">定步长：全矩阵共用一个 s（4-bit 对称）</text>
          <text x="62" y="338" className="q-sheet-sub">步长 = 量程 ÷ 刻度数；整数范围 q ∈ [−8, 7]，0 精确落在刻度 0 上</text>
          <rect x="62" y="352" width="286" height="76" rx="8" className="q-formula-card" />
          <text x="78" y="378" className="q-mono-sm">max|x| = 1.00 · 2^(4−1) − 1 = 7</text>
          <text x="78" y="410" className="q-formula-big">s = 1.00 / 7 ≈ 0.1429</text>
          <text x="390" y="366" textAnchor="middle" className="q-note">相邻刻度 = s</text>
          <line x1="396" y1="374" x2="468" y2="374" className="q-s-line" />
          <line x1="396" y1="369" x2="396" y2="379" className="q-s-line" />
          <line x1="468" y1="369" x2="468" y2="379" className="q-s-line" />
          <line x1="384" y1="392" x2="636" y2="392" className="q-zoom-axis" />
          {[0, 1, 2, 3].map((q) => (
            <g key={`zoom-${q}`}>
              <line x1={TICK(q) + 20} y1="384" x2={TICK(q) + 20} y2="400" className="q-tick" />
              <text x={TICK(q) + 20} y="416" textAnchor="middle" className="q-grid-label">{q}</text>
            </g>
          ))}
          <text x="376" y="440" className="q-note">同一把尺子：每个值都吸到最近的整数刻度</text>
        </g>

        {/* 面板 3：量化 */}
        <g className="q-sheet q-sheet--quantize">
          <rect x="44" y="286" width="634" height="166" rx="10" className="q-sheet-bg" />
          <text x="62" y="312" className="q-sheet-title">量化：q = round(x / s)，再截断到 [−8, 7]</text>
          <text x="62" y="334" className="q-col-head">x</text>
          <text x="150" y="334" className="q-col-head">x / s</text>
          <text x="261" y="334" textAnchor="middle" className="q-col-head">q</text>
          <line x1="62" y1="342" x2="300" y2="342" className="q-rule" />
          {SAMPLES.map((s, i) => {
            const y = 360 + i * 19;
            return (
              <g key={`qrow-${s.q}`}>
                <text x="62" y={y} className="q-mono-sm">{s.label}</text>
                <text x="150" y={y} className="q-mono-sm">{s.ratio}</text>
                <rect x="242" y={y - 12} width="38" height="17" rx="4" className="q-qbox" />
                <text x="261" y={y} textAnchor="middle" className="q-qval">{s.qLabel}</text>
              </g>
            );
          })}
          <line x1="316" y1="326" x2="316" y2="444" className="q-rule" />
          <text x="336" y="360" className="q-note">0.37 / 0.143 ≈ 2.59 → q = 3</text>
          <text x="336" y="386" className="q-note">round 取最近整数：误差最多半个刻度</text>
          <text x="336" y="412" className="q-note">每个 q 用 4 bit 存（−8…7）</text>
          <text x="336" y="438" className="q-note">存储：16 bit → 4 bit，权重省 4 倍</text>
        </g>

        {/* 面板 4：反量化 */}
        <g className="q-sheet q-sheet--dequantize">
          <rect x="44" y="286" width="634" height="166" rx="10" className="q-sheet-bg" />
          <text x="62" y="312" className="q-sheet-title">反量化：x̂ = s · q，把整数乘回步长</text>
          <text x="81" y="334" textAnchor="middle" className="q-col-head">q</text>
          <text x="122" y="334" className="q-col-head">× s</text>
          <text x="270" y="334" className="q-col-head">x̂</text>
          <line x1="62" y1="342" x2="320" y2="342" className="q-rule" />
          {SAMPLES.map((s, i) => {
            const y = 360 + i * 19;
            return (
              <g key={`dqrow-${s.q}`}>
                <rect x="62" y={y - 12} width="38" height="17" rx="4" className="q-qbox" />
                <text x="81" y={y} textAnchor="middle" className="q-qval">{s.qLabel}</text>
                <text x="122" y={y} className="q-mono-sm">× 0.1429</text>
                <text x="270" y={y} className="q-xhat-val">{s.xhat}</text>
              </g>
            );
          })}
          <line x1="316" y1="326" x2="316" y2="444" className="q-rule" />
          <text x="336" y="360" className="q-note">x̂ 只能落在刻度 q·s 上</text>
          <text x="336" y="386" className="q-note">推理时边读 4-bit 边反量化</text>
          <text x="336" y="412" className="q-note">存储仍是 4 bit，用时才乘回 s</text>
          <text x="336" y="438" className="q-note">回到浮点坐标，但值已被网格吸住</text>
        </g>

        {/* 面板 5：误差 */}
        <g className="q-sheet q-sheet--error">
          <rect x="44" y="286" width="634" height="166" rx="10" className="q-sheet-bg" />
          <text x="62" y="312" className="q-sheet-title">误差：|x̂ − x| ≤ s/2 ≈ 0.071，相对误差看 |x|</text>
          <text x="62" y="334" className="q-col-head">样本 x</text>
          <text x="150" y="334" className="q-col-head">|x̂ − x|</text>
          {SAMPLES.map((s, i) => {
            const cy = 358 + i * 19;
            const w = Math.round((s.errValue / MAX_ERR) * 300);
            return (
              <g key={`erow-${s.q}`}>
                <text x="62" y={cy + 4} className="q-mono-sm">{s.label}</text>
                <rect x="150" y={cy - 9} width="300" height="11" rx="5" className="q-err-track" />
                {w > 0 && <rect x="150" y={cy - 9} width={w} height="11" rx="5" className="q-err-fill" />}
                <text x={156 + w} y={cy + 4} className="q-err-value">{s.errLabel}</text>
              </g>
            );
          })}
          <line x1="450" y1="336" x2="450" y2="442" className="q-bound-line" />
          <text x="458" y="348" className="q-bound-label">s/2 ≈ 0.071</text>
          <text x="524" y="362" className="q-note">最大误差 0.059 ≤ 0.071</text>
          <text x="524" y="386" className="q-note">0.37 已接近上界</text>
          <text x="524" y="410" className="q-note">0.10 相对误差 ≈ 43%</text>
          <text x="524" y="434" className="q-note">小值更吃亏</text>
        </g>

        {/* 面板 6：分块 / 分组缩放 */}
        <g className="q-sheet q-sheet--block">
          <rect x="44" y="286" width="634" height="166" rx="10" className="q-sheet-bg" />
          <text x="62" y="312" className="q-sheet-title">分块 / 分组：每块用自己的 s，小值才不被抹平</text>
          <rect x="62" y="322" width="294" height="122" rx="8" className="q-card" />
          <text x="76" y="344" className="q-card-title">per-tensor：全矩阵共用 s = 1/7</text>
          <text x="76" y="366" className="q-note">第 2 行 x = [0.010, −0.004, 0.002, −0.008]</text>
          {[0, 1, 2, 3].map((i) => (
            <g key={`zero-${i}`}>
              <rect x={76 + i * 50} y="376" width="44" height="28" rx="5" className="q-block-cell q-block-cell--zero" />
              <text x={98 + i * 50} y="395" textAnchor="middle" className="q-block-text q-block-text--zero">0</text>
            </g>
          ))}
          <text x="76" y="422" className="q-note">q = round(x / 0.143) 全是 0 → 整行归零</text>
          <text x="76" y="438" className="q-note">误差 100%；s 被大值行撑大</text>
          <rect x="372" y="322" width="288" height="122" rx="8" className="q-card" />
          <text x="386" y="344" className="q-card-title">per-channel / 每块：各自 s</text>
          <text x="386" y="366" className="q-note">第 2 行：s₂ = 0.010 / 7 ≈ 0.00143</text>
          {["0.010", "−0.004", "0.001", "−0.009"].map((v, i) => (
            <g key={`keep-${i}`}>
              <rect x={386 + i * 50} y="376" width="44" height="28" rx="5" className="q-block-cell q-block-cell--keep" />
              <text x={408 + i * 50} y="394" textAnchor="middle" className="q-block-text">{v}</text>
            </g>
          ))}
          <text x="386" y="422" className="q-note">q 落在 −6…7，不再被四舍五入成 0</text>
          <text x="386" y="438" className="q-note">最大误差 ≈ 0.00057，比共用 s 小约 17 倍</text>
        </g>

        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 对称 4-bit 量化；示例值按 s = 1/7 手算</p>
    </div>
  );
}
