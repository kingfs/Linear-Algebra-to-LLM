import type { SceneProps } from "./types";

const CALLOUT: Record<string, [string, string]> = {
  format: ["浮点格式", "符号、指数、尾数：一个数的三块比特"],
  spacing: ["表示间距", "指数越大，相邻可表示数之间的间距越大"],
  round: ["舍入", "落在两个可表示数之间，只能就近取一个"],
  error: ["误差", "舍入误差有上界；相对误差还要看数值大小"],
  cancel: ["相消", "两个相近数相减，有效数字会大量丢失"],
  training: ["混合精度", "前向/反向量化算，主权重和更新留 fp32"],
};

export default function PrecisionScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.format;
  const is = (k: string) => focus === k;
  const ticks = [
    [120, "1.0"],
    [182, "1.25"],
    [264, "1.5"],
    [366, "1.75"],
    [486, "2.0"],
    [622, "2.5"],
  ] as const;
  return (
    <div className={`scene scene--precision is-${focus}`} data-focus={focus}>
      <svg viewBox="0 0 720 540" role="img" aria-label="浮点数示意：符号/指数/尾数布局、可表示数间距、舍入、误差、相消与混合精度" className="scene-svg">
        <title>浮点数：位数布局、间距、舍入与混合精度</title>
        <defs>
          <marker id="prec-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="prec-arrow-u" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
        </defs>

        <g className="prec-format">
          <text x="44" y="48" className="scene-mono">fp32 的 32 位</text>
          <rect x="48" y="64" width="38" height="44" rx="5" className="prec-bits prec-bits--sign" />
          <text x="62" y="92" className="scene-mono prec-bits-text">S</text>
          <text x="50" y="128" className="scene-muted">1</text>
          <rect x="90" y="64" width="92" height="44" rx="5" className="prec-bits prec-bits--exp" />
          <text x="118" y="92" className="scene-mono prec-bits-text">指数 e</text>
          <text x="104" y="128" className="scene-muted">8</text>
          <rect x="186" y="64" width="260" height="44" rx="5" className="prec-bits prec-bits--mant" />
          <text x="282" y="92" className="scene-mono prec-bits-text">尾数 m（有效位）</text>
          <text x="300" y="128" className="scene-muted">23</text>
          <text x="470" y="92" className="scene-mono">(-1)^S × 1.m × 2^(e−127)</text>
        </g>

        <g className="prec-spacing">
          <line x1="54" y1="268" x2="666" y2="268" className="prec-axis" />
          {ticks.map(([x, label]) => (
            <g key={label}>
              <line x1={x} y1="254" x2={x} y2="282" className="prec-tick" />
              <text x={x - 14} y="304" className="scene-mono prec-tick-label">{label}</text>
            </g>
          ))}
          {ticks.slice(0, -1).map(([x], i) => {
            const nx = ticks[i + 1][0];
            return (
              <g key={i}>
                <line x1={x} y1="324" x2={nx} y2="324" className="prec-gap" />
                <text x={(x + nx) / 2 - 26} y="344" className="scene-muted">Δ 变大</text>
              </g>
            );
          })}
          <text x="54" y="214" className="scene-muted">相邻可表示数：靠近 0 密，远离 0 疏</text>
        </g>

        <g className="prec-round">
          <text x="290" y="188" className="scene-mono prec-hot">目标 1.60</text>
          <line x1="318" y1="196" x2="318" y2="250" className="prec-target" markerEnd="url(#prec-arrow)" />
          <line x1="264" y1="250" x2="318" y2="250" className="prec-round-arrow" markerEnd="url(#prec-arrow)" />
          <circle cx="264" cy="268" r="6" className="prec-round-point" />
          <text x="212" y="374" className="scene-mono">最近可表示数：1.5</text>
        </g>

        <g className="prec-error">
          <rect x="470" y="182" width="200" height="76" rx="9" className="prec-panel" />
          <text x="484" y="208" className="scene-mono prec-panel-title">相对误差 ≤ ½ ulp / |x|</text>
          <text x="484" y="234" className="scene-muted">fp16 约 1e−3；bf16 约 8e−3</text>
          <line x1="264" y1="360" x2="318" y2="360" className="prec-error-bar" />
          <text x="236" y="388" className="scene-muted">舍入偏差</text>
        </g>

        <g className="prec-cancel">
          <rect x="50" y="338" width="620" height="112" rx="10" className="prec-panel" />
          <text x="66" y="366" className="scene-mono">1.0000001 − 1.0000000 = 0.0000001</text>
          <text x="66" y="392" className="scene-muted">两个数前 8 位完全相同；相减后只剩 1 位有效数字，误差被相对放大</text>
          <text x="66" y="420" className="scene-mono prec-hot">有效位从 8 位掉到 1 位 → 结果不可信</text>
        </g>

        <g className="prec-training">
          <rect x="50" y="332" width="620" height="118" rx="10" className="prec-panel" />
          <text x="66" y="360" className="scene-mono prec-panel-title">混合精度训练</text>
          <rect x="66" y="378" width="150" height="48" rx="7" className="prec-step-box" />
          <text x="84" y="406" className="scene-mono">fp32 主权重</text>
          <line x1="226" y1="402" x2="280" y2="402" className="prec-link" markerEnd="url(#prec-arrow-u)" />
          <rect x="292" y="378" width="180" height="48" rx="7" className="prec-step-box prec-step-box--hot" />
          <text x="316" y="406" className="scene-mono">bf16 前向/反向</text>
          <line x1="482" y1="402" x2="536" y2="402" className="prec-link" markerEnd="url(#prec-arrow-u)" />
          <rect x="548" y="378" width="104" height="48" rx="7" className="prec-step-box" />
          <text x="568" y="406" className="scene-mono">fp32 更新</text>
        </g>

        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · fp32 / fp16 / bf16 的位数与间距；数值为示意</p>
    </div>
  );
}
