import type { SceneProps } from "./types";

const CALLOUT: Record<string, [string, string]> = {
  table: ["先看表", "模型 × 基准；先确认行列名和单位，再读数字"],
  metric: ["分数", "同一列才有可比性；不同基准的分数不能直接横比"],
  noise: ["误差", "分数带采样误差：置信区间重叠时，别急着分胜负"],
  version: ["版本", "模型/数据/题目版本变了，旧分数不能当同一把尺子"],
  harness: ["harness", "推理设置、工具权限、采样次数都会改变分数"],
  decision: ["做决定", "把误差、版本与 harness 对齐后，再选；不追单一最高分"],
};

const ROWS = [
  { name: "模型 A", a: 0.82, b: 0.64, aci: 0.025, bci: 0.035 },
  { name: "模型 B", a: 0.77, b: 0.71, aci: 0.03, bci: 0.025 },
  { name: "模型 C", a: 0.70, b: 0.76, aci: 0.02, bci: 0.03 },
];

export default function DecisionScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.table;
  const is = (k: string) => focus === k;
  return (
    <div className={`scene scene--decision is-${focus}`} data-focus={focus}>
      <svg viewBox="0 0 720 540" role="img" aria-label="评测读表示意：模型分数表、置信区间、版本、harness 与最终决策" className="scene-svg">
        <title>评测读表：分数、误差、版本、harness 与决策</title>
        <defs>
          <marker id="dec-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
        </defs>

        <g className="dec-table">
          <text x="44" y="62" className="scene-mono">发布表 · benchmark scores</text>
          <rect x="40" y="74" width="450" height="238" rx="10" className="dec-table-bg" />
          <text x="56" y="102" className="scene-mono dec-head">模型</text>
          <text x="176" y="102" className="scene-mono dec-head">基准 A ↑</text>
          <text x="342" y="102" className="scene-mono dec-head">基准 B ↑</text>
          <line x1="48" y1="114" x2="482" y2="114" className="dec-rule" />
          {ROWS.map((row, i) => {
            const y = 144 + i * 62;
            const ax = 172;
            const bx = 338;
            const max = 170;
            return (
              <g key={row.name}>
                <text x="56" y={y + 16} className="scene-mono dec-model">{row.name}</text>
                <rect x={ax} y={y - 4} width={max} height="14" rx="4" className="dec-bar-track" />
                <rect x={ax} y={y - 4} width={max * row.a} height="14" rx="4" className="dec-bar-fill" />
                <line x1={ax + max * (row.a - row.aci) - 18} y1={y + 3} x2={ax + max * (row.a + row.aci) - 18} y2={y + 3} className="dec-ci" />
                <text x={ax + max + 6} y={y + 8} className="scene-mono dec-val">{row.a.toFixed(2)}</text>
                <rect x={bx} y={y - 4} width={max} height="14" rx="4" className="dec-bar-track" />
                <rect x={bx} y={y - 4} width={max * row.b} height="14" rx="4" className="dec-bar-fill dec-bar-fill--b" />
                <line x1={bx + max * (row.b - row.bci) - 18} y1={y + 3} x2={bx + max * (row.b + row.bci) - 18} y2={y + 3} className="dec-ci" />
                <text x={bx + max + 6} y={y + 8} className="scene-mono dec-val">{row.b.toFixed(2)}</text>
              </g>
            );
          })}
        </g>

        <g className="dec-checks">
          <rect x="512" y="74" width="166" height="238" rx="10" className="dec-check-panel" />
          <text x="526" y="102" className="scene-mono dec-head">读表检查</text>
          {[
            ["同版本？", "version"],
            ["同 harness？", "harness"],
            ["同样本？", "noise"],
            ["同口径？", "metric"],
          ].map(([label, key], i) => (
            <g key={key}>
              <text x="526" y={142 + i * 38} className={`scene-mono dec-check ${is(key) ? "is-hot" : ""}`}>{label}</text>
              <circle cx="650" cy={137 + i * 38} r="6" className={`dec-check-dot ${is(key) ? "is-hot" : ""}`} />
            </g>
          ))}
          <text x="526" y="294" className="scene-muted">先对齐，再比较</text>
        </g>

        <g className="dec-version">
          <rect x="40" y="332" width="450" height="42" rx="8" className="dec-chip-row" />
          <text x="56" y="359" className="scene-mono">版本：v2026.1 · 数据 2.3 · 题目集 4</text>
        </g>

        <g className="dec-harness">
          <rect x="40" y="382" width="450" height="42" rx="8" className="dec-chip-row" />
          <text x="56" y="409" className="scene-mono">harness：温度 0 · 采样 n=500 · 工具关闭</text>
        </g>

        <g className="dec-decision">
          <line x1="512" y1="380" x2="578" y2="380" className="dec-arrow" markerEnd="url(#dec-arrow)" />
          <rect x="512" y="330" width="190" height="96" rx="10" className="dec-decision-box" />
          <text x="530" y="362" className="scene-mono dec-decision-title">决策</text>
          <text x="530" y="390" className="scene-muted">性能 × 成本 × 误差</text>
          <text x="530" y="412" className="scene-muted">→ 试点 + 自己的验收集</text>
        </g>

        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 分数、误差、版本与 harness 都可能改变结论</p>
    </div>
  );
}
