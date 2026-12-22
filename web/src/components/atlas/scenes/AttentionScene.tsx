import type { SceneProps } from "./types";

const CALLOUT: Record<string, [string, string]> = {
  tokens: ["输入", "T 个 token 各有一个 D 维向量：X ∈ ℝ^{T×D}"],
  qkv: ["投影", "同一份 X 乘三个矩阵，得到 Q、K、V"],
  scores: ["打分", "QKᵀ：每个 query 给所有 key 一个点积分"],
  weighted: ["软查表", "每行 softmax，再对 V 加权求和"],
  heads: ["多头", "切成 H 个头，各自做一次 attention"],
  cache: ["KV Cache", "历史 K/V 留着复用；当前 Q 用完就换"],
};

const TOKEN_Y = [132, 180, 228, 276];
const ROW_LABEL = ["q₁", "q₂", "q₃", "q₄"];
const COL_LABEL = ["k₁", "k₂", "k₃", "k₄"];
const SCORES = [
  [0.2, 0.8, 0.3, 0.1],
  [0.1, 0.5, 0.9, 0.2],
  [0.3, 0.2, 0.4, 0.7],
  [0.6, 0.1, 0.2, 0.3],
];
const WEIGHTS = [
  [0.12, 0.42, 0.18, 0.28],
  [0.08, 0.32, 0.44, 0.16],
  [0.2, 0.14, 0.24, 0.42],
  [0.36, 0.12, 0.18, 0.34],
];

export default function AttentionScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.tokens;
  const is = (k: string) => focus === k;
  return (
    <div className={`scene scene--attention is-${focus}`} data-focus={focus}>
      <svg viewBox="0 0 720 540" role="img" aria-label="Attention 示意：token 投影成 Q/K/V，QKᵀ 打分，softmax 加权求和，多头与 KV Cache" className="scene-svg">
        <title>Attention：QKV 投影、分数矩阵、softmax 与 KV Cache</title>
        <defs>
          <marker id="att-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--muted)" />
          </marker>
          <marker id="att-arrow-hot" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
        </defs>

        <g className="att-head" aria-hidden="true">
          <text x="40" y="48" className="scene-mono">X [T, D]</text>
          <text x="266" y="48" className="scene-mono">softmax(QKᵀ / √d_k) V</text>
        </g>

        {/* token 列 */}
        <g className="att-tokens">
          {["T₁", "T₂", "T₃", "T₄"].map((t, i) => (
            <g key={t} className={is("tokens") || is("qkv") ? "att-token is-hot" : "att-token"}>
              <rect x="40" y={TOKEN_Y[i] - 18} width="80" height="36" rx="6" className="att-box" />
              <text x="62" y={TOKEN_Y[i] + 6} className="scene-mono att-box-text">{t}</text>
              {i === 2 && <circle cx="108" cy={TOKEN_Y[i] - 10} r="4" className="att-dot" />}
            </g>
          ))}
          <text x="44" y="322" className="scene-muted">每行 = 一个 token 向量</text>
        </g>

        {/* 投影 */}
        <g className="att-qkv">
          {[
            ["Q", "query", 118],
            ["K", "key", 192],
            ["V", "value", 266],
          ].map(([sym, name, y]) => (
            <g key={String(sym)}>
              <line x1="120" y1={Number(y) + 16} x2="176" y2={Number(y) + 16} className="att-link" markerEnd="url(#att-arrow)" />
              <rect x="176" y={Number(y)} width="98" height="42" rx="6" className={is("qkv") || is("scores") || is("weighted") ? "att-box att-box--hot" : "att-box"} />
              <text x="194" y={Number(y) + 20} className="scene-mono att-box-text">{sym} = X W{sym}</text>
              <text x="194" y={Number(y) + 36} className="scene-muted att-small">{name}</text>
            </g>
          ))}
        </g>

        {/* 分数矩阵 */}
        <g className="att-matrix">
          {COL_LABEL.map((c, j) => (
            <text key={c} x={392 + j * 44 + 18} y="92" className="scene-mono att-axis">{c}</text>
          ))}
          {ROW_LABEL.map((r, i) => (
            <text key={r} x="358" y={118 + i * 42 + 22} className="scene-mono att-axis">{r}</text>
          ))}
          {SCORES.map((row, i) =>
            row.map((v, j) => {
              const x = 392 + j * 44;
              const y = 104 + i * 42;
              const hot = i === 1;
              return (
                <rect
                  key={`${i}-${j}`}
                  x={x}
                  y={y}
                  width="40"
                  height="38"
                  rx="3"
                  className={`att-cell ${hot ? "att-cell--row" : ""}`}
                  style={{ opacity: 0.25 + v * 0.75 }}
                />
              );
            }),
          )}
          <g className={`att-scores ${is("scores") ? "is-on" : ""}`}>
            {SCORES.map((row, i) =>
              row.map((v, j) => (
                <text key={i + "-" + j} x={392 + j * 44 + 12} y={104 + i * 42 + 23} className="scene-mono att-cell-text">
                  {v.toFixed(1)}
                </text>
              )),
            )}
          </g>
          <g className={`att-weights ${is("weighted") ? "is-on" : ""}`}>
            {WEIGHTS.map((row, i) =>
              row.map((v, j) => {
                const hot = i === 1;
                return (
                  <text
                    key={"w" + i + "-" + j}
                    x={392 + j * 44 + 8}
                    y={104 + i * 42 + 23}
                    className={hot ? "scene-mono att-cell-text att-cell-text--hot" : "scene-mono att-cell-text"}
                  >
                    {v.toFixed(2)}
                  </text>
                );
              }),
            )}
          </g>
          {is("scores") && <text x="392" y="300" className="scene-muted">每个 query 与所有 key 的点积分</text>}
          {is("weighted") && <text x="392" y="300" className="scene-muted">每行 softmax 后权重和为 1</text>}
        </g>

        {/* 加权求和输出 */}
        <g className={`att-output ${is("weighted") ? "is-on" : ""}`}>
          <line x1="470" y1="296" x2="470" y2="346" className="att-link" markerEnd="url(#att-arrow-hot)" />
          <rect x="398" y="350" width="170" height="56" rx="8" className="att-box att-box--out" />
          <text x="414" y="374" className="scene-mono att-box-text">加权求和 → 新表示</text>
          <text x="414" y="394" className="scene-muted att-small">仍是 [T, d_v]</text>
        </g>

        {/* 多头 */}
        <g className={`att-heads ${is("heads") ? "is-on" : ""}`}>
          {[1, 2, 3].map((h) => (
            <g key={h}>
              <rect x={398 + (h - 1) * 58} y="350" width="50" height="58" rx="6" className="att-head-box" />
              <text x={414 + (h - 1) * 58} y="374" className="scene-mono att-head-text">H{h}</text>
              <text x={408 + (h - 1) * 58} y="392" className="scene-muted att-small">d/H</text>
            </g>
          ))}
          <text x="398" y="430" className="scene-muted">H 个头并行，再拼接回 D</text>
        </g>

        {/* KV Cache */}
        <g className={`att-cache ${is("cache") ? "is-on" : ""}`}>
          <rect x="584" y="104" width="104" height="286" rx="8" className="att-cache-panel" />
          <text x="596" y="126" className="scene-mono att-cache-title">KV Cache</text>
          {[0, 1, 2, 3].map((i) => (
            <g key={i}>
              <rect x="596" y={142 + i * 52} width="36" height="38" rx="4" className="att-kv-block" />
              <rect x="638" y={142 + i * 52} width="36" height="38" rx="4" className="att-kv-block att-kv-block--v" />
              <text x="606" y={166 + i * 52} className="scene-mono att-kv-label">K{i + 1}</text>
              <text x="648" y={166 + i * 52} className="scene-mono att-kv-label">V{i + 1}</text>
            </g>
          ))}
          <text x="596" y="370" className="scene-muted att-small">历史 K/V 复用</text>
          <text x="596" y="384" className="scene-muted att-small">Q 不缓存</text>
        </g>

        {/* 因果掩码提示 */}
        <g className={`att-mask ${is("weighted") ? "is-on" : ""}`}>
          <rect x="546" y="104" width="28" height="38" rx="3" className="att-mask-cell" />
          <text x="546" y="92" className="scene-mono att-mask-text">−∞</text>
        </g>

        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · Q、K、V 都来自同一个 X；形状随头数切分</p>
    </div>
  );
}
