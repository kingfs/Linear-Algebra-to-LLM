import type { SceneProps } from "./types";
import "./StateScene.css";

const FOCI = ["input", "state", "update", "output", "scan", "memory"] as const;

const FOCUS_LABEL: Record<string, string> = {
  input: "输入",
  state: "状态",
  update: "更新",
  output: "读出",
  scan: "并行扫描",
  memory: "内存账本",
};

const CALLOUT: Record<string, [string, string]> = {
  input: ["输入", "x_t 逐 token 进入：SSM 与 RWKV/线性 attention 共用同一视角"],
  state: ["状态", "SSM 的 h_t ∈ R^N、RWKV 的 S_t ∈ R^(D×D)：固定大小"],
  update: ["更新", "h_t = Ā h_(t−1) + B̄ x_t：忘旧 + 写新；Δ 小多留，Δ 大多写"],
  output: ["读出", "y_t = C h_t + D x_t：只读当前状态，不回头查历史 token"],
  scan: ["扫描", "训练用并行扫描/分块矩阵乘；推理逐 token 递推，每步 O(DN)"],
  memory: ["显存", "128k：RWKV 状态约 32 MiB；7B attention 的 KV 约 64 GiB"],
};

const HEADLINE: Record<string, string> = {
  input: "循环状态视角：token 逐个进入，同一套递推处理每一步",
  state: "状态 h_t：把历史压进固定大小的记忆",
  update: "更新：h_t = Ā h_(t−1) + B̄ x_t（Mamba 用 Δ 做选择性）",
  output: "读出：y_t = C h_t + D x_t（RWKV 用 q_tᵀ S_t）",
  scan: "并行扫描：训练可并行求前缀，推理逐 token 递推",
  memory: "内存账本：状态 O(DN) 固定，KV Cache O(TD) 随 T 增长",
};

type PanelBlock = { kicker: string; big: string[]; lines: string[]; muted: string };

const PANELS: Record<string, PanelBlock> = {
  input: {
    kicker: "1 · INPUT",
    big: ["x_t ∈ R^D"],
    lines: ["逐 token 进入", "同一套递推处理每一步", "Mamba 与 RWKV 共用"],
    muted: "T = 4 为示意",
  },
  state: {
    kicker: "2 · STATE",
    big: ["SSM：h_t ∈ R^N", "RWKV：S_t ∈ R^(D×D)"],
    lines: ["固定大小的记忆", "不随 T 增长", "信息被压缩进状态"],
    muted: "每头一个状态",
  },
  update: {
    kicker: "3 · UPDATE",
    big: ["h_t = Ā h_(t−1)", "+ B̄ x_t"],
    lines: ["Δ 小：多保留旧状态", "Δ 大：多写入新 token", "写/忘由输入决定"],
    muted: "Mamba 的选择性",
  },
  output: {
    kicker: "4 · OUTPUT",
    big: ["y_t = C h_t + D x_t"],
    lines: ["RWKV：o_t = q_tᵀ S_t", "只读当前状态", "不回头查历史 token"],
    muted: "读出成本 O(DN)",
  },
  scan: {
    kicker: "5 · SCAN",
    big: ["训练：可并行", "推理：逐 token"],
    lines: ["前缀扫描 / 分块矩阵乘", "每步 O(DN)", "无需展开整段历史"],
    muted: "扫描的结合律",
  },
  memory: {
    kicker: "6 · MEMORY",
    big: ["状态 O(DN)", "KV O(TD)"],
    lines: ["没有 KV Cache", "128k：RWKV ≈ 32 MiB", "7B attention KV ≈ 64 GiB"],
    muted: "1M Mamba ≈ 1.5 MiB",
  },
};

const COLS = [96, 212, 328, 444];
const STATE_LABELS = ["h₁", "h₂", "h₃", "h₄"];
const OUT_LABELS = ["y₁", "y₂", "y₃", "y₄"];
const CELLS: Array<{ dx: number; dy: number; hot: boolean }> = [
  { dx: -29, dy: 0, hot: false },
  { dx: -8, dy: 0, hot: false },
  { dx: 13, dy: 0, hot: true },
  { dx: -29, dy: 19, hot: false },
  { dx: -8, dy: 19, hot: false },
  { dx: 13, dy: 19, hot: true },
];

export default function StateScene({ focus, copy }: SceneProps) {
  const active = (FOCI as readonly string[]).includes(focus) ? focus : "input";
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.input;
  const stepNo = FOCI.indexOf(active as (typeof FOCI)[number]) + 1;
  const is = (k: string) => focus === k;

  return (
    <div className={`scene scene--state is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="循环状态示意：token x₁ 到 x₄ 逐个写入固定大小状态 h_t，经 Ā 与 B̄ 更新，再由 C 读出 y_t；训练可并行扫描，状态显存 O(DN) 与序列长度无关"
        className="scene__svg scene-svg"
      >
        <title>循环状态视角：输入、状态、更新、读出、并行扫描与内存账本</title>
        <defs>
          <marker id="st-arrow-signal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="st-arrow-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
        </defs>

        {FOCI.map((k) => (
          <g key={k} className={`st-head-group st-head-group--${k}`} aria-hidden={!is(k)}>
            <text x="48" y="34" className="st-head">{HEADLINE[k]}</text>
          </g>
        ))}
        <text x="680" y="34" textAnchor="end" className="st-step">
          STEP {String(stepNo).padStart(2, "0")} / 06 · {FOCUS_LABEL[active] || active}
        </text>
        <text x="48" y="58" className="st-sub">输入序列 x₁ … x₄（示意 T = 4）</text>
        <text x="490" y="58" textAnchor="end" className="st-sub">同一套递推，逐 token 更新</text>

        {/* 输入 token */}
        {COLS.map((cx, i) => (
          <g key={`tok-${i}`} className="st-token">
            <rect x={cx - 34} y="70" width="68" height="34" rx="9" className="st-token-bg" />
            <text x={cx} y="92" textAnchor="middle" className="st-token-text">x{i + 1}</text>
          </g>
        ))}

        {/* 写入门：x_t → h_t */}
        {COLS.map((cx) => (
          <g key={`write-${cx}`}>
            <line x1={cx} y1="104" x2={cx} y2="166" className="st-write" markerEnd="url(#st-arrow-signal)" />
            <text x={cx + 8} y="142" className="st-write-label">B̄·x_t</text>
            <text x={cx - 8} y="142" textAnchor="end" className="st-delta-label">Δ_t</text>
          </g>
        ))}

        {/* 递推箭头 h_t → h_(t+1) */}
        {COLS.slice(0, -1).map((cx, i) => {
          const next = COLS[i + 1];
          const mid = (cx + 42 + next - 42) / 2;
          return (
            <g key={`recur-${i}`}>
              <line x1={cx + 44} y1="204" x2={next - 46} y2="204" className="st-recur" markerEnd="url(#st-arrow-accent)" />
              <text x={mid} y="194" textAnchor="middle" className="st-recur-label">Ā</text>
            </g>
          );
        })}

        {/* 固定大小状态盒：每格都是被压缩的记忆 */}
        {COLS.map((cx, i) => (
          <g key={`state-${i}`} className="st-state">
            <rect x={cx - 42} y="168" width="84" height="68" rx="10" className="st-state-bg" />
            <text x={cx} y="187" textAnchor="middle" className="st-state-label">{STATE_LABELS[i]}</text>
            {CELLS.map((c, j) => (
              <rect
                key={j}
                x={cx + c.dx}
                y={199 + c.dy}
                width="16"
                height="16"
                rx="3"
                className={`st-cell ${c.hot ? "st-cell--hot" : ""}`}
              />
            ))}
          </g>
        ))}

        {/* 读出门：h_t → y_t */}
        {COLS.map((cx) => (
          <g key={`read-${cx}`}>
            <line x1={cx} y1="236" x2={cx} y2="294" className="st-read" markerEnd="url(#st-arrow-signal)" />
            <text x={cx + 8} y="270" className="st-read-label">C</text>
          </g>
        ))}

        {/* 输出 y_t */}
        {COLS.map((cx, i) => (
          <g key={`out-${i}`} className="st-out">
            <rect x={cx - 34} y="296" width="68" height="34" rx="9" className="st-out-bg" />
            <text x={cx} y="318" textAnchor="middle" className="st-out-text">{OUT_LABELS[i]}</text>
          </g>
        ))}

        {/* 右侧说明面板 */}
        <g className="st-panel-frame">
          <rect x="504" y="58" width="176" height="274" rx="12" className="st-panel-bg" />
          <text x="518" y="80" className="st-panel-title">循环状态视角</text>
          <text x="668" y="80" textAnchor="end" className="st-panel-meta">Mamba / RWKV</text>
          <line x1="518" y1="92" x2="668" y2="92" className="st-panel-rule" />
        </g>
        {FOCI.map((k) => {
          const p = PANELS[k];
          const twoLine = p.big.length > 1;
          const lineStart = twoLine ? 188 : 174;
          return (
            <g key={`panel-${k}`} className={`st-panel st-panel--${k}`} aria-hidden={!is(k)}>
              <text x="518" y="116" className="st-panel-kicker">{p.kicker}</text>
              {p.big.map((line, i) => (
                <text key={i} x="518" y={142 + i * 18} className="st-panel-big">{line}</text>
              ))}
              {p.lines.map((line, i) => (
                <text key={i} x="518" y={lineStart + i * 22} className="st-panel-line">{line}</text>
              ))}
              <text x="518" y={lineStart + p.lines.length * 22 + 8} className="st-panel-muted">{p.muted}</text>
            </g>
          );
        })}

        {/* 底部控件舞台 */}
        <g className="st-widget-frame">
          <rect x="48" y="344" width="632" height="114" rx="12" className="st-widget-bg" />
        </g>

        {/* 1 input */}
        <g className="st-widget st-widget--input" aria-hidden={!is("input")}>
          <text x="64" y="366" className="st-w-kicker">INPUT · 输入</text>
          <text x="64" y="390" className="st-w-big">x_t ∈ R^D：逐 token 送入同一套递推</text>
          <text x="64" y="414" className="st-w-code">Mamba：in_proj → conv1d → SiLU → SSM → gate → out_proj</text>
          <text x="64" y="438" className="st-w-text">RWKV：token shift 先混合前一个 token 的信息</text>
          <text x="464" y="390" className="st-w-kicker">T = 4 为示意</text>
          <text x="464" y="414" className="st-w-text">真实上下文可达 128k+</text>
          <text x="464" y="438" className="st-w-text">Δ、B、C 由 x_t 投影</text>
        </g>

        {/* 2 state */}
        <g className="st-widget st-widget--state" aria-hidden={!is("state")}>
          <text x="64" y="366" className="st-w-kicker">STATE · 固定大小记忆</text>
          <text x="64" y="390" className="st-w-big">SSM：h_t ∈ R^N（每通道 N 维）；状态显存 O(DN)</text>
          <text x="64" y="414" className="st-w-code">RWKV / 线性 attention：S_t ∈ R^(d_k×d_v)；每头 O(D²)</text>
          <text x="64" y="438" className="st-w-text">与 T 无关：没有 T×T 分数矩阵，也没有 KV Cache</text>
          <rect x="524" y="380" width="128" height="56" rx="10" className="st-stamp" />
          <text x="588" y="404" textAnchor="middle" className="st-stamp-big">固定大小</text>
          <text x="588" y="424" textAnchor="middle" className="st-stamp-small">与 T 无关</text>
        </g>

        {/* 3 update */}
        <g className="st-widget st-widget--update" aria-hidden={!is("update")}>
          <text x="64" y="366" className="st-w-kicker">UPDATE · 写新 / 忘旧</text>
          <text x="64" y="390" className="st-w-big">h_t = exp(Δ_t A) h_(t−1) + Δ_t B_t x_t</text>
          <text x="64" y="414" className="st-w-text">Δ 小 → 多保留旧状态；Δ 大 → 多写入 x_t（选择性）</text>
          <text x="64" y="438" className="st-w-text">A 取负对角保证衰减稳定；Δ、B、C 由输入投影</text>
          <text x="464" y="376" className="st-w-kicker">Δ_t 门控</text>
          <line x1="476" y1="402" x2="648" y2="402" className="st-rail" />
          <circle cx="594" cy="402" r="7.5" className="st-knob" />
          <text x="476" y="426" className="st-w-text">Δ 小：多留旧</text>
          <text x="648" y="426" textAnchor="end" className="st-w-text">Δ 大：多写新</text>
        </g>

        {/* 4 output */}
        <g className="st-widget st-widget--output" aria-hidden={!is("output")}>
          <text x="64" y="366" className="st-w-kicker">OUTPUT · 从状态读出</text>
          <text x="64" y="390" className="st-w-big">SSM：y_t = C h_t + D x_t（D 是跳连）</text>
          <text x="64" y="414" className="st-w-code">RWKV：o_t = q_tᵀ S_t；线性 attention 再加归一化分母</text>
          <text x="64" y="438" className="st-w-text">只读当前状态：不回头查历史 token 对</text>
          <text x="464" y="390" className="st-w-kicker">每步读出</text>
          <text x="464" y="414" className="st-w-code">O(DN) / step</text>
          <text x="464" y="438" className="st-w-text">无 T×T 注意力矩阵</text>
        </g>

        {/* 5 scan */}
        <g className="st-widget st-widget--scan" aria-hidden={!is("scan")}>
          <text x="64" y="366" className="st-w-kicker">SCAN · 训练并行 / 推理递推</text>
          <text x="64" y="390" className="st-w-big">训练：前缀扫描 / 分块矩阵乘，可并行</text>
          <text x="64" y="414" className="st-w-text">推理：逐 token 递推，每步 O(DN)，状态常驻</text>
          <text x="64" y="438" className="st-w-code">结合律：(a ⊗ b) ⊗ c = a ⊗ (b ⊗ c)</text>
          <text x="486" y="372" className="st-w-kicker">扫描树（示意）</text>
          <line x1="486" y1="434" x2="510" y2="414" className="st-tree-line" />
          <line x1="540" y1="434" x2="516" y2="414" className="st-tree-line" />
          <line x1="594" y1="434" x2="618" y2="414" className="st-tree-line" />
          <line x1="648" y1="434" x2="624" y2="414" className="st-tree-line" />
          <line x1="513" y1="406" x2="563" y2="388" className="st-tree-line" />
          <line x1="621" y1="406" x2="571" y2="388" className="st-tree-line" />
          {[
            { x: 486, label: "h₁" },
            { x: 540, label: "h₂" },
            { x: 594, label: "h₃" },
            { x: 648, label: "h₄" },
          ].map((n) => (
            <g key={n.label}>
              <circle cx={n.x} cy="438" r="4" className="st-tree-node" />
              <text x={n.x} y="452" textAnchor="middle" className="st-tree-label">{n.label}</text>
            </g>
          ))}
          <circle cx="513" cy="410" r="4.5" className="st-tree-node" />
          <circle cx="621" cy="410" r="4.5" className="st-tree-node" />
          <circle cx="567" cy="384" r="5.5" className="st-tree-root" />
        </g>

        {/* 6 memory */}
        <g className="st-widget st-widget--memory" aria-hidden={!is("memory")}>
          <text x="64" y="366" className="st-w-kicker">MEMORY · 内存账本</text>
          <text x="64" y="390" className="st-w-text">状态显存 O(DN)（与 T 无关） vs KV Cache O(TD)（随 T 增长）</text>
          <text x="64" y="414" className="st-w-code">128k：RWKV 约 32 MiB；7B attention KV 约 64 GiB</text>
          <text x="64" y="438" className="st-w-code">Mamba 1M：状态约 1.5 MiB；7B attention KV 约 512 GiB</text>
          <text x="500" y="382" className="st-w-text">状态 O(DN)</text>
          <rect x="500" y="390" width="164" height="10" rx="5" className="st-bar-track" />
          <rect x="500" y="390" width="18" height="10" rx="5" className="st-bar-fill st-bar-fill--state" />
          <text x="500" y="418" className="st-w-text">KV Cache O(TD)</text>
          <rect x="500" y="426" width="164" height="10" rx="5" className="st-bar-track" />
          <rect x="500" y="426" width="150" height="10" rx="5" className="st-bar-fill st-bar-fill--kv" />
          <text x="500" y="452" className="st-w-text">T 越大，差距越大</text>
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · SSM 状态 h_t ∈ R^N 与 RWKV/线性 attention 状态 S_t ∈ R^(D×D)；128k 与 1M 数字取自本章文档示例</p>
    </div>
  );
}
