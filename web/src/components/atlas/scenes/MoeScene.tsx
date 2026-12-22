import type { SceneProps } from "./types";
import "./MoeScene.css";

const FOCI = ["tokens", "router", "scores", "topk", "experts", "combine"] as const;

const FOCUS_LABEL: Record<string, string> = {
  tokens: "Token 批",
  router: "路由器",
  scores: "原始分数",
  topk: "Top-k",
  experts: "专家计算",
  combine: "加权合并",
};

const CALLOUT: Record<string, [string, string]> = {
  tokens: ["Token 批", "E=4：每个 token 独立选 top-2（这里追踪 x₁）"],
  router: ["路由器", "r = W_r x：一个小线性层，给 4 个专家各打一个分"],
  scores: ["原始分数", "r = (2.0, 0.5, 1.0, −1.0)：未归一化，可为负"],
  topk: ["Top-k", "只留最高的 2 个：E₁ (2.0) 与 E₃ (1.0)，其余跳过"],
  experts: ["专家计算", "只跑 E₁、E₃ 两个 FFN；未选中的专家不参与"],
  combine: ["加权合并", "只在选中者间 softmax：g₁=0.731、g₃=0.269，再加权求和"],
};

const HEADLINE: Record<string, string> = {
  tokens: "MoE 路由：4 个 token 各自选 top-2 专家",
  router: "路由器 W_r：给每个专家打一个原始分 r",
  scores: "原始分数 r = (2.0, 0.5, 1.0, −1.0)：可正可负",
  topk: "Top-k：只保留分数最高的 2 个专家",
  experts: "只让选中的专家计算：E₁ 与 E₃",
  combine: "加权合并：y = 0.731·E₁(x) + 0.269·E₃(x)",
};

type PanelBlock = { kicker: string; big: string[]; lines: string[]; muted: string };

const PANELS: Record<string, PanelBlock> = {
  tokens: {
    kicker: "1 · TOKENS",
    big: ["x₁ … x₄ ∈ R^D"],
    lines: ["4 个 token 各走各的", "共享同一个路由器", "先追踪 x₁ 的路径"],
    muted: "其它 token 同理",
  },
  router: {
    kicker: "2 · ROUTER",
    big: ["r = W_r x"],
    lines: ["W_r：D → E", "给每个专家打一个分", "E = 4 个原始分数"],
    muted: "还没归一化",
  },
  scores: {
    kicker: "3 · SCORES",
    big: ["r = (2.0, 0.5,", "1.0, −1.0)"],
    lines: ["原始 logits：可正可负", "E₁ 最高，E₄ 最低", "排序后再截断"],
    muted: "E₄ 的 −1.0 排最后",
  },
  topk: {
    kicker: "4 · TOP-K",
    big: ["k = 2"],
    lines: ["选中 E₁（2.0）与 E₃（1.0）", "其余两个不参与计算", "只对选中者 softmax"],
    muted: "g₁ = 0.731 · g₃ = 0.269",
  },
  experts: {
    kicker: "5 · EXPERTS",
    big: ["2 个 FFN / token"],
    lines: ["E₁、E₃ 实际计算", "E₂、E₄ 直接跳过", "参数 4 份，计算 2 份"],
    muted: "E_i：D → 4D → D",
  },
  combine: {
    kicker: "6 · COMBINE",
    big: ["y = Σ gᵢ Eᵢ(x)"],
    lines: ["g₁ = 0.731、g₃ = 0.269", "g₁ + g₃ = 1", "输出回到 D 维"],
    muted: "E₁、E₃ 按权重相加",
  },
};

const TOKENS = [
  { label: "x₁", cx: 95 },
  { label: "x₂", cx: 193 },
  { label: "x₃", cx: 291 },
  { label: "x₄", cx: 389 },
];

const EXPERTS = [
  { label: "E₁", score: "2.0", value: 2.0, selected: true, tag: "g₁ = 0.731" },
  { label: "E₂", score: "0.5", value: 0.5, selected: false, tag: "跳过" },
  { label: "E₃", score: "1.0", value: 1.0, selected: true, tag: "g₃ = 0.269" },
  { label: "E₄", score: "−1.0", value: -1.0, selected: false, tag: "跳过" },
];

const COLS = [95, 193, 291, 389];
const BASE_Y = 292;
const SCALE = 32;

export default function MoeScene({ focus, copy }: SceneProps) {
  const active = (FOCI as readonly string[]).includes(focus) ? focus : "tokens";
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.tokens;
  const stepNo = FOCI.indexOf(active as (typeof FOCI)[number]) + 1;
  const is = (k: string) => focus === k;

  return (
    <div className={`scene scene--moe is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="MoE 路由示意：4 个 token 经路由器打分 r=(2.0, 0.5, 1.0, −1.0)，取 top-2 专家 E₁、E₃ 计算，再以 0.731 与 0.269 加权求和"
        className="scene__svg scene-svg"
      >
        <title>MoE 路由：token、路由器、原始分数、top-k、专家计算与加权合并</title>
        <defs>
          <marker id="moe-arrow-signal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="moe-arrow-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="moe-arrow-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink-faint)" />
          </marker>
        </defs>

        {/* 顶部标题：每拍换一句 */}
        {FOCI.map((k) => (
          <g key={k} className={`moe-head-group moe-head-group--${k}`} aria-hidden={!is(k)}>
            <text x="48" y="34" className="moe-head">{HEADLINE[k]}</text>
          </g>
        ))}
        <text x="680" y="34" textAnchor="end" className="moe-step">
          STEP {String(stepNo).padStart(2, "0")} / 06 · {FOCUS_LABEL[active] || active}
        </text>

        {/* Token 批：x₁ 被追踪 */}
        <g className="moe-tokens">
          {TOKENS.map((t, i) => (
            <g key={t.label} className={`moe-token ${i === 0 ? "moe-token--x1" : ""}`}>
              <rect x={t.cx - 43} y="62" width="86" height="34" rx="9" className="moe-token-bg" />
              <text x={t.cx} y="84" textAnchor="middle" className="moe-token-text">{t.label}</text>
            </g>
          ))}
        </g>
        <text x="54" y="110" className="moe-track">每个 token 独立路由 · 追踪 x₁</text>

        {/* 路由器 */}
        <line x1="242" y1="96" x2="242" y2="114" className="moe-flow moe-flow--router" markerEnd="url(#moe-arrow-accent)" />
        <g className="moe-router">
          <rect x="170" y="116" width="144" height="54" rx="10" className="moe-router-bg" />
          <text x="242" y="140" textAnchor="middle" className="moe-router-title">Router · W_r</text>
          <text x="242" y="158" textAnchor="middle" className="moe-router-sub">r = W_r x ∈ R⁴</text>
        </g>

        {/* 路由扇出 */}
        {COLS.map((cx, i) => (
          <line
            key={`fan-${i}`}
            x1="242"
            y1="170"
            x2={cx}
            y2="188"
            className={`moe-fan ${EXPERTS[i].selected ? "moe-fan--keep" : "moe-fan--drop"}`}
          />
        ))}

        {/* 每个专家一列：分数柱 + 标签 + 路由箭头 + 专家盒 */}
        {EXPERTS.map((e, i) => {
          const cx = COLS[i];
          const h = Math.abs(e.value) * SCALE;
          const barY = e.value >= 0 ? BASE_Y - h : BASE_Y;
          const arrowStart = e.value >= 0 ? BASE_Y : BASE_Y + h;
          return (
            <g key={e.label} className={`moe-expert-col ${e.selected ? "moe-col--kept" : "moe-col--dropped"}`}>
              <text x={cx} y="206" textAnchor="middle" className="moe-col-label">{e.label}</text>
              <text x={cx} y="222" textAnchor="middle" className="moe-col-score">{e.score}</text>
              <rect
                x={cx - 13}
                y={barY}
                width="26"
                height={Math.max(h, 2)}
                rx="4"
                className={`moe-bar ${e.value < 0 ? "moe-bar--neg" : ""}`}
              />
              <text x={cx + 10} y="336" className={`moe-weight ${e.selected ? "" : "moe-weight--skip"}`}>{e.tag}</text>
              <line
                x1={cx}
                y1={arrowStart}
                x2={cx}
                y2="354"
                className={`moe-route ${e.selected ? "moe-route--on" : "moe-route--off"}`}
                markerEnd={e.selected ? "url(#moe-arrow-signal)" : "url(#moe-arrow-muted)"}
              />
            </g>
          );
        })}

        {/* 专家盒：选中者运行，未选中者跳过 */}
        {EXPERTS.map((e, i) => (
          <g key={`exp-${e.label}`} className={`moe-exp ${e.selected ? "moe-exp--on" : "moe-exp--off"}`}>
            <rect x={COLS[i] - 44} y="356" width="88" height="54" rx="10" className="moe-exp-bg" />
            <text x={COLS[i]} y="380" textAnchor="middle" className="moe-exp-label">{e.label} · FFN</text>
            <text x={COLS[i]} y="398" textAnchor="middle" className="moe-exp-sub">D→4D→D</text>
            <circle cx={COLS[i] + 30} cy="368" r="4" className="moe-run-dot" />
          </g>
        ))}

        {/* 分数零线与轴标 */}
        <line x1="54" y1={BASE_Y} x2="434" y2={BASE_Y} className="moe-zero" />
        <text x="440" y={BASE_Y + 4} className="moe-axis-note">r</text>
        <text x="440" y={BASE_Y - 10} className="moe-axis-note moe-axis-note--dim">0</text>

        {/* 专家 → 合并 */}
        {EXPERTS.map((e, i) =>
          e.selected ? (
            <line
              key={`merge-${i}`}
              x1={COLS[i]}
              y1="410"
              x2={COLS[i]}
              y2="422"
              className="moe-merge"
              markerEnd="url(#moe-arrow-signal)"
            />
          ) : null,
        )}

        {/* 合并条 */}
        <g className="moe-combine">
          <rect x="52" y="424" width="380" height="34" rx="9" className="moe-combine-bg" />
          <text x="242" y="446" textAnchor="middle" className="moe-combine-text moe-combine-generic">
            y = Σ gᵢ · Eᵢ(x)　（i ∈ T）
          </text>
          <text x="242" y="446" textAnchor="middle" className="moe-combine-text moe-combine-numeric">
            y = 0.731·E₁(x) + 0.269·E₃(x)
          </text>
        </g>

        {/* 右侧说明面板 */}
        <g className="moe-panel-frame">
          <rect x="502" y="58" width="180" height="400" rx="12" className="moe-panel-bg" />
          <text x="518" y="82" className="moe-panel-title">MoE 路由</text>
          <text x="666" y="82" textAnchor="end" className="moe-panel-meta">E = 4 · k = 2</text>
          <line x1="518" y1="94" x2="666" y2="94" className="moe-panel-rule" />
        </g>

        {FOCI.map((k) => {
          const p = PANELS[k];
          const twoLine = p.big.length > 1;
          const bigY = twoLine ? [148, 168] : [150];
          const lineStart = twoLine ? 198 : 184;
          const mutedY = lineStart + p.lines.length * 24 + 8;
          return (
            <g key={`panel-${k}`} className={`moe-panel moe-panel--${k}`} aria-hidden={!is(k)}>
              <text x="518" y="120" className="moe-panel-kicker">{p.kicker}</text>
              {p.big.map((line, i) => (
                <text key={i} x="518" y={bigY[i] ?? 150} className="moe-panel-big">{line}</text>
              ))}
              {p.lines.map((line, i) => (
                <text key={i} x="518" y={lineStart + i * 24} className="moe-panel-line">{line}</text>
              ))}
              <text x="518" y={mutedY} className="moe-panel-muted">{p.muted}</text>
            </g>
          );
        })}

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · E=4、top-k=2，r=(2.0, 0.5, 1.0, −1.0)；只对选中者 softmax 得 g₁=0.731、g₃=0.269</p>
    </div>
  );
}
