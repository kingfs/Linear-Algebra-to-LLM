import type { SceneProps } from "./types";
import "./SamplingScene.css";

const FOCI = ["logits", "temperature", "softmax", "filter", "sample", "result"] as const;
type Focus = (typeof FOCI)[number];

const FOCUS_LABEL: Record<string, string> = {
  logits: "logits",
  temperature: "温度 T",
  softmax: "softmax",
  filter: "截断",
  sample: "采样",
  result: "结果",
};

const CALLOUT: Record<string, [string, string]> = {
  logits: ["logits", "最后一层输出 z ∈ R^V：未归一化，可为负，还不是概率"],
  temperature: ["温度 T", "z/T：T=0.7 放大差距让分布更尖；T→0 趋于 argmax"],
  softmax: ["softmax", "pᵢ = e^(zᵢ/T) / Σⱼe^(zⱼ/T)：非负、和为 1，且可微"],
  filter: ["截断", "top-k=2 与 top-p=0.9 都留下 {猫, 狗}，丢掉长尾鱼"],
  sample: ["采样", "按截断后的概率抽：u=0.42 落在 [0, 0.806) → 猫"],
  result: ["结果", "猫 追加回输入进入下一轮；T=0.7 兼顾质量与多样性"],
};

const HEADLINE: Record<string, string> = {
  logits: "logits：每个候选词一个未归一化分数",
  temperature: "温度 T = 0.7：先把 logits 除以 T",
  softmax: "softmax：把 z/T 变成非负、和为 1 的概率",
  filter: "截断：top-k=2 / top-p=0.9 砍掉长尾",
  sample: "采样：按截断后的概率抽一个 token",
  result: "结果：抽中 猫，追加回输入继续生成",
};

type PanelBlock = { kicker: string; big: string[]; lines: string[]; muted: string };

const PANELS: Record<string, PanelBlock> = {
  logits: {
    kicker: "1 · LOGITS",
    big: ["z = (2.0, 1.0, 0.0)"],
    lines: ["未归一化", "可为负、可很大", "V = 3 个候选"],
    muted: "先别读成概率",
  },
  temperature: {
    kicker: "2 · TEMPERATURE",
    big: ["T = 0.7"],
    lines: ["z/T 放大差距", "T→0：趋近贪心", "T 大：更平坦"],
    muted: "示例 T=0.7 更尖",
  },
  softmax: {
    kicker: "3 · SOFTMAX",
    big: ["p = (0.771,", "0.185, 0.044)"],
    lines: ["非负、和为 1", "T=1 时 (0.665,", "0.245, 0.090)"],
    muted: "温度改变概率",
  },
  filter: {
    kicker: "4 · FILTER",
    big: ["保留 2 个"],
    lines: ["top-k=2：留猫、狗", "top-p=0.9：累计", "0.771+0.185=0.956", "≥0.9 → 也留 2 个"],
    muted: "q = (0.806, 0.194)",
  },
  sample: {
    kicker: "5 · SAMPLE",
    big: ["u = 0.42"],
    lines: ["按 q 抽样", "落进 [0, 0.806)", "→ 抽中 猫", "贪心则恒取 猫"],
    muted: "u ~ Uniform(0,1)",
  },
  result: {
    kicker: "6 · RESULT",
    big: ["下一个：猫"],
    lines: ["猫 追加回输入", "进入下一轮 decode", "T=0.7 兼顾质量", "与多样性"],
    muted: "T=0 则确定性输出",
  },
};

const CANDS = [
  { token: "猫", z: 2.0, scaled: 2.857, p: 0.771, q: 0.806 },
  { token: "狗", z: 1.0, scaled: 1.429, p: 0.185, q: 0.194 },
  { token: "鱼", z: 0.0, scaled: 0.0, p: 0.044, q: 0.0 },
];

const ROW_Y = [112, 176, 240];
const TRACK_X = 126;
const TRACK_W = 284;
const PICK = "猫";

function stageOf(focus: string): Focus {
  return (FOCI as readonly string[]).includes(focus) ? (focus as Focus) : "logits";
}

export default function SamplingScene({ focus, copy }: SceneProps) {
  const stage = stageOf(focus);
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.logits;
  const stepNo = FOCI.indexOf(stage) + 1;
  const is = (k: string) => focus === k;
  const afterFilter = stage === "filter" || stage === "sample" || stage === "result";

  return (
    <div className={`scene scene--sampling is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="采样流水线示意：logits (2,1,0) 经 T=0.7 缩放与 softmax 得概率 (0.771, 0.185, 0.044)，top-k=2 与 top-p=0.9 截断后为 (0.806, 0.194)，抽中 猫"
        className="scene__svg scene-svg"
      >
        <title>logits、温度、softmax、top-k/top-p 与采样：从分布到下一个 token</title>
        <defs>
          <marker id="smp-arrow-signal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
        </defs>

        {FOCI.map((k) => (
          <g key={k} className={`smp-head-group smp-head-group--${k}`} aria-hidden={!is(k)}>
            <text x="48" y="34" className="smp-head">{HEADLINE[k]}</text>
          </g>
        ))}
        <text x="680" y="34" textAnchor="end" className="smp-step">
          STEP {String(stepNo).padStart(2, "0")} / 06 · {FOCUS_LABEL[stage] || stage}
        </text>
        <text x="48" y="58" className="smp-sub">V = 3 · T = 0.7 · top-k = 2 · top-p = 0.9</text>
        <text x="484" y="58" textAnchor="end" className="smp-sub">手算示例：z = (2, 1, 0)</text>

        {/* 结果徽标：只在 result 步骤点亮 */}
        <g className="smp-next" aria-hidden={!is("result")}>
          <rect x="48" y="66" width="204" height="24" rx="8" className="smp-next-bg" />
          <text x="60" y="82" className="smp-next-text">下一 token：猫（已追加回输入）</text>
        </g>

        {/* 三个候选行：原始分数 / 缩放 / 概率 / 截断后概率 */}
        {CANDS.map((c, i) => {
          const cy = ROW_Y[i];
          const width =
            stage === "logits"
              ? c.z * 56
              : stage === "temperature"
                ? c.scaled * 40
                : stage === "softmax"
                  ? c.p * TRACK_W
                  : c.q * TRACK_W;
          const value =
            stage === "logits"
              ? `z = ${c.z.toFixed(1)}`
              : stage === "temperature"
                ? `z/T = ${c.scaled.toFixed(2)}`
                : stage === "softmax"
                  ? `p = ${c.p.toFixed(3)}`
                  : c.q === 0
                    ? "0 · 截断"
                    : `q = ${c.q.toFixed(3)}`;
          const cut = afterFilter && c.q === 0;
          const pick = (stage === "sample" || stage === "result") && c.token === PICK;
          const kept = afterFilter && c.q > 0;
          return (
            <g
              key={c.token}
              className={`smp-row ${cut ? "smp-row--cut" : ""} ${pick ? "smp-row--pick" : ""} ${kept ? "smp-row--kept" : ""}`}
            >
              <rect x="54" y={cy - 17} width="60" height="34" rx="9" className="smp-token-bg" />
              <text x="84" y={cy + 5} textAnchor="middle" className="smp-token-text">{c.token}</text>
              <rect x={TRACK_X} y={cy - 11} width={TRACK_W} height="22" rx="6" className="smp-bar-track" />
              {width > 0 ? (
                <rect x={TRACK_X} y={cy - 11} width={width} height="22" rx="6" className="smp-bar" />
              ) : null}
              <text x="484" y={cy + 4} textAnchor="end" className="smp-value">{value}</text>
            </g>
          );
        })}

        {/* 概率轴（softmax 之后） */}
        <g className="smp-prob-axis" aria-hidden={!["softmax", "filter", "sample", "result"].includes(stage)}>
          <line x1={TRACK_X} y1="274" x2={TRACK_X + TRACK_W} y2="274" className="smp-axis-line" />
          {[0, 0.5, 1].map((t) => (
            <g key={t}>
              <line x1={TRACK_X + t * TRACK_W} y1="268" x2={TRACK_X + t * TRACK_W} y2="280" className="smp-axis-tick" />
              <text x={TRACK_X + t * TRACK_W} y="292" textAnchor={t === 0 ? "start" : t === 1 ? "end" : "middle"} className="smp-axis-label">
                {t === 0 ? "0" : t === 0.5 ? "0.5" : "1.0"}
              </text>
            </g>
          ))}
          <text x="484" y="292" textAnchor="end" className="smp-axis-label">概率</text>
        </g>
        <g className="smp-axis-note smp-axis-note--logits" aria-hidden={!is("logits")}>
          <text x={TRACK_X} y="290" className="smp-axis-label">logit 刻度：未归一化，可为负</text>
        </g>
        <g className="smp-axis-note smp-axis-note--temp" aria-hidden={!is("temperature")}>
          <text x={TRACK_X} y="290" className="smp-axis-label">z/T 刻度：缩放后仍不是概率</text>
        </g>

        {/* 右侧说明面板 */}
        <g className="smp-panel-frame">
          <rect x="496" y="58" width="184" height="242" rx="12" className="smp-panel-bg" />
          <text x="512" y="80" className="smp-panel-title">采样流水线</text>
          <text x="664" y="80" textAnchor="end" className="smp-panel-meta">T=0.7 · k=2 · p=0.9</text>
          <line x1="512" y1="92" x2="664" y2="92" className="smp-panel-rule" />
        </g>
        {FOCI.map((k) => {
          const p = PANELS[k];
          const twoLine = p.big.length > 1;
          const lineStart = twoLine ? 190 : 176;
          return (
            <g key={`panel-${k}`} className={`smp-panel smp-panel--${k}`} aria-hidden={!is(k)}>
              <text x="512" y="118" className="smp-panel-kicker">{p.kicker}</text>
              {p.big.map((line, i) => (
                <text key={i} x="512" y={146 + i * 20} className="smp-panel-big">{line}</text>
              ))}
              {p.lines.map((line, i) => (
                <text key={i} x="512" y={lineStart + i * 22} className="smp-panel-line">{line}</text>
              ))}
              <text x="512" y={lineStart + p.lines.length * 22 + 8} className="smp-panel-muted">{p.muted}</text>
            </g>
          );
        })}

        {/* 底部：每拍一个专属控件 */}
        <g className="smp-widget-frame">
          <rect x="48" y="314" width="632" height="144" rx="12" className="smp-widget-bg" />
        </g>

        {/* 1 logits */}
        <g className="smp-widget smp-widget--logits" aria-hidden={!is("logits")}>
          <text x="64" y="340" className="smp-w-kicker">LOGITS · 未归一化输出</text>
          <text x="64" y="368" className="smp-w-big">z = h · W_vocab ∈ R^V</text>
          <text x="64" y="396" className="smp-w-code">z = (2.0, 1.0, 0.0)</text>
          <text x="64" y="424" className="smp-w-text">logits 不是概率：可正可负，和也不必为 1</text>
          <text x="64" y="446" className="smp-w-text">下一步：先除以温度 T，再做 softmax</text>
          <text x="430" y="368" className="smp-w-kicker">为什么不能直接采样？</text>
          <text x="430" y="394" className="smp-w-text">· 可能为负，无法当概率</text>
          <text x="430" y="418" className="smp-w-text">· 和不为 1，不是分布</text>
          <text x="430" y="442" className="smp-w-text">→ 先 z/T，再 softmax</text>
        </g>

        {/* 2 temperature */}
        <g className="smp-widget smp-widget--temperature" aria-hidden={!is("temperature")}>
          <text x="64" y="340" className="smp-w-kicker">TEMPERATURE · 缩放 logits</text>
          <text x="64" y="366" className="smp-w-big">z / T：T = 0.7</text>
          <line x1="64" y1="410" x2="390" y2="410" className="smp-rail" />
          {[0, 1, 2].map((t) => {
            const x = 64 + (t / 2) * 326;
            return (
              <g key={t}>
                <line x1={x} y1="403" x2={x} y2="417" className="smp-tick" />
                <text x={x} y="430" textAnchor={t === 0 ? "start" : t === 2 ? "end" : "middle"} className="smp-axis-label">{t}</text>
              </g>
            );
          })}
          <circle cx="178.1" cy="410" r="7.5" className="smp-knob" />
          <text x="178.1" y="396" textAnchor="middle" className="smp-slider-label">T = 0.7</text>
          <text x="64" y="450" className="smp-w-text">T→0：尖锐（趋近 argmax）</text>
          <text x="390" y="450" textAnchor="end" className="smp-w-text">T 大：平坦</text>
          <text x="430" y="368" className="smp-w-code">z/T = (2.86, 1.43, 0.00)</text>
          <text x="430" y="394" className="smp-w-text">T=1：z/T = (2.00, 1.00, 0.00)</text>
          <text x="430" y="420" className="smp-w-code">p = (0.771, 0.185, 0.044)</text>
          <text x="430" y="444" className="smp-w-text">差距被放大 → 分布更尖锐</text>
        </g>

        {/* 3 softmax */}
        <g className="smp-widget smp-widget--softmax" aria-hidden={!is("softmax")}>
          <text x="64" y="340" className="smp-w-kicker">SOFTMAX · 归一化成概率</text>
          <text x="64" y="368" className="smp-w-big">pᵢ = e^(zᵢ/T) / Σⱼ e^(zⱼ/T)</text>
          <text x="64" y="396" className="smp-w-code">e^2.857 = 17.41，e^1.429 = 4.18，e^0 = 1</text>
          <text x="64" y="420" className="smp-w-code">和 = 22.59 → p = (0.771, 0.185, 0.044)</text>
          <text x="64" y="444" className="smp-w-text">非负、和为 1、可微 → 才能当采样分布</text>
          <text x="430" y="368" className="smp-w-kicker">概率条（和 = 1）</text>
          <rect x="430" y="378" width="230" height="22" rx="6" className="smp-stack-track" />
          <rect x="430" y="378" width="177.3" height="22" rx="6" className="smp-stack-seg smp-stack-seg--cat" />
          <rect x="607.3" y="378" width="42.6" height="22" rx="4" className="smp-stack-seg smp-stack-seg--dog" />
          <rect x="649.9" y="378" width="10.1" height="22" rx="3" className="smp-stack-seg smp-stack-seg--fish" />
          <text x="430" y="422" className="smp-w-code">猫 0.771 · 狗 0.185 · 鱼 0.044</text>
          <text x="430" y="446" className="smp-w-text">T=1 时：0.665 / 0.245 / 0.090</text>
        </g>

        {/* 4 filter */}
        <g className="smp-widget smp-widget--filter" aria-hidden={!is("filter")}>
          <text x="64" y="340" className="smp-w-kicker">FILTER · 截断长尾后重新归一化</text>
          <rect x="64" y="352" width="282" height="96" rx="10" className="smp-card-bg" />
          <rect x="362" y="352" width="302" height="96" rx="10" className="smp-card-bg" />
          <text x="80" y="374" className="smp-card-title">top-k = 2</text>
          <text x="80" y="396" className="smp-w-text">只保留概率最高的 2 个：猫、狗</text>
          <text x="80" y="418" className="smp-w-text">鱼 的 0.044 被丢掉</text>
          <text x="80" y="440" className="smp-w-code">→ q = (0.806, 0.194)</text>
          <text x="378" y="374" className="smp-card-title">top-p = 0.9</text>
          <text x="378" y="396" className="smp-w-text">按概率从大到小累加，取最小集合</text>
          <text x="378" y="418" className="smp-w-code">0.771 &lt; 0.9，加 0.185 得 0.956 ≥ 0.9</text>
          <text x="378" y="440" className="smp-w-text">{"→ {猫, 狗}，与 top-k 结果相同"}</text>
        </g>

        {/* 5 sample */}
        <g className="smp-widget smp-widget--sample" aria-hidden={!is("sample")}>
          <text x="64" y="340" className="smp-w-kicker">SAMPLE · 按截断后的概率 q 抽样</text>
          <text x="64" y="362" className="smp-w-big">抽 u ~ Uniform(0, 1)，看落在哪一段</text>
          <text x="255" y="380" className="smp-needle-label">u = 0.42</text>
          <line x1="247.1" y1="382" x2="247.1" y2="430" className="smp-needle" />
          <circle cx="247.1" cy="384" r="4" className="smp-needle-dot" />
          <rect x="64" y="390" width="351.4" height="30" rx="8" className="smp-seg smp-seg--cat" />
          <rect x="415.4" y="390" width="84.6" height="30" rx="8" className="smp-seg smp-seg--dog" />
          <text x="180" y="410" textAnchor="middle" className="smp-seg-label">猫 · 0.806</text>
          <text x="457" y="410" textAnchor="middle" className="smp-seg-label">狗 · 0.194</text>
          <text x="64" y="436" className="smp-axis-label">0</text>
          <text x="500" y="436" textAnchor="end" className="smp-axis-label">1</text>
          <text x="64" y="452" className="smp-w-text">u 落在 [0, 0.806) → 猫；u ≥ 0.806 则选 狗</text>
          <text x="524" y="392" className="smp-result-big">抽中：猫</text>
          <text x="524" y="416" className="smp-w-code">概率 0.806</text>
          <text x="524" y="440" className="smp-w-text">贪心（T=0）恒取 猫</text>
        </g>

        {/* 6 result */}
        <g className="smp-widget smp-widget--result" aria-hidden={!is("result")}>
          <text x="64" y="340" className="smp-w-kicker">RESULT · 追加回输入，继续生成</text>
          <text x="64" y="366" className="smp-w-big">下一个 token = 猫</text>
          {[
            { t: "今天", x: 64, w: 54 },
            { t: "想", x: 124, w: 40 },
            { t: "养", x: 170, w: 40 },
            { t: "一只", x: 216, w: 54 },
          ].map((c) => (
            <g key={c.t}>
              <rect x={c.x} y="384" width={c.w} height="36" rx="9" className="smp-seq-chip" />
              <text x={c.x + c.w / 2} y="407" textAnchor="middle" className="smp-seq-text">{c.t}</text>
            </g>
          ))}
          <line x1="276" y1="402" x2="306" y2="402" className="smp-seq-arrow" markerEnd="url(#smp-arrow-signal)" />
          <rect x="314" y="384" width="62" height="36" rx="9" className="smp-seq-chip smp-seq-chip--pick" />
          <text x="345" y="407" textAnchor="middle" className="smp-seq-text smp-seq-text--pick">猫</text>
          <line x1="382" y1="402" x2="404" y2="402" className="smp-seq-arrow" markerEnd="url(#smp-arrow-signal)" />
          <text x="410" y="406" className="smp-w-text">下一轮 decode</text>
          <text x="64" y="446" className="smp-w-text">采样结果成为下一步输入；T=0.7 在质量与多样性间折中</text>
          <text x="524" y="392" className="smp-result-big">猫</text>
          <text x="524" y="414" className="smp-w-text">已追加回输入</text>
          <text x="524" y="436" className="smp-w-text">继续下一轮 decode</text>
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 手算示例：z=(2,1,0)，T=0.7，top-k=2 / top-p=0.9；抽中 猫 后追加回输入</p>
    </div>
  );
}
