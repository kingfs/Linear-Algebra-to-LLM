import type { SceneProps } from "./types";
import "./PipelineScene.css";

const CALLOUT: Record<string, [string, string]> = {
  request: ["请求", "JSON → chat template → tokenize：先拼出 prompt 的 token 序列"],
  queue: ["排队", "调度器决定谁先进 batch；等 slot 与 KV 的时间计入 TTFT"],
  prefill: ["prefill", "T 个 prompt token 一次过模型并写入 KV：算力密集，计入 TTFT"],
  decode: ["decode", "每步只算 1 个新 token，却要读全部权重与 KV：带宽密集"],
  sample: ["采样", "logits 经温度 / top-k / top-p 后选出一个 token；EOS 或上限则停止"],
  stream: ["流式", "detokenize 后按 SSE 分块返回：首 token 更早到，总时长不变"],
};

const STAGES = [
  { focus: "request", label: "① 请求" },
  { focus: "queue", label: "② 排队" },
  { focus: "prefill", label: "③ prefill" },
  { focus: "decode", label: "④ decode" },
  { focus: "sample", label: "⑤ 采样" },
  { focus: "stream", label: "⑥ 流式" },
];

const HOT_LEDGER: Record<string, string[]> = {
  request: ["queue", "prefill", "decode", "detok"],
  queue: ["queue"],
  prefill: ["prefill"],
  decode: ["decode"],
  sample: ["decode"],
  stream: ["detok"],
};

const PROMPT_TOKENS = ["128000", "912", "3342", "78", "4501", "331", "102", "778", "2049", "55"];
const COMPONENTS = ["tokenizer", "chat template", "model loader", "KV manager", "scheduler", "sampler"];
const CANDIDATES = ["是", "的", "一", "在", "不", "有", "这", "个"];
const LOGITS = [96, 80, 66, 50, 44, 36, 30, 22];
const GEN_TOKENS = ["我", "们", "可", "以"];

export default function PipelineScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.request;
  const activeIndex = Math.max(0, STAGES.findIndex((s) => s.focus === focus));
  const hot = (key: string) => ((HOT_LEDGER[focus] || []).includes(key) ? " is-hot" : "");

  return (
    <div className={`scene scene--pipeline is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="推理引擎解剖示意：请求从 JSON 进入，经排队、prefill、decode、采样到流式 SSE 返回；底部为请求延迟分解"
        className="scene-svg"
      >
        <title>推理引擎解剖：请求、排队、prefill、decode、采样与流式返回</title>
        <defs>
          <marker id="p-arrow-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="p-arrow-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="p-arrow-line" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--line-strong)" />
          </marker>
        </defs>

        {/* 标题 */}
        <g className="p-head">
          <text x="44" y="42" className="p-title">推理引擎解剖：从请求到流式 SSE</text>
          <text x="676" y="42" textAnchor="end" className="p-kicker">tokenize → schedule → prefill → decode → SSE</text>
        </g>

        {/* 阶段轨 */}
        <g className="p-rail">
          {STAGES.map((stage, i) => {
            const state = i < activeIndex ? "done" : i === activeIndex ? "active" : "future";
            const x = 48 + i * 102;
            return (
              <g key={stage.focus}>
                {i < STAGES.length - 1 && (
                  <line
                    x1={x + 90}
                    y1="79"
                    x2={x + 100}
                    y2="79"
                    className={`p-link${i < activeIndex ? " p-link--done" : ""}`}
                    markerEnd={i < activeIndex ? "url(#p-arrow-a)" : "url(#p-arrow-line)"}
                  />
                )}
                <g className={`p-stage p-stage--${state}`}>
                  <rect x={x} y="62" width="88" height="34" rx="7" className="p-node" />
                  <text x={x + 44} y="84" textAnchor="middle" className="p-node-text">{stage.label}</text>
                </g>
              </g>
            );
          })}
        </g>

        {/* 面板 1：request */}
        <g className="p-panel p-panel--request">
          <rect x="44" y="114" width="632" height="270" rx="10" className="p-card" />
          <text x="60" y="144" className="p-panel-title">请求进来：JSON → chat template → tokenize，拼出 prompt</text>

          <rect x="64" y="164" width="142" height="72" rx="8" className="p-mini-card" />
          <text x="76" y="186" className="p-mini-title">HTTP JSON</text>
          <text x="76" y="204" className="p-mini-text">messages: [ … ]</text>
          <text x="76" y="220" className="p-mini-text">system + user 对话</text>
          <line x1="209" y1="200" x2="227" y2="200" className="p-arrow" markerEnd="url(#p-arrow-a)" />

          <rect x="230" y="164" width="162" height="72" rx="8" className="p-mini-card" />
          <text x="242" y="186" className="p-mini-title">chat template</text>
          <text x="242" y="204" className="p-mini-text">system/user/assistant</text>
          <text x="242" y="220" className="p-mini-text">按模型卡排成一段 prompt</text>
          <line x1="395" y1="200" x2="413" y2="200" className="p-arrow" markerEnd="url(#p-arrow-a)" />

          <rect x="416" y="164" width="244" height="72" rx="8" className="p-mini-card" />
          <text x="428" y="186" className="p-mini-title">tokenizer（BPE / SentencePiece）</text>
          <text x="428" y="204" className="p-mini-text">文本 → token id 序列</text>
          <text x="428" y="220" className="p-mini-text">词表随模型走（如 GGUF 内嵌）</text>

          <text x="64" y="258" className="p-section">prompt token（示意）</text>
          {PROMPT_TOKENS.map((t, i) => (
            <g key={`pt-${i}`}>
              <rect
                x={64 + i * 58}
                y="266"
                width="52"
                height="22"
                rx="5"
                className={`p-token${i < 2 ? " p-token--hot" : ""}`}
              />
              <text x={90 + i * 58} y="281" textAnchor="middle" className="p-token-text">{t}</text>
            </g>
          ))}

          <text x="64" y="314" className="p-section">引擎的六个部件（本步用 tokenizer + chat template）</text>
          {COMPONENTS.map((c, i) => (
            <g key={c}>
              <rect
                x={64 + i * 98}
                y="322"
                width="92"
                height="30"
                rx="7"
                className={`p-chip${i < 2 ? " p-chip--on" : ""}`}
              />
              <text x={110 + i * 98} y="341" textAnchor="middle" className="p-chip-text">{c}</text>
            </g>
          ))}
          <text x="64" y="374" className="p-note">请求阶段只决定 prompt 长什么样；prompt 多长 → 之后 prefill 与 KV 成本</text>
        </g>

        {/* 面板 2：queue */}
        <g className="p-panel p-panel--queue">
          <rect x="44" y="114" width="632" height="270" rx="10" className="p-card" />
          <text x="60" y="144" className="p-panel-title">调度器：请求先排队，等 slot 和 KV 预算；T_queue 计入 TTFT</text>

          <rect x="64" y="168" width="186" height="184" rx="8" className="p-box" />
          <text x="78" y="190" className="p-box-title">waiting 队列</text>
          {[
            ["E · prompt 6k", "waiting · 等 slot"],
            ["F · prompt 2k", "waiting · 等 KV"],
            ["G · prompt 0.5k", "waiting · 等 batch"],
          ].map(([name, state], i) => (
            <g key={name}>
              <rect x="76" y={202 + i * 42} width="162" height="36" rx="6" className="p-queue-tile" />
              <text x="88" y={217 + i * 42} className="p-queue-name">{name}</text>
              <text x="88" y={232 + i * 42} className="p-queue-state">{state}</text>
            </g>
          ))}
          <text x="78" y="342" className="p-note">…新请求继续到达</text>
          <line x1="252" y1="260" x2="268" y2="260" className="p-arrow" markerEnd="url(#p-arrow-a)" />

          <rect x="272" y="232" width="126" height="72" rx="14" className="p-sched" />
          <text x="335" y="254" textAnchor="middle" className="p-sched-title">scheduler</text>
          <text x="335" y="274" textAnchor="middle" className="p-sched-text">每个 decode step</text>
          <text x="335" y="290" textAnchor="middle" className="p-sched-text">重选 batch</text>
          <line x1="400" y1="260" x2="416" y2="260" className="p-arrow" markerEnd="url(#p-arrow-a)" />

          <rect x="420" y="168" width="240" height="184" rx="8" className="p-box" />
          <text x="434" y="190" className="p-box-title">running batch / slots</text>
          {["A（2k）", "B（8k）", "C（32k）", "D（0.5k）"].map((req, i) => (
            <g key={req}>
              <rect x="432" y={202 + i * 38} width="216" height="32" rx="6" className="p-slot-row" />
              <text x="444" y={222 + i * 38} className="p-slot-name">{`slot ${i} · ${req}`}</text>
              <text x="640" y={222 + i * 38} textAnchor="end" className="p-slot-tag">
                {i === 3 ? "即将完成" : "running"}
              </text>
            </g>
          ))}
          <text x="64" y="374" className="p-note">continuous batching：有人完成就补位；静态 batching 要等最慢的结束</text>
        </g>

        {/* 面板 3：prefill */}
        <g className="p-panel p-panel--prefill">
          <rect x="44" y="114" width="632" height="270" rx="10" className="p-card" />
          <text x="60" y="144" className="p-panel-title">prefill：把 prompt 的 T 个 token 一次过模型，并写入 KV</text>

          <text x="64" y="186" className="p-section">prompt：T 个 token 一起</text>
          {Array.from({ length: 8 }, (_, i) => (
            <rect
              key={`prompt-${i}`}
              x={64 + i * 20}
              y="194"
              width="16"
              height="20"
              rx="3"
              className="p-prompt-cell"
            />
          ))}
          <text x="64" y="232" className="p-note">T = 2k（示意 8 格）</text>
          <line x1="226" y1="204" x2="250" y2="204" className="p-arrow" markerEnd="url(#p-arrow-a)" />

          <rect x="256" y="174" width="154" height="68" rx="8" className="p-box--accent" />
          <text x="333" y="198" textAnchor="middle" className="p-box-title p-box-title--accent">model forward</text>
          <text x="333" y="218" textAnchor="middle" className="p-box-text">一次前向：T 个 token</text>
          <text x="333" y="234" textAnchor="middle" className="p-box-text">读一次权重 W</text>
          <line x1="412" y1="192" x2="434" y2="188" className="p-arrow" markerEnd="url(#p-arrow-a)" />
          <line x1="412" y1="224" x2="434" y2="246" className="p-arrow" markerEnd="url(#p-arrow-a)" />

          <rect x="438" y="164" width="222" height="50" rx="8" className="p-box" />
          <text x="450" y="184" className="p-box-title">KV cache：为 T 个位置分配</text>
          {Array.from({ length: 8 }, (_, i) => (
            <rect key={`kvb-${i}`} x={450 + i * 22} y="192" width="16" height="12" rx="3" className="p-kv-block" />
          ))}

          <rect x="438" y="228" width="222" height="36" rx="8" className="p-box--signal" />
          <text x="450" y="251" className="p-box-text">末位 logits → 采样（第 1 个新 token）</text>

          <rect x="64" y="282" width="282" height="70" rx="8" className="p-subcard" />
          <text x="78" y="302" className="p-section p-section--signal">compute-bound</text>
          <text x="78" y="322" className="p-note p-note--ink">T 个 token 并行 → 大 GEMM，算力吃满</text>
          <text x="78" y="340" className="p-note p-note--ink">prompt 越长，T_prefill 越贵</text>

          <rect x="360" y="282" width="300" height="70" rx="8" className="p-subcard" />
          <text x="374" y="302" className="p-section">延迟记账</text>
          <text x="374" y="322" className="p-note p-note--ink">T_prefill 计入 TTFT（首 token 延迟）</text>
          <text x="374" y="340" className="p-note p-note--ink">写完 KV 后，decode 每步只追加 1 个位置</text>
          <text x="64" y="374" className="p-note">2k prompt ≈ 1 s；32k 可达 ≈ 16 s（按 2,000 token/s 示例）——决定首 token 何时出现</text>
        </g>

        {/* 面板 4：decode */}
        <g className="p-panel p-panel--decode">
          <rect x="44" y="114" width="632" height="270" rx="10" className="p-card" />
          <text x="60" y="144" className="p-panel-title">decode：每次只算 1 个新 token，却要读全部权重和 KV</text>

          <rect x="64" y="176" width="132" height="54" rx="8" className="p-box" />
          <text x="78" y="199" className="p-box-text">上一个 token</text>
          <text x="78" y="219" className="p-box-title">x_t</text>
          <line x1="198" y1="202" x2="246" y2="202" className="p-arrow" markerEnd="url(#p-arrow-a)" />

          <rect x="250" y="172" width="150" height="60" rx="8" className="p-box--accent" />
          <text x="325" y="196" textAnchor="middle" className="p-box-title p-box-title--accent">model forward</text>
          <text x="325" y="216" textAnchor="middle" className="p-box-text">1 个新 token</text>
          <line x1="402" y1="202" x2="464" y2="202" className="p-arrow" markerEnd="url(#p-arrow-a)" />
          <text x="433" y="192" textAnchor="middle" className="p-note">logits</text>

          <rect x="468" y="172" width="164" height="60" rx="8" className="p-box--signal" />
          <text x="550" y="196" textAnchor="middle" className="p-box-title p-box-title--signal">采样</text>
          <text x="550" y="216" textAnchor="middle" className="p-box-text">→ 下一个 token</text>

          <path d="M 550 232 L 550 262 L 52 262 L 52 200 L 60 200" className="p-loop" markerEnd="url(#p-arrow-s)" />
          <text x="300" y="280" textAnchor="middle" className="p-note p-note--ink">下一个 token 回到输入（N_out 步）</text>
          <text x="660" y="280" textAnchor="end" className="p-highlight p-highlight--signal">TPOT = 相邻 token 间隔</text>

          <text x="64" y="306" className="p-section">每步 decode 都要读（32k 示例）</text>
          <text x="64" y="328" className="p-note p-note--ink">权重 W</text>
          <rect x="220" y="316" width="260" height="12" rx="5" className="p-bar-track" />
          <rect x="220" y="316" width="260" height="12" rx="5" className="p-bar-fill p-bar-fill--accent" />
          <text x="490" y="328" className="p-mono">≈ 14 GB</text>
          <text x="64" y="354" className="p-note p-note--ink">KV（历史 T 个位置）</text>
          <rect x="220" y="342" width="260" height="12" rx="5" className="p-bar-track" />
          <rect x="220" y="342" width="260" height="12" rx="5" className="p-bar-fill p-bar-fill--signal" />
          <text x="490" y="354" className="p-mono">32k 时 ≈ 16 GiB/序列</text>
          <text x="64" y="374" className="p-note">带宽密集：每步只算 1 个 token，却把 W 与 KV 重新读一遍；batch 才能摊薄 W</text>
        </g>

        {/* 面板 5：sample */}
        <g className="p-panel p-panel--sample">
          <rect x="44" y="114" width="632" height="270" rx="10" className="p-card" />
          <text x="60" y="144" className="p-panel-title">采样：logits 经温度、top-k、top-p 过滤后选出一个 token</text>

          <text x="64" y="170" className="p-section">logits（前 8 个候选，示意）</text>
          <line x1="64" y1="328" x2="280" y2="328" className="p-axis" />
          {LOGITS.map((h, i) => (
            <g key={`logit-${i}`}>
              <rect
                x={70 + i * 26}
                y={328 - h}
                width="18"
                height={h}
                rx="3"
                className={`p-logit-bar${i === 0 ? " p-logit-bar--top" : ""}`}
              />
              <text x={79 + i * 26} y="346" textAnchor="middle" className="p-logit-label">{CANDIDATES[i]}</text>
            </g>
          ))}
          <line x1="284" y1="240" x2="304" y2="240" className="p-arrow" markerEnd="url(#p-arrow-a)" />

          <rect x="310" y="166" width="200" height="180" rx="10" className="p-sampler" />
          <text x="326" y="188" className="p-section">sampler</text>
          <text x="326" y="216" className="p-note p-note--ink">① 温度 T：缩放 logits</text>
          <text x="326" y="244" className="p-note p-note--ink">② top-k：只留前 k 个</text>
          <text x="326" y="272" className="p-note p-note--ink">③ top-p：累计概率到 p</text>
          <line x1="326" y1="288" x2="494" y2="288" className="p-rule" />
          <text x="326" y="312" className="p-highlight p-highlight--signal">→ softmax → 按概率采样</text>
          <text x="326" y="332" className="p-note p-note--ink">只改分布，不改模型权重</text>
          <line x1="512" y1="240" x2="530" y2="240" className="p-arrow" markerEnd="url(#p-arrow-a)" />

          <rect x="534" y="196" width="126" height="66" rx="8" className="p-chosen" />
          <text x="546" y="218" className="p-box-text">选出 token</text>
          <text x="546" y="246" className="p-chosen-token">“是”</text>
          <text x="534" y="286" className="p-note p-note--ink p-note--sm">→ 追加到序列</text>
          <text x="534" y="308" className="p-note p-note--ink p-note--sm">停止：EOS / max_tokens</text>
          <text x="534" y="328" className="p-note p-note--ink p-note--sm">否 → 回 decode</text>
          <text x="534" y="346" className="p-note p-note--ink p-note--sm">是 → finished</text>
          <text x="64" y="374" className="p-note">采样只决定下一个 token；温度 / top-k / top-p / 重复惩罚只改分布，不改模型权重</text>
        </g>

        {/* 面板 6：stream */}
        <g className="p-panel p-panel--stream">
          <rect x="44" y="114" width="632" height="270" rx="10" className="p-card" />
          <text x="60" y="144" className="p-panel-title">流式返回：detokenize → SSE 分块 → 客户端边收边显示</text>

          <text x="64" y="170" className="p-section">生成的 token</text>
          {GEN_TOKENS.map((t, i) => (
            <g key={t}>
              <rect x={64 + i * 34} y="178" width="28" height="24" rx="5" className="p-gen-token" />
              <text x={78 + i * 34} y="195" textAnchor="middle" className="p-gen-token-text">{t}</text>
            </g>
          ))}
          <line x1="198" y1="192" x2="216" y2="192" className="p-arrow" markerEnd="url(#p-arrow-a)" />

          <rect x="220" y="166" width="164" height="52" rx="8" className="p-box" />
          <text x="302" y="188" textAnchor="middle" className="p-box-title">detokenize</text>
          <text x="302" y="206" textAnchor="middle" className="p-box-text">token id → 文本</text>
          <line x1="386" y1="192" x2="404" y2="192" className="p-arrow" markerEnd="url(#p-arrow-a)" />

          <text x="410" y="170" className="p-section">SSE 分块（边生成边发）</text>
          {[
            ["chunk 1 · data: 我", "p-chunk p-chunk--1"],
            ["chunk 2 · data: 们", "p-chunk p-chunk--2"],
            ["chunk 3 · data: [DONE]", "p-chunk p-chunk--3 p-chunk--done"],
          ].map(([label, cls], i) => (
            <g key={label} className={cls}>
              <rect x="410" y={178 + i * 32} width="242" height="24" rx="6" className="p-chunk-bg" />
              <text x="422" y={194 + i * 32} className="p-chunk-text">{label}</text>
            </g>
          ))}

          <text x="64" y="290" className="p-section">一次请求的时间线</text>
          <text x="286" y="290" className="p-highlight p-highlight--signal">首 token → TTFT ≈ queue + prefill</text>
          <rect x="64" y="300" width="86" height="24" rx="4" className="p-tl p-tl--queue" />
          <rect x="150" y="300" width="136" height="24" rx="4" className="p-tl p-tl--prefill" />
          <rect x="286" y="300" width="338" height="24" rx="4" className="p-tl p-tl--decode" />
          <rect x="624" y="300" width="36" height="24" rx="4" className="p-tl p-tl--detok" />
          <text x="107" y="316" textAnchor="middle" className="p-tl-label">排队</text>
          <text x="218" y="316" textAnchor="middle" className="p-tl-label">prefill</text>
          <text x="455" y="316" textAnchor="middle" className="p-tl-label">decode：N_out × TPOT</text>
          <text x="642" y="316" textAnchor="middle" className="p-tl-label p-tl-label--sm">detok</text>
          <line x1="286" y1="294" x2="286" y2="334" className="p-ttft-line" />
          {Array.from({ length: 9 }, (_, i) => (
            <line key={`tk-${i}`} x1={286 + i * 42} y1="294" x2={286 + i * 42} y2="300" className="p-tick" />
          ))}
          <line x1="286" y1="338" x2="328" y2="338" className="p-tpot-bracket" />
          <line x1="286" y1="334" x2="286" y2="342" className="p-tpot-bracket" />
          <line x1="328" y1="334" x2="328" y2="342" className="p-tpot-bracket" />
          <text x="307" y="354" textAnchor="middle" className="p-highlight p-highlight--signal">TPOT</text>
          <text x="64" y="374" className="p-note">总时长 ≈ queue + prefill + N_out·TPOT + detok；流式只让首字更早出现，不缩短总时长</text>
        </g>

        {/* 延迟分解条 */}
        <g className="p-ledger">
          <text x="64" y="408" className="p-formula">T_request ≈ T_queue + T_prefill + N_out · TPOT + T_detok</text>
          <text x="660" y="408" textAnchor="end" className="p-formula-note">TTFT ≈ 排队 + prefill</text>
          <g className={`p-led p-led--queue${hot("queue")}`}>
            <rect x="64" y="416" width="84" height="26" rx="5" className="p-led-bg" />
            <text x="106" y="434" textAnchor="middle" className="p-led-label">排队</text>
          </g>
          <g className={`p-led p-led--prefill${hot("prefill")}`}>
            <rect x="148" y="416" width="124" height="26" rx="5" className="p-led-bg" />
            <text x="210" y="434" textAnchor="middle" className="p-led-label">prefill</text>
          </g>
          <g className={`p-led p-led--decode${hot("decode")}`}>
            <rect x="272" y="416" width="340" height="26" rx="5" className="p-led-bg" />
            <text x="442" y="434" textAnchor="middle" className="p-led-label">decode：N_out × TPOT</text>
          </g>
          <g className={`p-led p-led--detok${hot("detok")}`}>
            <rect x="612" y="416" width="44" height="26" rx="5" className="p-led-bg" />
            <text x="634" y="434" textAnchor="middle" className="p-led-label p-led-label--sm">detok</text>
          </g>
        </g>

        {/* 底部观察点 */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 请求生命周期与延迟分解来自 13.3；数值为 7B 级示例</p>
    </div>
  );
}
