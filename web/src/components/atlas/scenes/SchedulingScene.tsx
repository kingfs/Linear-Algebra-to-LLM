import type { SceneProps } from "./types";
import "./SchedulingScene.css";

const CALLOUT: Record<string, [string, string]> = {
  arrive: ["到达", "请求以 λ 到达；L = λW：10 req/s × 5 s = 50 条在系统里"],
  batch: ["批处理", "continuous batching 每步可换人；B↑ 摊薄 W，但 TPOT 变长"],
  kv: ["KV 预算", "B_max ≈ 64 GiB ÷ 16 GiB/条 = 4 条（7B · 32k · FP16）"],
  preempt: ["抢占", "KV 不够：swap 省算力吃带宽；recompute 省显存重复算"],
  latency: ["延迟", "TTFT 看排队 + prefill；SLO 看 P95 / P99，平均会骗人"],
  throughput: ["吞吐", "同样 80 GB：32k ≈ 100 tok/s，8k ≈ 410 tok/s；看 goodput"],
};

const KICKER: Record<string, string> = {
  arrive: "到达 λ = 10 req/s · Little：L = λW",
  batch: "throughput ≈ B / TPOT(B)",
  kv: "B_max ≈ KV budget / KV per sequence",
  preempt: "KV 不足 → swap / recompute / queue",
  latency: "TTFT · TPOT · P95 / P99 · SLO",
  throughput: "goodput = 满足 SLO 的吞吐",
};

const ARRIVALS = ["A · 0.5k", "B · 8k", "C · 32k", "D · 2k"];
const WAITING = ["E · 6k", "F · 2k", "…"];
const SLOTS = [
  { name: "A", size: "0.5k", kv: 2 },
  { name: "B", size: "8k", kv: 14 },
  { name: "C", size: "32k", kv: 56 },
  { name: "D", size: "2k", kv: 4 },
];
const HIST = [20, 34, 48, 56, 46, 38, 30, 24, 18, 14, 10, 6];
const POOL = [
  { label: "A 32k", used: 10 },
  { label: "B 8k", used: 3 },
  { label: "C 32k", used: 10 },
  { label: "D 16k", used: 5 },
];

export default function SchedulingScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.arrive;
  const kicker = KICKER[focus] || KICKER.arrive;

  return (
    <div className={`scene scene--scheduling is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="调度与并发示意：到达与排队、连续批处理、KV 占用、抢占、延迟分位数与吞吐取舍"
        className="scene-svg"
      >
        <title>调度与并发：到达、批处理、KV 预算、抢占、延迟与吞吐</title>
        <defs>
          <marker id="s-arrow-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="s-arrow-s" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
        </defs>

        {/* 标题 */}
        <g className="s-head">
          <text x="44" y="42" className="s-title">调度与并发：batch 摊薄权重，KV 决定能装多少</text>
          <text x="676" y="42" textAnchor="end" className="s-kicker">{kicker}</text>
        </g>

        {/* 顶部：GPU 批处理看板 */}
        <g className="s-board">
          <rect x="44" y="58" width="632" height="150" rx="10" className="s-board-bg" />

          {/* 到达 */}
          <g className="s-arrivals">
            <text x="62" y="80" className="s-board-label">λ = 10 req/s</text>
            {ARRIVALS.map((r, i) => (
              <g key={r}>
                <rect x="62" y={88 + i * 18} width="84" height="16" rx="4" className="s-req-tile" />
                <text x="72" y={100 + i * 18} className="s-req-text">{r}</text>
              </g>
            ))}
          </g>
          <line x1="150" y1="120" x2="173" y2="120" className="s-arrow" markerEnd="url(#s-arrow-a)" />

          {/* 等待队列 */}
          <g className="s-queue-box">
            <rect x="176" y="78" width="112" height="82" rx="8" className="s-queue-bg" />
            <text x="188" y="94" className="s-box-title">waiting</text>
            {WAITING.map((w, i) => (
              <g key={w}>
                <rect x="186" y={100 + i * 20} width="92" height="18" rx="4" className="s-wait-tile" />
                <text x="196" y={113 + i * 20} className="s-wait-text">{w}</text>
              </g>
            ))}
          </g>
          <line x1="292" y1="120" x2="315" y2="120" className="s-arrow" markerEnd="url(#s-arrow-a)" />

          {/* 运行 batch */}
          <g className="s-batch-box">
            <rect x="318" y="74" width="342" height="86" rx="8" className="s-batch-bg" />
            <text x="330" y="86" className="s-box-title">running · 4 slots</text>
            <text x="648" y="86" textAnchor="end" className="s-preempt-tag">evict slot 3 → swap / recompute</text>
            {SLOTS.map((slot, i) => {
              const x = 330 + i * 82;
              return (
                <g key={slot.name} className={`s-slot${i === 3 ? " s-slot--3" : ""}`}>
                  <rect x={x} y="94" width="72" height="52" rx="6" className="s-slot-bg" />
                  <text x={x + 8} y="110" className="s-slot-name">{`slot ${i}`}</text>
                  <text x={x + 8} y="124" className="s-slot-req">{`${slot.name} · ${slot.size}`}</text>
                  <rect x={x + 8} y="130" width="56" height="7" rx="3" className="s-kvbar-track" />
                  <rect x={x + 8} y="130" width={slot.kv} height="7" rx="3" className="s-kvbar-fill" />
                </g>
              );
            })}
            <rect x="576" y="94" width="72" height="52" rx="6" className="s-evict-frame" />
          </g>

          {/* 每步读取 + KV 预算 */}
          <g className="s-wbar">
            <text x="62" y="180" className="s-board-label">每步读 W + ΣKV</text>
            <rect x="172" y="170" width="264" height="10" rx="4" className="s-meter-track" />
            <rect x="172" y="170" width="264" height="10" rx="4" className="s-wbar-fill" />
            <text x="446" y="180" className="s-meter-value">≈ 14 GB + 4×16 GiB ≈ 78 GiB</text>
          </g>
          <g className="s-kvbudget">
            <text x="62" y="200" className="s-board-label">KV 预算 64 GiB</text>
            {[0, 1, 2, 3].map((k) => (
              <g key={`kvseg-${k}`} className={`s-kv-seg${k === 3 ? " s-kv-seg--4" : ""}`}>
                <rect x={172 + k * 66.5} y="190" width="64.5" height="10" rx="3" className="s-kv-seg-bg" />
              </g>
            ))}
            <text x="446" y="200" className="s-meter-value s-kvval s-kvval--normal">4 × 16 GiB = 满载</text>
            <text x="446" y="200" className="s-meter-value s-kvval s-kvval--preempt">5 × 16 GiB &gt; 64 GiB → 抢占 slot 3</text>
          </g>
        </g>

        {/* 面板 1：arrive */}
        <g className="s-panel s-panel--arrive">
          <rect x="44" y="216" width="632" height="246" rx="10" className="s-card" />
          <text x="60" y="242" className="s-panel-title">到达：Little 定律 L = λW —— 平均 50 条在系统里，KV 只装得下 4 条</text>

          <rect x="64" y="256" width="188" height="126" rx="8" className="s-subcard" />
          <text x="78" y="276" className="s-section">Little 定律</text>
          <text x="78" y="306" className="s-formula-big">L = λ · W</text>
          <text x="78" y="330" className="s-mono">λ = 10 req/s</text>
          <text x="78" y="348" className="s-mono">W = 5 s</text>
          <text x="78" y="370" className="s-highlight s-highlight--signal">→ L = 50 条在系统里</text>

          <text x="280" y="272" className="s-section">系统里平均 50 条</text>
          {Array.from({ length: 50 }, (_, i) => (
            <circle
              key={`dot-${i}`}
              cx={282 + (i % 10) * 13}
              cy={288 + Math.floor(i / 10) * 13}
              r="4.5"
              className={i < 4 ? "s-dot-run" : "s-dot-wait"}
            />
          ))}
          <circle cx="286" cy="364" r="4.5" className="s-dot-run" />
          <text x="296" y="368" className="s-note s-note--ink">4 条 running（KV 满载）</text>
          <circle cx="286" cy="384" r="4.5" className="s-dot-wait" />
          <text x="296" y="388" className="s-note s-note--ink">46 条 waiting / 换出</text>

          <rect x="470" y="256" width="190" height="92" rx="8" className="s-subcard" />
          <text x="484" y="276" className="s-highlight s-highlight--signal">KV 只能驻留 4 条</text>
          <text x="484" y="296" className="s-note s-note--ink s-note--sm">32k × 16 GiB/条 → 64 GiB 预算</text>
          <text x="484" y="314" className="s-note s-note--ink s-note--sm">其余 46 条：排队 / 换出</text>
          <text x="484" y="334" className="s-note s-note--ink s-note--sm">→ P95 延迟暴涨</text>
          <text x="470" y="376" className="s-highlight">GPU 没满但很慢？</text>
          <text x="470" y="396" className="s-note s-note--ink">请求在排队，不是模型算得慢</text>
          <text x="470" y="416" className="s-note s-note--ink">先看 queue、KV 与分位数</text>
          <text x="470" y="436" className="s-note s-note--ink">别只看 GPU 利用率</text>
        </g>

        {/* 面板 2：batch */}
        <g className="s-panel s-panel--batch">
          <rect x="44" y="216" width="632" height="246" rx="10" className="s-card" />
          <text x="60" y="242" className="s-panel-title">批处理：静态等最慢的结束；连续批处理每个 decode step 都能换人</text>

          <text x="64" y="264" className="s-section">static batching</text>
          {[
            { label: "A", run: [84, 70], idle: [154, 182] },
            { label: "B", run: [84, 252], idle: null },
            { label: "C", run: [84, 130], idle: [214, 122] },
            { label: "D", run: [84, 54], idle: [138, 198] },
          ].map((row, i) => (
            <g key={`static-${row.label}`}>
              <text x="64" y={280 + i * 18} className="s-gantt-label">{row.label}</text>
              <rect x={row.run[0]} y={270 + i * 18} width={row.run[1]} height="12" rx="3" className="s-gantt-run" />
              {row.idle && (
                <rect x={row.idle[0]} y={270 + i * 18} width={row.idle[1]} height="12" rx="3" className="s-gantt-idle" />
              )}
            </g>
          ))}
          <text x="64" y="356" className="s-note">短请求做完也只能等：整批被最慢的 B 拖住</text>

          <text x="64" y="376" className="s-section">continuous batching</text>
          {[
            { label: "A", parts: [{ x: 84, w: 70, c: "s-gantt-run", t: "" }], join: [{ x: 154, w: 68, c: "s-gantt-new", t: "E" }] },
            { label: "B", parts: [{ x: 84, w: 252, c: "s-gantt-run", t: "" }], join: [] },
            { label: "C", parts: [{ x: 84, w: 132, c: "s-gantt-run", t: "" }], join: [{ x: 216, w: 84, c: "s-gantt-new", t: "F" }] },
            { label: "D", parts: [{ x: 84, w: 54, c: "s-gantt-run", t: "" }], join: [{ x: 138, w: 60, c: "s-gantt-new", t: "G" }] },
          ].map((row, i) => (
            <g key={`cont-${row.label}`}>
              <text x="64" y={396 + i * 15} className="s-gantt-label">{row.label}</text>
              {row.parts.map((p) => (
                <rect key={`p-${row.label}`} x={p.x} y={386 + i * 15} width={p.w} height="11" rx="3" className={p.c} />
              ))}
              {row.join.map((p) => (
                <g key={`j-${p.t}`}>
                  <rect x={p.x} y={386 + i * 15} width={p.w} height="11" rx="3" className={p.c} />
                  <text x={p.x + p.w / 2} y={396 + i * 15} textAnchor="middle" className="s-gantt-join-label">{p.t}</text>
                </g>
              ))}
            </g>
          ))}
          <text x="64" y="456" className="s-note">完成即释放、新请求立刻补位：GPU 不必等整批结束</text>

          <rect x="380" y="256" width="280" height="122" rx="8" className="s-subcard" />
          <text x="394" y="276" className="s-section">吞吐与延迟的公式</text>
          <text x="394" y="302" className="s-formula-mid">throughput ≈ B / TPOT(B)</text>
          <text x="394" y="324" className="s-formula">TPOT(B) ≈ (W + B·KV_seq) / BW</text>
          <line x1="394" y1="336" x2="646" y2="336" className="s-rule" />
          <text x="394" y="354" className="s-note s-note--ink">B↑：权重 W 被摊薄 → 吞吐↑</text>
          <text x="394" y="372" className="s-note s-note--ink">但 B·KV 变大 → TPOT↑</text>

          <rect x="380" y="390" width="280" height="62" rx="8" className="s-subcard" />
          <text x="394" y="408" className="s-section">continuous batching</text>
          <text x="394" y="426" className="s-note s-note--ink">每个 decode step 都可加入 / 移除请求</text>
          <text x="394" y="444" className="s-note s-note--ink">静态：等最慢的结束再走下一批</text>
        </g>

        {/* 面板 3：kv */}
        <g className="s-panel s-panel--kv">
          <rect x="44" y="216" width="632" height="246" rx="10" className="s-card" />
          <text x="60" y="242" className="s-panel-title">KV 占用：B_max ≈ KV budget / KV per sequence —— 32k 只装得下 4 条</text>

          <text x="64" y="264" className="s-section">7B · FP16 · 80 GB 卡：KV 预算约 64 GiB</text>

          <text x="64" y="290" className="s-note s-note--ink">32k：16 GiB / 条</text>
          {[0, 1, 2, 3].map((k) => (
            <rect key={`b32-${k}`} x={196 + k * 40} y="276" width="36" height="18" rx="4" className="s-kv-block s-kv-block--big" />
          ))}
          <text x="360" y="290" className="s-kv-count">4 条</text>

          <text x="64" y="320" className="s-note s-note--ink">8k：4 GiB / 条</text>
          {Array.from({ length: 16 }, (_, k) => (
            <rect key={`b8-${k}`} x={196 + k * 10} y="306" width="8" height="18" rx="2" className="s-kv-block s-kv-block--small" />
          ))}
          <text x="362" y="320" className="s-kv-count">16 条</text>

          <text x="64" y="346" className="s-highlight s-highlight--accent">同样 64 GiB：上下文 ÷4 → 能同时驻留 4 倍序列</text>

          <rect x="64" y="358" width="306" height="90" rx="8" className="s-subcard" />
          <text x="78" y="378" className="s-section">PagedAttention：固定 block（如 16 token/块）</text>
          <text x="78" y="398" className="s-note s-note--ink">每序列占 ceil(T/16) 块；按需增长</text>
          <text x="78" y="418" className="s-note s-note--ink">好处：少碎片、可共享相同前缀 block</text>
          <text x="78" y="438" className="s-note s-note--ink">代价：block 表 / 寻址 / COW；短序列有内部碎片</text>

          <rect x="386" y="256" width="274" height="192" rx="8" className="s-subcard" />
          <text x="398" y="276" className="s-section">KV block 池（示意：4 条序列）</text>
          {POOL.map((row, i) => (
            <g key={row.label}>
              <text x="398" y={300 + i * 24} className="s-pool-label">{row.label}</text>
              {Array.from({ length: 10 }, (_, k) => (
                <rect
                  key={`pool-${row.label}-${k}`}
                  x={432 + k * 20}
                  y={288 + i * 24}
                  width="16"
                  height="16"
                  rx="3"
                  className={k < row.used ? "s-pool-block s-pool-block--used" : "s-pool-block"}
                />
              ))}
            </g>
          ))}
          <text x="398" y="396" className="s-note s-note--ink">按需分配：长序列多占块，短序列少占块</text>
          <text x="398" y="418" className="s-note s-note--ink">同前缀 block 可共享（前缀缓存 / Radix）</text>
          <text x="398" y="438" className="s-note s-note--ink">空闲 block 不足 → 新请求排队或抢占</text>
        </g>

        {/* 面板 4：preempt */}
        <g className="s-panel s-panel--preempt">
          <rect x="44" y="216" width="632" height="246" rx="10" className="s-card" />
          <text x="60" y="242" className="s-panel-title">抢占：KV 不够时 —— swap 省算力吃带宽，recompute 省显存重复算</text>

          <rect x="64" y="270" width="94" height="32" rx="8" className="s-state-box" />
          <text x="111" y="291" textAnchor="middle" className="s-state-text">waiting</text>
          <line x1="162" y1="286" x2="248" y2="286" className="s-arrow" markerEnd="url(#s-arrow-a)" />
          <text x="205" y="266" textAnchor="middle" className="s-note">有 slot + KV</text>

          <rect x="252" y="270" width="114" height="32" rx="8" className="s-state-box s-state-box--run" />
          <text x="309" y="291" textAnchor="middle" className="s-state-text s-state-text--run">running</text>
          <line x1="370" y1="286" x2="552" y2="286" className="s-arrow" markerEnd="url(#s-arrow-a)" />
          <text x="461" y="266" textAnchor="middle" className="s-note">EOS / 停止</text>

          <rect x="556" y="270" width="94" height="32" rx="8" className="s-state-box" />
          <text x="603" y="291" textAnchor="middle" className="s-state-text">finished</text>

          <line x1="309" y1="304" x2="309" y2="330" className="s-arrow" markerEnd="url(#s-arrow-s)" />
          <text x="322" y="322" className="s-note s-note--ink">KV 不够时三选一</text>
          <line x1="160" y1="330" x2="570" y2="330" className="s-bus" />
          {[160, 368, 570].map((x) => (
            <line key={`drop-${x}`} x1={x} y1="330" x2={x} y2="340" className="s-arrow" markerEnd="url(#s-arrow-s)" />
          ))}

          <rect x="64" y="340" width="192" height="88" rx="8" className="s-action-box" />
          <text x="78" y="362" className="s-action-title">swap</text>
          <text x="78" y="382" className="s-note s-note--ink">KV 换到 CPU / 其他池</text>
          <text x="78" y="402" className="s-note s-note--ink">省算力，吃 PCIe 带宽</text>
          <text x="78" y="420" className="s-note s-note--ink">等会儿换回 running</text>

          <rect x="272" y="340" width="192" height="88" rx="8" className="s-action-box" />
          <text x="286" y="362" className="s-action-title">recompute</text>
          <text x="286" y="382" className="s-note s-note--ink">丢掉 KV，重新 prefill</text>
          <text x="286" y="402" className="s-note s-note--ink">省显存，重复算</text>
          <text x="286" y="420" className="s-note s-note--ink">prompt 越长越贵</text>

          <rect x="480" y="340" width="180" height="88" rx="8" className="s-action-box" />
          <text x="494" y="362" className="s-action-title">reject / queue</text>
          <text x="494" y="382" className="s-note s-note--ink">直接排队或拒绝</text>
          <text x="494" y="402" className="s-note s-note--ink">保护已有请求的 SLO</text>
          <text x="494" y="420" className="s-note s-note--ink">新请求 TTFT 变长</text>

          <text x="64" y="450" className="s-note">选择看 KV 大小、PCIe 带宽、prompt 与 SLO；只加并发不加卡 → KV 不足 / 抢占</text>
        </g>

        {/* 面板 5：latency */}
        <g className="s-panel s-panel--latency">
          <rect x="44" y="216" width="632" height="246" rx="10" className="s-card" />
          <text x="60" y="242" className="s-panel-title">延迟：TTFT 看排队 + prefill，TPOT 看每步；SLO 看 P95 / P99 而不是平均</text>

          <text x="64" y="266" className="s-section">一次请求的时间线</text>
          <text x="240" y="266" textAnchor="middle" className="s-highlight s-highlight--signal">TTFT = 排队 + prefill</text>
          <rect x="64" y="288" width="76" height="22" rx="4" className="s-tl s-tl--queue" />
          <rect x="140" y="288" width="100" height="22" rx="4" className="s-tl s-tl--prefill" />
          <rect x="240" y="288" width="160" height="22" rx="4" className="s-tl s-tl--decode" />
          <rect x="400" y="288" width="30" height="22" rx="4" className="s-tl s-tl--detok" />
          <text x="102" y="303" textAnchor="middle" className="s-tl-label">排队</text>
          <text x="190" y="303" textAnchor="middle" className="s-tl-label">prefill</text>
          <text x="320" y="303" textAnchor="middle" className="s-tl-label">decode：N_out × TPOT</text>
          <text x="415" y="303" textAnchor="middle" className="s-tl-label s-tl-label--sm">detok</text>
          <line x1="240" y1="280" x2="240" y2="318" className="s-ttft-line" />
          {Array.from({ length: 6 }, (_, i) => (
            <line key={`st-${i}`} x1={240 + i * 32} y1="314" x2={240 + i * 32} y2="320" className="s-tick" />
          ))}
          <line x1="240" y1="326" x2="272" y2="326" className="s-tpot-bracket" />
          <line x1="240" y1="322" x2="240" y2="330" className="s-tpot-bracket" />
          <line x1="272" y1="322" x2="272" y2="330" className="s-tpot-bracket" />
          <text x="256" y="340" textAnchor="middle" className="s-highlight s-highlight--signal">TPOT</text>
          <line x1="64" y1="350" x2="430" y2="350" className="s-total-bracket" />
          <line x1="64" y1="346" x2="64" y2="354" className="s-total-bracket" />
          <line x1="430" y1="346" x2="430" y2="354" className="s-total-bracket" />
          <text x="64" y="368" className="s-note s-note--ink">T_request ≈ 排队 + prefill + N_out·TPOT + detok</text>

          <text x="64" y="392" className="s-note s-note--ink">• TTFT：排队 + prefill；多用户时瓶颈常在 queue / KV</text>
          <text x="64" y="412" className="s-note s-note--ink">• TPOT：受 batch 与 KV 影响；batch↑ → TPOT↑</text>
          <text x="64" y="432" className="s-note s-note--ink">• 平均会骗人：看 P50 / P95 / P99；SLO 例：P95 TPOT ≤ 50 ms</text>
          <text x="64" y="452" className="s-note s-note--ink">• chunked prefill：长 prompt 切块 → TPOT 更稳、TTFT 可能变长</text>

          <text x="478" y="260" className="s-section">延迟分布（示意）</text>
          {HIST.map((h, i) => (
            <rect key={`h-${i}`} x={478 + i * 15} y={334 - h} width="11" height={h} rx="2" className="s-hist-bar" />
          ))}
          <line x1="478" y1="334" x2="656" y2="334" className="s-axis" />
          <line x1="528" y1="278" x2="528" y2="340" className="s-hist-mark" />
          <line x1="633" y1="278" x2="633" y2="340" className="s-hist-mark s-hist-mark--p95" />
          <text x="528" y="274" textAnchor="middle" className="s-hist-label">P50</text>
          <text x="633" y="274" textAnchor="middle" className="s-hist-label s-hist-label--p95">P95</text>

          <text x="462" y="360" className="s-note s-note--ink">P95 尾巴：排队 / 抢占 / 长 prompt</text>
          <text x="462" y="384" className="s-highlight s-highlight--accent">goodput = 满足 SLO 的吞吐</text>
          <text x="462" y="406" className="s-note s-note--ink">同时看 queue / KV / batch / 分位数</text>
          <text x="462" y="426" className="s-note s-note--ink">只看 GPU 利用率会误判“还有余量”</text>
        </g>

        {/* 面板 6：throughput */}
        <g className="s-panel s-panel--throughput">
          <rect x="44" y="216" width="632" height="246" rx="10" className="s-card" />
          <text x="60" y="242" className="s-panel-title">吞吐：同样 80 GB 卡，32k ≈ 100 tok/s，8k ≈ 410 tok/s；goodput 只算满足 SLO 的</text>

          <rect x="64" y="254" width="308" height="160" rx="8" className="s-subcard" />
          <text x="78" y="276" className="s-note s-note--ink s-note--sm">32k · B_max = 4</text>
          <text x="358" y="276" textAnchor="end" className="s-highlight s-highlight--signal">≈ 100 tok/s</text>
          <rect x="78" y="286" width="280" height="14" rx="5" className="s-thru-track" />
          <rect x="78" y="286" width="68" height="14" rx="5" className="s-thru-fill s-thru-fill--32k" />
          <text x="78" y="318" className="s-note s-note--ink s-note--sm">每步读 14 + 4×16 = 78 GiB ≈ 39 ms/token</text>

          <text x="78" y="346" className="s-note s-note--ink s-note--sm">8k · B_max = 16</text>
          <text x="358" y="346" textAnchor="end" className="s-highlight s-highlight--accent">≈ 410 tok/s</text>
          <rect x="78" y="356" width="280" height="14" rx="5" className="s-thru-track" />
          <rect x="78" y="356" width="280" height="14" rx="5" className="s-thru-fill s-thru-fill--8k" />
          <text x="78" y="388" className="s-note s-note--ink s-note--sm">每步读 14 + 16×4 = 78 GiB ≈ 39 ms/token</text>
          <text x="78" y="406" className="s-note s-note--ink">上下文 ÷4 → 同样显存装 4 倍序列；不是模型变快</text>

          <rect x="388" y="254" width="272" height="196" rx="8" className="s-subcard" />
          <line x1="396" y1="268" x2="410" y2="268" className="s-legend-line s-legend-line--accent" />
          <text x="416" y="272" className="s-legend">throughput</text>
          <line x1="488" y1="268" x2="502" y2="268" className="s-legend-line s-legend-line--signal" />
          <text x="508" y="272" className="s-legend">TPOT(B)</text>
          <line x1="566" y1="268" x2="584" y2="268" className="s-legend-line s-legend-line--slo" />
          <text x="590" y="272" className="s-legend">SLO 上限</text>

          <rect x="404" y="286" width="110" height="102" rx="4" className="s-goodput" />
          <line x1="404" y1="286" x2="404" y2="388" className="s-axis" />
          <line x1="404" y1="388" x2="646" y2="388" className="s-axis" />
          <line x1="404" y1="356" x2="640" y2="356" className="s-slo-line" />
          <text x="410" y="300" className="s-zone-label s-zone-label--accent">goodput 区间</text>
          <text x="522" y="300" className="s-zone-label s-zone-label--signal">超过 SLO：不算 goodput</text>
          <polyline
            points="404,386 451,370 514,347 577,325 640,302"
            className="s-curve s-curve--throughput"
          />
          <polyline
            points="404,385 451,372 514,356 577,340 640,325"
            className="s-curve s-curve--tpot"
          />
          <line x1="514" y1="286" x2="514" y2="388" className="s-slo-drop" />
          <text x="642" y="402" textAnchor="end" className="s-axis-label">batch B →</text>

          <text x="388" y="428" className="s-note s-note--ink">64 并发 × 32k：单卡只驻留 4 条 → 多卡 / 降上下文</text>
          <text x="388" y="444" className="s-note s-note--ink s-note--sm">前缀缓存：T_prefill ≈ (1−h)·T_p（减少重复 prefill）</text>
        </g>

        {/* 底部观察点 */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 数值按 13.4 文档示例：7B · FP16 · 80 GB · 2 TB/s；曲线与直方图为示意</p>
    </div>
  );
}
