import type { SceneProps } from "./types";
import "./ContextScene.css";

const CALLOUT: Record<string, [string, string]> = {
  short: ["训练分布", "训练只见过 0…4k 的相对距离；短上下文里每个 query 都落在分布内"],
  extrapolate: ["直接外推", "超过 4k 的相对距离进入未见区：logits 偏移、softmax 变平"],
  scaling: ["位置缩放", "linear：m′ = m/s 把 32k 压回 4k；短距离分辨率也被压糊"],
  window: ["滑动窗口", "每个 token 只看最近 w 个；KV 从 O(T) 降到 O(w)，窗口外不可见"],
  attention: ["注意力预算", "远距离 logits 进入未见区；linear 又把短距离压糊"],
  budget: ["上下文预算", "32k 全注意力 KV ≈ 16 GiB/条，64 GiB 预算只装得下 4 条"],
};

/* 位置轴：0…32k 映射到 x = 82…644；训练窗口 0…4k 落在最左侧窄带。 */
const TOKENS = [0, 2000, 4000, 8000, 16000, 24000, 32000];
const posX = (p: number) => 82 + (p / 32000) * 562;
const TRAIN_END = posX(4000);

const SHORT_BINS = Array.from({ length: 8 }, (_, i) => i);
const LONG_BINS = Array.from({ length: 16 }, (_, i) => i);
const WINDOW_CELLS = Array.from({ length: 12 }, (_, i) => i);
const ATT_BARS = [92, 76, 52, 44, 48, 38, 42, 34, 38, 32, 34, 28, 30, 26, 28, 24];
const ATT_X = (i: number) => 76 + i * 16;
const SCALE_TICKS = [
  { top: 0, bottom: "0" },
  { top: 8000, bottom: "1k" },
  { top: 16000, bottom: "2k" },
  { top: 24000, bottom: "3k" },
  { top: 32000, bottom: "4k" },
];
const scaleX = (m: number) => 76 + (m / 32000) * 272;

export default function ContextScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.short;

  return (
    <div className={`scene scene--context is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="长上下文外推示意：训练窗口、直接外推的未见距离、位置缩放、滑动窗口、注意力分布与 KV 预算"
        className="scene-svg"
      >
        <title>长上下文外推：训练分布、位置外推、位置缩放、滑动窗口、注意力与上下文预算</title>
        <defs>
          <marker id="ctx-arrow-signal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="ctx-arrow-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
        </defs>

        {/* 标题 */}
        <g className="ctx-head">
          <text x="44" y="42" className="ctx-title">长上下文外推：让没见过的位置仍能分辨远近</text>
          <text x="676" y="42" textAnchor="end" className="ctx-kicker">4k 训练 → 32k 目标 · s = 8</text>
        </g>

        {/* 顶部：位置轴 + 训练窗口 / 目标区 */}
        <g className="ctx-top">
          <rect x="44" y="62" width="632" height="110" rx="10" className="ctx-top-bg" />
          <text x="60" y="86" className="ctx-top-title">位置 m：模型训练时只见过 0…4k</text>
          <text x="660" y="86" textAnchor="end" className="ctx-top-target">目标：32k（8 倍）</text>

          <rect x={posX(0)} y="110" width={TRAIN_END - posX(0)} height="38" rx="5" className="ctx-train-zone" />
          <rect x={TRAIN_END} y="110" width={posX(32000) - TRAIN_END} height="38" rx="5" className="ctx-ood-zone" />

          <line x1="82" y1="129" x2="644" y2="129" className="ctx-ruler" />
          {TOKENS.map((p) => (
            <circle
              key={p}
              cx={posX(p)}
              cy="129"
              r="5"
              className={p <= 4000 ? "ctx-train-dot" : "ctx-ood-dot"}
            />
          ))}

          <line x1={TRAIN_END} y1="104" x2={TRAIN_END} y2="150" className="ctx-boundary" />
          <text x={TRAIN_END + 6} y="104" className="ctx-boundary-label">训练边界 4k</text>

          <text x="82" y="164" className="ctx-pos-label">0</text>
          <text x={TRAIN_END} y="164" textAnchor="middle" className="ctx-pos-label">4k</text>
          <text x={posX(8000)} y="164" textAnchor="middle" className="ctx-pos-label">8k</text>
          <text x={posX(16000)} y="164" textAnchor="middle" className="ctx-pos-label">16k</text>
          <text x={posX(24000)} y="164" textAnchor="middle" className="ctx-pos-label">24k</text>
          <text x="644" y="164" textAnchor="end" className="ctx-pos-label">32k</text>

          <text x="100" y="104" textAnchor="middle" className="ctx-zone-label ctx-zone-label--seen">见过</text>
          <g className="ctx-top-oodmark">
            <text x="400" y="104" textAnchor="middle" className="ctx-zone-label ctx-zone-label--ood">未见：没学过的角度组合</text>
          </g>
          <g className="ctx-top-compress">
            <text x="400" y="104" textAnchor="middle" className="ctx-zone-label ctx-zone-label--seen">m′ = m/8：全部压回训练范围</text>
          </g>
          <g className="ctx-top-window">
            <rect x="490" y="108" width="158" height="42" rx="7" className="ctx-window-box" />
            <text x="644" y="104" textAnchor="end" className="ctx-zone-label ctx-zone-label--seen">只看窗口内最近 w 个</text>
          </g>
          <g className="ctx-top-cost">
            <text x="660" y="104" textAnchor="end" className="ctx-cost-tag">32k 全注意力 KV ≈ 16 GiB / 序列</text>
          </g>
        </g>

        {/* 面板 1：short —— 训练分布 */}
        <g className="ctx-panel ctx-panel--short">
          <rect x="44" y="186" width="632" height="276" rx="10" className="ctx-card" />
          <text x="60" y="214" className="ctx-panel-title">训练分布：每个 query 回看的 key 都落在 0…4k 内</text>

          {/* 4k × 4k 因果注意力矩阵 */}
          <text x="60" y="238" className="ctx-mini-label">query 0…4k ↓</text>
          {SHORT_BINS.map((i) =>
            SHORT_BINS.map((j) => (
              <rect
                key={`short-${i}-${j}`}
                x={76 + j * 20}
                y={246 + i * 20}
                width="18"
                height="18"
                rx="3"
                className={j <= i ? "ctx-cell ctx-cell--seen" : "ctx-cell ctx-cell--future"}
              />
            )),
          )}
          <text x="155" y="424" textAnchor="middle" className="ctx-axis-label">key 0…4k →</text>
          <text x="76" y="444" className="ctx-note">4k × 4k 因果注意力：可见格全部是见过的相对距离</text>

          {/* 见过的相对距离 */}
          <text x="286" y="238" className="ctx-section">模型见过的相对距离 d = m − n</text>
          <rect x="286" y="250" width="358" height="16" rx="5" className="ctx-bar-seen-track" />
          {[0, 1, 2, 3, 4].map((k) => (
            <line key={`st-${k}`} x1={286 + k * 89.5} y1="250" x2={286 + k * 89.5} y2="266" className="ctx-bar-tick" />
          ))}
          <text x="286" y="286" className="ctx-axis-label">0</text>
          <text x="375.5" y="286" textAnchor="middle" className="ctx-axis-label">1k</text>
          <text x="465" y="286" textAnchor="middle" className="ctx-axis-label">2k</text>
          <text x="554.5" y="286" textAnchor="middle" className="ctx-axis-label">3k</text>
          <text x="644" y="286" textAnchor="end" className="ctx-axis-label">4k</text>

          <rect x="286" y="300" width="358" height="140" rx="8" className="ctx-subcard" />
          <text x="300" y="326" className="ctx-note ctx-note--ink">• RoPE 注意力只依赖相对距离 m − n</text>
          <text x="300" y="352" className="ctx-note ctx-note--ink">• 训练长度 T_train 决定模型见过哪些距离</text>
          <text x="300" y="378" className="ctx-note ctx-note--ink">• 短文本里每个 query 都能找到“见过”的 key</text>
          <line x1="300" y1="394" x2="630" y2="394" className="ctx-rule" />
          <text x="300" y="420" className="ctx-highlight ctx-highlight--accent">训练分布内：注意力有明确分辨力</text>
        </g>

        {/* 面板 2：extrapolate —— 直接外推 */}
        <g className="ctx-panel ctx-panel--extrapolate">
          <rect x="44" y="186" width="632" height="276" rx="10" className="ctx-card" />
          <text x="60" y="214" className="ctx-panel-title">直接外推：32k 里只有对角线附近窄带仍落在训练距离内</text>

          {LONG_BINS.map((i) =>
            LONG_BINS.map((j) => {
              const causal = j <= i;
              const seen = causal && i - j <= 2;
              return (
                <rect
                  key={`long-${i}-${j}`}
                  x={76 + j * 10}
                  y={244 + i * 10}
                  width="9"
                  height="9"
                  className={
                    !causal
                      ? "ctx-cell ctx-cell--future"
                      : seen
                        ? "ctx-cell ctx-cell--seen"
                        : "ctx-cell ctx-cell--unseen"
                  }
                />
              );
            }),
          )}
          <text x="155" y="424" textAnchor="middle" className="ctx-axis-label">key 0…32k →</text>
          <rect x="76" y="434" width="10" height="10" rx="2" className="ctx-cell ctx-cell--seen" />
          <text x="90" y="443" className="ctx-legend">见过 d ≤ 4k</text>
          <rect x="154" y="434" width="10" height="10" rx="2" className="ctx-cell ctx-cell--unseen" />
          <text x="168" y="443" className="ctx-legend">未见 d &gt; 4k</text>
          <rect x="236" y="434" width="10" height="10" rx="2" className="ctx-cell ctx-cell--future" />
          <text x="250" y="443" className="ctx-legend">未来</text>

          {/* 距离落在何处 */}
          <text x="290" y="238" className="ctx-section">相对距离 d = m − n 落在哪里？</text>
          <text x="290" y="258" className="ctx-axis-label">见过</text>
          <text x="344" y="258" className="ctx-axis-label ctx-axis-label--ood">未见（OOD）：d &gt; 4k</text>
          <rect x="290" y="266" width="44.5" height="16" rx="4" className="ctx-bar-seen-track" />
          <rect x="334.5" y="266" width="311.5" height="16" rx="4" className="ctx-bar-ood-track" />
          <line x1="334.5" y1="264" x2="334.5" y2="284" className="ctx-boundary" />
          <text x="290" y="302" className="ctx-axis-label">0</text>
          <text x="334.5" y="302" textAnchor="middle" className="ctx-axis-label">4k</text>
          <text x="646" y="302" textAnchor="end" className="ctx-axis-label">32k</text>

          <rect x="290" y="314" width="354" height="132" rx="8" className="ctx-subcard" />
          <text x="304" y="338" className="ctx-note ctx-note--ink">• m − n &gt; 4k：旋转角度进入未见区</text>
          <text x="304" y="360" className="ctx-note ctx-note--ink">• attention logits 偏移，softmax 饱和 / 变平</text>
          <text x="304" y="382" className="ctx-note ctx-note--ink">• 不是不会数位置，而是没学过这种角度组合</text>
          <line x1="304" y1="396" x2="630" y2="396" className="ctx-rule" />
          <text x="304" y="420" className="ctx-highlight ctx-highlight--signal">结果：4k 之后质量下降（示意）</text>
          <text x="304" y="438" className="ctx-note">32k 注意力里只有对角线窄带仍是“见过”的距离</text>
        </g>

        {/* 面板 3：scaling —— 位置缩放 */}
        <g className="ctx-panel ctx-panel--scaling">
          <rect x="44" y="186" width="632" height="276" rx="10" className="ctx-card" />
          <text x="60" y="214" className="ctx-panel-title">位置缩放：把 32k 压回 4k 的角度范围，代价是短距离变糊</text>

          <text x="68" y="240" className="ctx-section">linear scaling：m′ = m / s</text>
          <text x="68" y="258" className="ctx-mono">s = T_target / T_train = 32k / 4k = 8</text>

          <line x1="76" y1="286" x2="348" y2="286" className="ctx-map-axis" />
          {SCALE_TICKS.map(({ top }) => (
            <g key={`top-${top}`}>
              <line x1={scaleX(top)} y1="286" x2={scaleX(top)} y2="296" className="ctx-map-tick" />
              <text x={scaleX(top)} y="274" textAnchor="middle" className="ctx-axis-label">
                {top === 0 ? "0" : `${top / 1000}k`}
              </text>
            </g>
          ))}
          <text x="356" y="290" className="ctx-axis-label">m</text>

          <line x1="76" y1="334" x2="348" y2="334" className="ctx-map-axis" />
          {SCALE_TICKS.map(({ top, bottom }) => (
            <g key={`bot-${bottom}`}>
              <line x1={scaleX(top)} y1="324" x2={scaleX(top)} y2="334" className="ctx-map-tick" />
              <text x={scaleX(top)} y="352" textAnchor="middle" className="ctx-axis-label">{bottom}</text>
              <line
                x1={scaleX(top)}
                y1="290"
                x2={scaleX(top)}
                y2="322"
                className="ctx-map-arrow"
                markerEnd="url(#ctx-arrow-signal)"
              />
            </g>
          ))}
          <text x="356" y="338" className="ctx-axis-label">m′</text>

          <text x="68" y="380" className="ctx-note ctx-note--ink">• s = 8：所有位置压回 0…4k，频率整体 ÷ 8</text>
          <text x="68" y="402" className="ctx-note ctx-note--ink">• 相邻 token 的角度差变成 1/s → 短距离分辨率↓</text>
          <text x="68" y="424" className="ctx-note ctx-note--ink">• 代码 / 精确匹配等局部任务可能变差</text>
          <text x="68" y="448" className="ctx-highlight ctx-highlight--signal">代价：长距离看似“见过”，局部却变糊</text>

          <text x="376" y="238" className="ctx-section">改位置？改频率？少交互？</text>
          <g className="ctx-method">
            <rect x="376" y="248" width="284" height="52" rx="8" className="ctx-method-bg" />
            <circle cx="390" cy="264" r="4" className="ctx-dot-signal" />
            <text x="400" y="266" className="ctx-method-name">linear</text>
            <text x="390" y="281" className="ctx-method-text">m′ = m/s：所有频率一起压</text>
            <text x="390" y="294" className="ctx-method-cost">代价：短距离分辨率↓</text>
          </g>
          <g className="ctx-method">
            <rect x="376" y="308" width="284" height="52" rx="8" className="ctx-method-bg" />
            <circle cx="390" cy="324" r="4" className="ctx-dot-accent" />
            <text x="400" y="326" className="ctx-method-name">NTK-aware</text>
            <text x="390" y="341" className="ctx-method-text">改 base：base · s^(d/(d−2))</text>
            <text x="390" y="354" className="ctx-method-cost">低频扩、高频留；需匹配实现 / 调参</text>
          </g>
          <g className="ctx-method">
            <rect x="376" y="368" width="284" height="52" rx="8" className="ctx-method-bg" />
            <circle cx="390" cy="384" r="4" className="ctx-dot-accent" />
            <text x="400" y="386" className="ctx-method-name">YaRN</text>
            <text x="390" y="401" className="ctx-method-text">NTK-by-parts + 温度 / 注意力缩放</text>
            <text x="390" y="414" className="ctx-method-cost">分频段调参；不是免费午餐</text>
          </g>
          <text x="376" y="444" className="ctx-note">没有一种方法同时保住短距离、长距离与质量</text>
        </g>

        {/* 面板 4：window —— 滑动窗口 */}
        <g className="ctx-panel ctx-panel--window">
          <rect x="44" y="186" width="632" height="276" rx="10" className="ctx-card" />
          <text x="60" y="214" className="ctx-panel-title">滑动窗口：每个 token 只看最近 w 个，KV 从 O(T) 降到 O(w)</text>

          <text x="148" y="258" textAnchor="middle" className="ctx-note">窗口外：看不见</text>
          <text x="331" y="258" textAnchor="end" className="ctx-axis-label ctx-axis-label--signal">当前 q</text>
          {WINDOW_CELLS.map((i) => {
            const inWindow = i >= 8;
            const isQ = i === 11;
            return (
              <g key={`win-${i}`}>
                <rect
                  x={72 + i * 22}
                  y={270}
                  width="18"
                  height="18"
                  rx="4"
                  className={isQ ? "ctx-tok ctx-tok--q" : inWindow ? "ctx-tok ctx-tok--in" : "ctx-tok ctx-tok--out"}
                />
                <line x1={81 + i * 22} y1="288" x2={81 + i * 22} y2={294} className="ctx-tok-stem" />
              </g>
            );
          })}
          <line x1="72" y1="298" x2="246" y2="298" className="ctx-window-bracket" />
          <line x1="72" y1="294" x2="72" y2="302" className="ctx-window-bracket" />
          <line x1="246" y1="294" x2="246" y2="302" className="ctx-window-bracket" />
          <text x="159" y="316" textAnchor="middle" className="ctx-note">窗口外：只能靠全局层 / 状态传递</text>
          <line x1="248" y1="304" x2="340" y2="304" className="ctx-window-bracket ctx-window-bracket--in" />
          <line x1="248" y1="298" x2="248" y2="310" className="ctx-window-bracket ctx-window-bracket--in" />
          <line x1="340" y1="298" x2="340" y2="310" className="ctx-window-bracket ctx-window-bracket--in" />
          <text x="294" y="332" textAnchor="middle" className="ctx-highlight ctx-highlight--accent">窗口 w = 4（示意）</text>

          <text x="64" y="360" className="ctx-note ctx-note--ink">• 每个 query 只看最近 w 个 key</text>
          <text x="64" y="382" className="ctx-note ctx-note--ink">• 窗口内 KV 为 O(w)，不随 T 增长</text>
          <text x="64" y="404" className="ctx-note ctx-note--ink">• 窗口外信息靠全局层 / 状态传递</text>
          <text x="64" y="426" className="ctx-note ctx-note--ink">• 窗口太小 → 跨段关系丢失</text>
          <text x="64" y="448" className="ctx-highlight ctx-highlight--signal">SWA 不是位置外推：减少要交互的位置数</text>

          <text x="382" y="250" className="ctx-mini-label">全注意力 O(T²)</text>
          <text x="494" y="250" className="ctx-mini-label">SWA O(T·w)</text>
          {Array.from({ length: 10 }, (_, i) =>
            Array.from({ length: 10 }, (_, j) => {
              const causal = j <= i;
              const band = causal && i - j <= 3;
              return (
                <g key={`wm-${i}-${j}`}>
                  <rect
                    x={382 + j * 8}
                    y={264 + i * 8}
                    width="7"
                    height="7"
                    className={causal ? "ctx-cell ctx-cell--seen" : "ctx-cell ctx-cell--future"}
                  />
                  <rect
                    x={494 + j * 8}
                    y={264 + i * 8}
                    width="7"
                    height="7"
                    className={band ? "ctx-cell ctx-cell--seen" : causal ? "ctx-cell ctx-cell--masked" : "ctx-cell ctx-cell--future"}
                  />
                </g>
              );
            }),
          )}
          <rect x="382" y="360" width="9" height="9" rx="2" className="ctx-cell ctx-cell--seen" />
          <text x="395" y="369" className="ctx-legend">参与注意力</text>
          <rect x="470" y="360" width="9" height="9" rx="2" className="ctx-cell ctx-cell--masked" />
          <text x="483" y="369" className="ctx-legend">被遮住</text>
          <line x1="382" y1="380" x2="648" y2="380" className="ctx-rule" />
          <text x="382" y="400" className="ctx-note ctx-note--ink">全注意力：KV ∝ T（32k ≈ 16 GiB/序列）</text>
          <text x="382" y="422" className="ctx-note ctx-note--ink">SWA：KV ∝ w，窗口固定时不随 T 增长</text>
          <text x="382" y="444" className="ctx-note ctx-note--ink">混合架构 LFM3：32k KV ≈ 0.38 GiB</text>
        </g>

        {/* 面板 5：attention —— 注意力分布 */}
        <g className="ctx-panel ctx-panel--attention">
          <rect x="44" y="186" width="632" height="276" rx="10" className="ctx-card" />
          <text x="60" y="214" className="ctx-panel-title">外推后的注意力：远距离键进入未见区，权重可能被拉平或异常</text>

          <text x="76" y="242" className="ctx-mini-label">注意力权重 vs 相对距离（示意）</text>
          <text x="92" y="274" textAnchor="middle" className="ctx-zone-label ctx-zone-label--seen">见过</text>
          <text x="220" y="274" textAnchor="middle" className="ctx-zone-label ctx-zone-label--ood">未见（OOD）</text>
          <rect x="76" y="282" width="32" height="106" rx="4" className="ctx-bar-zone-seen" />
          <rect x="108" y="282" width="228" height="106" rx="4" className="ctx-bar-zone-ood" />
          {ATT_BARS.map((h, i) => (
            <rect
              key={`att-${i}`}
              x={ATT_X(i)}
              y={388 - h}
              width="12"
              height={h}
              rx="3"
              className={i < 2 ? "ctx-att-bar ctx-att-bar--seen" : "ctx-att-bar ctx-att-bar--ood"}
            />
          ))}
          <line x1="76" y1="388" x2="336" y2="388" className="ctx-axis" />
          <line x1="108" y1="256" x2="108" y2="394" className="ctx-att-divider" />
          <text x="76" y="408" className="ctx-axis-label">0</text>
          <text x="140" y="408" textAnchor="middle" className="ctx-axis-label">8k</text>
          <text x="204" y="408" textAnchor="middle" className="ctx-axis-label">16k</text>
          <text x="268" y="408" textAnchor="middle" className="ctx-axis-label">24k</text>
          <text x="336" y="408" textAnchor="end" className="ctx-axis-label">32k</text>
          <text x="76" y="430" className="ctx-note">示意：直接外推时，未见距离上的权重不再“该小就小”</text>
          <text x="76" y="448" className="ctx-note">短距离：linear 压成 1/s → 局部先变糊</text>

          <rect x="372" y="230" width="288" height="100" rx="8" className="ctx-subcard" />
          <text x="386" y="252" className="ctx-section">为什么会变</text>
          <text x="386" y="276" className="ctx-note ctx-note--ink">• m − n &gt; 4k：角度组合没在训练中出现</text>
          <text x="386" y="298" className="ctx-note ctx-note--ink">• logits 偏移 → softmax 饱和 / 变平</text>
          <text x="386" y="320" className="ctx-note ctx-note--ink">• YaRN：温度 / 注意力缩放做补偿</text>

          <rect x="372" y="338" width="288" height="112" rx="8" className="ctx-subcard" />
          <text x="386" y="360" className="ctx-section">怎么验证</text>
          <text x="386" y="382" className="ctx-note ctx-note--ink">• needle-in-a-haystack：换位置 / 深度</text>
          <text x="386" y="402" className="ctx-note ctx-note--ink">• 长文 QA / 摘要：跨段推理</text>
          <text x="386" y="422" className="ctx-note ctx-note--ink">• 困惑度随位置；lost in the middle</text>
          <text x="386" y="442" className="ctx-note ctx-note--ink">• 短任务回归：外推后短上下文掉点？</text>
        </g>

        {/* 面板 6：budget —— 上下文预算 */}
        <g className="ctx-panel ctx-panel--budget">
          <rect x="44" y="186" width="632" height="276" rx="10" className="ctx-card" />
          <text x="60" y="214" className="ctx-panel-title">上下文预算：32k 全注意力 KV ≈ 16 GiB/条，80 GB 卡只驻留 4 条</text>

          <text x="64" y="238" className="ctx-mini-label">80 GB 卡 · 7B · FP16（按文档示例）</text>
          <text x="64" y="260" className="ctx-axis-label">权重 14 GB</text>
          <text x="124" y="260" className="ctx-axis-label">KV 预算 ≈ 64 GiB（4 × 16 GiB）</text>
          <rect x="64" y="268" width="52" height="26" rx="5" className="ctx-mem-weight" />
          {[0, 1, 2, 3].map((k) => (
            <rect key={`kvseg-${k}`} x={116 + k * 59} y="268" width="57" height="26" rx="5" className="ctx-mem-kv" />
          ))}
          <rect x="352" y="268" width="8" height="26" rx="3" className="ctx-mem-other" />
          <text x="64" y="314" className="ctx-note ctx-note--ink">KV 预算 64 GiB ÷ 16 GiB/条 = 4 条并发（满载）</text>

          <rect x="64" y="326" width="144" height="82" rx="8" className="ctx-stat-card" />
          <text x="78" y="346" className="ctx-stat-label">32k 上下文</text>
          <text x="78" y="368" className="ctx-stat-big">16 GiB / 条</text>
          <text x="78" y="388" className="ctx-stat-value">4 条并发</text>
          <text x="78" y="402" className="ctx-stat-tag">KV 满载</text>

          <rect x="218" y="326" width="144" height="82" rx="8" className="ctx-stat-card" />
          <text x="232" y="346" className="ctx-stat-label">8k 上下文</text>
          <text x="232" y="368" className="ctx-stat-big">4 GiB / 条</text>
          <text x="232" y="388" className="ctx-stat-value">16 条并发</text>
          <text x="232" y="402" className="ctx-stat-tag ctx-stat-tag--accent">同样 64 GiB</text>

          <rect x="64" y="420" width="298" height="28" rx="6" className="ctx-pill" />
          <text x="78" y="438" className="ctx-note ctx-note--ink">混合 SWA（LFM3 示例）：32k KV ≈ 0.38 GiB/条</text>

          <text x="386" y="246" className="ctx-highlight ctx-highlight--signal">能放进去 ≠ 能用好</text>
          <text x="386" y="272" className="ctx-note ctx-note--ink">• 卡写 128k ≠ 128k 和 4k 一样好</text>
          <text x="386" y="294" className="ctx-note ctx-note--ink">• 评测：needle 各位置 / 深度、长文 QA</text>
          <text x="386" y="316" className="ctx-note ctx-note--ink">• 困惑度随位置、lost in the middle</text>
          <text x="386" y="338" className="ctx-note ctx-note--ink">• 短任务回归：外推后短上下文是否掉点</text>

          <rect x="386" y="356" width="274" height="94" rx="8" className="ctx-subcard" />
          <text x="400" y="376" className="ctx-section">4k → 32k 的务实路径</text>
          <text x="400" y="398" className="ctx-note ctx-note--ink">① NTK/YaRN + 少量长文微调</text>
          <text x="400" y="418" className="ctx-note ctx-note--ink">② 不达标 → 原生长上下文或混合架构</text>
          <text x="400" y="438" className="ctx-note ctx-note--ink">③ 显存不够 → 降上下文 / 量化 KV / 多卡</text>
        </g>

        {/* 底部观察点 */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 数值按 7B / FP16 / 80 GB 文档示例；注意力分布与矩阵为示意</p>
    </div>
  );
}
