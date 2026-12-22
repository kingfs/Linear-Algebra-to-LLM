import type { SceneProps } from "./types";
import "./BackpropScene.css";

const FOCI = ["forward", "loss", "backward", "chain", "gradient", "update"] as const;

const FOCUS_LABEL: Record<string, string> = {
  forward: "前向",
  loss: "损失",
  backward: "反向",
  chain: "链式法则",
  gradient: "梯度裁剪",
  update: "参数更新",
};

const CALLOUT: Record<string, [string, string]> = {
  forward: ["前向", "x=1 → h=w₁x=2 → y=w₂h=4：逐层算激活，缓存中间量"],
  loss: ["损失", "L = ½(y−t)² = ½(4−0)² = 8，∂L/∂y = y−t = 4"],
  backward: ["反向", "从标量 L 逆序回传：先 ∂L/∂y=4，再流到 w₂、h、w₁"],
  chain: ["链式法则", "∂L/∂w₁ = ∂L/∂y·∂y/∂w₁ = 4·2 = 8；深层是 Jacobian 连乘"],
  gradient: ["梯度裁剪", "g=(30,40)，‖g‖=50，c=1 → (0.6,0.8)：只改长度不改方向"],
  update: ["参数更新", "w ← w − η∇L；配合裁剪、预热、QK-norm、z-loss 防 loss spike"],
};

const HEADLINE: Record<string, string> = {
  forward: "前向：输入 x 经过 w₁、w₂ 得到输出 y",
  loss: "损失 L 把误差压成一个标量：反向传播的起点",
  backward: "反向：沿计算图逆序回传梯度",
  chain: "链式法则：局部导数逐层相乘，深层是 Jacobian 连乘",
  gradient: "梯度形状与裁剪：先看方向，再限制长度",
  update: "更新参数：w ← w − η∇L，并用稳定工具箱兜底",
};

export default function BackpropScene({ focus, copy }: SceneProps) {
  const active = (FOCI as readonly string[]).includes(focus) ? focus : "forward";
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.forward;
  const stepNo = FOCI.indexOf(active as (typeof FOCI)[number]) + 1;
  const is = (k: string) => focus === k;
  const updateMode = is("update");

  return (
    <div className={`scene scene--backprop is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="反向传播示意：x=1 经 w₁=2、w₂=2 得 h=2、y=4，loss L=½(4−0)²=8；反向梯度 ∂L/∂y=4、∂L/∂w₁=∂L/∂w₂=8，并用 g=(30,40) 裁剪为 (0.6,0.8) 后更新参数"
        className="scene__svg scene-svg"
      >
        <title>反向传播与稳定性：前向、损失、反向、链式法则、梯度裁剪与参数更新</title>
        <defs>
          <marker id="bp-arrow-fwd" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="bp-arrow-back" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="bp-arrow-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink-soft)" />
          </marker>
        </defs>

        {FOCI.map((k) => (
          <g key={k} className={`bp-head-group bp-head-group--${k}`} aria-hidden={!is(k)}>
            <text x="48" y="34" className="bp-head">{HEADLINE[k]}</text>
          </g>
        ))}
        <text x="680" y="34" textAnchor="end" className="bp-step">
          STEP {String(stepNo).padStart(2, "0")} / 06 · {FOCUS_LABEL[active] || active}
        </text>

        {/* 反向弧与梯度标签 */}
        <g className="bp-back-arcs">
          <path d="M 548 138 C 512 96, 470 96, 444 142" className="bp-back" markerEnd="url(#bp-arrow-back)" />
          <path d="M 388 146 C 350 98, 292 98, 252 142" className="bp-back" markerEnd="url(#bp-arrow-back)" />
          <path d="M 214 146 C 178 98, 128 98, 90 142" className="bp-back" markerEnd="url(#bp-arrow-back)" />
          <text x="494" y="94" className="bp-grad-label">∂L/∂y = 4</text>
          <text x="320" y="94" className="bp-grad-label">∂L/∂h = 8</text>
          <text x="152" y="94" className="bp-grad-label">∂L/∂x = 8</text>
        </g>
        <g className="bp-back-diag">
          <line x1="392" y1="190" x2="338" y2="234" className="bp-back bp-back--diag" markerEnd="url(#bp-arrow-back)" />
          <line x1="222" y1="190" x2="178" y2="234" className="bp-back bp-back--diag" markerEnd="url(#bp-arrow-back)" />
        </g>
        <g className="bp-local">
          <text x="396" y="218" className="bp-local-text">δ·h = 4·2 = 8</text>
          <text x="226" y="218" className="bp-local-text">δ·x = 8·1 = 8</text>
        </g>

        {/* 前向计算链 */}
        <g className="bp-fwd-group">
          <line x1="114" y1="168" x2="136" y2="168" className="bp-fwd" markerEnd="url(#bp-arrow-fwd)" />
          <line x1="178" y1="168" x2="204" y2="168" className="bp-fwd" markerEnd="url(#bp-arrow-fwd)" />
          <line x1="278" y1="168" x2="304" y2="168" className="bp-fwd" markerEnd="url(#bp-arrow-fwd)" />
          <line x1="346" y1="168" x2="376" y2="168" className="bp-fwd" markerEnd="url(#bp-arrow-fwd)" />
          <line x1="450" y1="168" x2="532" y2="168" className="bp-fwd" markerEnd="url(#bp-arrow-fwd)" />
          <line x1="600" y1="246" x2="600" y2="200" className="bp-fwd" markerEnd="url(#bp-arrow-fwd)" />
          <line x1="160" y1="238" x2="160" y2="190" className="bp-fwd" markerEnd="url(#bp-arrow-fwd)" />
          <line x1="326" y1="238" x2="326" y2="190" className="bp-fwd" markerEnd="url(#bp-arrow-fwd)" />
          <text x="472" y="158" className="bp-edge-label">y − t = 4</text>
          <text x="610" y="224" className="bp-edge-label">t</text>
        </g>

        {/* 计算节点 */}
        <g className="bp-node bp-node--x">
          <rect x="50" y="146" width="64" height="44" rx="10" className="bp-node-bg" />
          <text x="82" y="162" textAnchor="middle" className="bp-node-name">x</text>
          <text x="82" y="183" textAnchor="middle" className="bp-node-value">1</text>
        </g>
        <g className="bp-node bp-node--h">
          <rect x="206" y="146" width="72" height="44" rx="10" className="bp-node-bg" />
          <text x="242" y="162" textAnchor="middle" className="bp-node-name">h</text>
          <text x="242" y="183" textAnchor="middle" className="bp-node-value">2</text>
        </g>
        <g className="bp-node bp-node--y">
          <rect x="378" y="146" width="72" height="44" rx="10" className="bp-node-bg" />
          <text x="414" y="162" textAnchor="middle" className="bp-node-name">y</text>
          <text x="414" y="183" textAnchor="middle" className="bp-node-value">4</text>
        </g>
        <g className="bp-node bp-node--t">
          <rect x="556" y="246" width="88" height="38" rx="10" className="bp-node-bg" />
          <text x="600" y="270" textAnchor="middle" className="bp-node-name">t = 0</text>
        </g>
        <g className="bp-node bp-node--loss">
          <rect x="534" y="138" width="140" height="60" rx="12" className="bp-node-bg bp-loss-bg" />
          <text x="604" y="162" textAnchor="middle" className="bp-loss-name">L = ½(y − t)²</text>
          <text x="604" y="184" textAnchor="middle" className="bp-loss-value">L = 8</text>
        </g>

        {/* 乘法节点与权重 */}
        <g className="bp-mult bp-mult--1">
          <circle cx="158" cy="168" r="20" className="bp-mult-bg" />
          <text x="158" y="173" textAnchor="middle" className="bp-mult-text">×w₁</text>
        </g>
        <g className="bp-mult bp-mult--2">
          <circle cx="326" cy="168" r="20" className="bp-mult-bg" />
          <text x="326" y="173" textAnchor="middle" className="bp-mult-text">×w₂</text>
        </g>

        <g className="bp-weight bp-weight--1">
          <rect x="126" y="238" width="68" height="38" rx="9" className="bp-weight-bg" />
          <text x="160" y="256" textAnchor="middle" className="bp-weight-text">w₁ = 2</text>
          <text x="160" y="271" textAnchor="middle" className="bp-weight-new">→ 1.2</text>
        </g>
        <g className="bp-weight bp-weight--2">
          <rect x="292" y="238" width="68" height="38" rx="9" className="bp-weight-bg" />
          <text x="326" y="256" textAnchor="middle" className="bp-weight-text">w₂ = 2</text>
          <text x="326" y="271" textAnchor="middle" className="bp-weight-new">→ 1.2</text>
        </g>

        {/* 权重梯度胶囊 */}
        <g className="bp-pill bp-pill--1">
          <rect x="106" y="282" width="108" height="22" rx="7" className="bp-pill-bg" />
          <text x="160" y="297" textAnchor="middle" className="bp-pill-text">
            {updateMode ? "−η·8 = −0.8" : "∂L/∂w₁ = 8"}
          </text>
        </g>
        <g className="bp-pill bp-pill--2">
          <rect x="272" y="282" width="108" height="22" rx="7" className="bp-pill-bg" />
          <text x="326" y="297" textAnchor="middle" className="bp-pill-text">
            {updateMode ? "−η·8 = −0.8" : "∂L/∂w₂ = 8"}
          </text>
        </g>

        {/* 底部控件舞台 */}
        <g className="bp-widget-frame">
          <rect x="48" y="318" width="632" height="140" rx="12" className="bp-widget-bg" />
        </g>

        {/* 1 forward */}
        <g className="bp-widget bp-widget--forward" aria-hidden={!is("forward")}>
          <text x="64" y="340" className="bp-w-kicker">FORWARD · 前向</text>
          <text x="64" y="366" className="bp-w-big">x = 1 → h = w₁x = 2 → y = w₂h = 4</text>
          <text x="64" y="394" className="bp-w-text">逐层代入；h、y 都要缓存，反向时还要复用</text>
          <text x="64" y="418" className="bp-w-text">先算对数值：y = w₂(w₁x) = 2·2·1 = 4</text>
          <text x="64" y="442" className="bp-w-text">下一步：把 y 与目标 t 送进 loss</text>
          <text x="464" y="362" className="bp-w-kicker">缓存中间量</text>
          <rect x="464" y="374" width="54" height="32" rx="8" className="bp-chip" />
          <text x="491" y="395" textAnchor="middle" className="bp-chip-text">x=1</text>
          <line x1="518" y1="390" x2="534" y2="390" className="bp-chip-arrow" markerEnd="url(#bp-arrow-ink)" />
          <rect x="534" y="374" width="54" height="32" rx="8" className="bp-chip" />
          <text x="561" y="395" textAnchor="middle" className="bp-chip-text">h=2</text>
          <line x1="588" y1="390" x2="604" y2="390" className="bp-chip-arrow" markerEnd="url(#bp-arrow-ink)" />
          <rect x="604" y="374" width="54" height="32" rx="8" className="bp-chip bp-chip--hot" />
          <text x="631" y="395" textAnchor="middle" className="bp-chip-text bp-chip-text--hot">y=4</text>
          <text x="464" y="430" className="bp-w-text">反向时复用 h、y</text>
        </g>

        {/* 2 loss */}
        <g className="bp-widget bp-widget--loss" aria-hidden={!is("loss")}>
          <text x="64" y="340" className="bp-w-kicker">LOSS · 标量损失</text>
          <text x="64" y="366" className="bp-w-big">L = ½(y − t)² = ½(4 − 0)² = 8</text>
          <text x="64" y="394" className="bp-w-text">误差 y − t = 4；∂L/∂y = y − t = 4</text>
          <text x="64" y="418" className="bp-w-text">loss 把输出压成一个标量：反向传播从这里出发</text>
          <text x="64" y="442" className="bp-w-text">y 离 t 越远，L 增长越快</text>
          <rect x="546" y="362" width="112" height="64" rx="10" className="bp-loss-tag" />
          <text x="602" y="386" textAnchor="middle" className="bp-loss-tag-label">标量 L</text>
          <text x="602" y="414" textAnchor="middle" className="bp-loss-tag-value">8</text>
        </g>

        {/* 3 backward */}
        <g className="bp-widget bp-widget--backward" aria-hidden={!is("backward")}>
          <text x="64" y="340" className="bp-w-kicker">BACKWARD · 逆序传播</text>
          <text x="64" y="366" className="bp-w-code">∂L/∂y = y − t = 4</text>
          <text x="64" y="390" className="bp-w-code">∂L/∂h = ∂L/∂y · w₂ = 4 · 2 = 8</text>
          <text x="64" y="414" className="bp-w-code">∂L/∂w₂ = ∂L/∂y · h = 4 · 2 = 8</text>
          <text x="64" y="438" className="bp-w-code">∂L/∂w₁ = ∂L/∂h · x = 8 · 1 = 8</text>
          <text x="430" y="366" className="bp-w-kicker">梯度形状</text>
          <text x="430" y="390" className="bp-w-code">∂L/∂W = δ xᵀ</text>
          <text x="430" y="414" className="bp-w-code">∂L/∂x = Wᵀ δ</text>
          <text x="430" y="438" className="bp-w-text">δ = ∂L/∂y，与 y 同形</text>
        </g>

        {/* 4 chain */}
        <g className="bp-widget bp-widget--chain" aria-hidden={!is("chain")}>
          <text x="64" y="340" className="bp-w-kicker">CHAIN RULE · 链式法则</text>
          <text x="64" y="366" className="bp-w-code">∂L/∂w₁ = ∂L/∂y · ∂y/∂w₁ = 4 · 2 = 8</text>
          <text x="64" y="390" className="bp-w-code">∂L/∂x = J_gᵀ J_fᵀ ∂L/∂h₂</text>
          <text x="64" y="414" className="bp-w-text">深层网络就是这些 Jacobian 的连乘</text>
          <text x="64" y="438" className="bp-w-text">‖A_k⋯A₁‖₂ ≤ ∏‖Aᵢ‖₂：每层最多拉伸 σ_max</text>
          <text x="430" y="366" className="bp-w-kicker">10 层 ×2 的连乘</text>
          <text x="430" y="390" className="bp-w-code">2¹⁰ = 1024 → 梯度爆炸</text>
          <text x="430" y="414" className="bp-w-text">每层乘 2：10 层后放大约 1000 倍</text>
          <text x="430" y="438" className="bp-w-text">残差/归一化/裁剪把乘子拉回 1 附近</text>
        </g>

        {/* 5 gradient */}
        <g className="bp-widget bp-widget--gradient" aria-hidden={!is("gradient")}>
          <text x="64" y="340" className="bp-w-kicker">GRADIENT · 方向与裁剪</text>
          <text x="64" y="366" className="bp-w-code">g = (30, 40)，‖g‖ = 50，阈值 c = 1</text>
          <text x="64" y="390" className="bp-w-code">g_clip = g · min(1, c / ‖g‖) = (0.6, 0.8)</text>
          <text x="64" y="414" className="bp-w-text">只改长度，不改方向：单位方向 g/‖g‖ 不变</text>
          <text x="64" y="438" className="bp-w-text">裁剪后再交给优化器，防止一步走太远</text>
          <text x="430" y="362" className="bp-w-kicker">裁剪前 ‖g‖ = 50</text>
          <rect x="430" y="370" width="234" height="12" rx="5" className="bp-meter-track" />
          <rect x="430" y="370" width="200" height="12" rx="5" className="bp-meter-fill" />
          <text x="430" y="398" className="bp-w-kicker">裁剪后 ‖g‖ = 1</text>
          <rect x="430" y="406" width="234" height="12" rx="5" className="bp-meter-track" />
          <rect x="430" y="406" width="7" height="12" rx="3" className="bp-meter-fill bp-meter-fill--short" />
          <text x="430" y="438" className="bp-w-text">长度 50 → 1，方向相同</text>
        </g>

        {/* 6 update */}
        <g className="bp-widget bp-widget--update" aria-hidden={!is("update")}>
          <text x="64" y="340" className="bp-w-kicker">UPDATE · 更新参数与稳定训练</text>
          <text x="64" y="366" className="bp-w-big">w ← w − η ∂L/∂w</text>
          <text x="64" y="392" className="bp-w-code">w₁：2 − 0.1 × 8 = 1.2（η = 0.1 示意）</text>
          <text x="64" y="416" className="bp-w-code">w₂：2 − 0.1 × 8 = 1.2</text>
          <text x="64" y="440" className="bp-w-text">沿负梯度走一步：η 控制步长</text>
          <text x="430" y="362" className="bp-w-kicker">稳定训练工具箱</text>
          <rect x="430" y="372" width="74" height="22" rx="6" className="bp-tool" />
          <text x="467" y="387" textAnchor="middle" className="bp-tool-text">梯度裁剪</text>
          <rect x="512" y="372" width="86" height="22" rx="6" className="bp-tool" />
          <text x="555" y="387" textAnchor="middle" className="bp-tool-text">学习率预热</text>
          <rect x="606" y="372" width="58" height="22" rx="6" className="bp-tool" />
          <text x="635" y="387" textAnchor="middle" className="bp-tool-text">QK-norm</text>
          <rect x="430" y="400" width="56" height="22" rx="6" className="bp-tool" />
          <text x="458" y="415" textAnchor="middle" className="bp-tool-text">z-loss</text>
          <rect x="494" y="400" width="48" height="22" rx="6" className="bp-tool" />
          <text x="518" y="415" textAnchor="middle" className="bp-tool-text">bf16</text>
          <rect x="550" y="400" width="74" height="22" rx="6" className="bp-tool" />
          <text x="587" y="415" textAnchor="middle" className="bp-tool-text">残差缩放</text>
          <text x="430" y="440" className="bp-w-text">针对 loss spike：clip + warmup + norm</text>
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 两层标量网络 y=w₂w₁x、L=½(y−t)²，x=1、t=0、w₁=w₂=2；裁剪示例 g=(30,40)、c=1</p>
    </div>
  );
}
