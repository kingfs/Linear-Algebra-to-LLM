import type { SceneProps } from "./types";
import "./RopeScene.css";

const CALLOUT: Record<string, [string, string]> = {
  pair: ["成对", "d_k 维拆成 64 对，每对 (2i, 2i+1) 在自己的平面里转"],
  angle: ["角度", "位置 m 让第 i 对指针转过 m·θᵢ（θᵢ 是角速度）"],
  rotate: ["旋转", "q′ₘ = R(mθᵢ) q：只改方向，长度不变"],
  relative: ["相对位置", "Rₘᵀ Rₙ = R(n−m)：点积只依赖相对差 n−m"],
  frequencies: ["多尺度", "θᵢ = base^(−2i/d_k)：从 6 token 到 5.4 万 token 的转速"],
  extrapolate: ["外推", "训练只见过 0.92 rad；32000 要转到 3.7 rad，角度 OOD"],
};

const HEADLINE: Record<string, string> = {
  pair: "每两维一对：64 个独立的小平面，各自旋转",
  angle: "位置 m 决定转角：第 i 对指针转过 m·θᵢ",
  rotate: "旋转矩阵 R(mθᵢ)：只改方向，长度不变",
  relative: "点积只依赖相对位置：绝对转角被抵消",
  frequencies: "频率阶梯：64 对表盘，从 6 个 token 到 5.4 万个 token 转一圈",
  extrapolate: "外推：训练只见过 0.92 rad，32000 却要转到 3.7 rad",
};

const TITLES: Record<string, string> = {
  pair: "成对：64 个二维小平面",
  angle: "位置 m 决定转角 mθᵢ",
  rotate: "旋转矩阵：只转向，不伸缩",
  relative: "点积只依赖相对差 n−m",
  frequencies: "64 对表盘：对数间距",
  extrapolate: "长上下文外推：没见过的角度",
};

const PANEL: Record<string, [string, boolean?][]> = {
  pair: [
    ["d_k = 128 → 64 对", true],
    ["第 i 对 = (x₂ᵢ, x₂ᵢ₊₁)", true],
    ["q 与 k 的同一对共用平面"],
    ["每对独立做一次 2D 旋转"],
    ["θᵢ = base^(−2i/d_k)", true],
    ["不增加任何可学习参数"],
  ],
  angle: [
    ["位置 m = 3"],
    ["示意：θᵢ = 0.5 rad/token"],
    ["mθᵢ = 3 × 0.5 = 1.5 rad", true],
    ["1.5 rad ≈ 85.9°", true],
    ["位置越大，指针转得越多"],
    ["k 也按自己的 n 旋转"],
  ],
  rotate: [
    ["q′ₘ = R(mθᵢ) q", true],
    ["旋转矩阵 R(θ) 是正交阵"],
    ["RᵀR = I，det R = 1", true],
    ["q = (1.879, 0.684)", true],
    ["q′₃ = (−0.549, 1.923)", true],
    ["|q′₃| = |q| = 2", true],
    ["只转向，不伸缩"],
  ],
  relative: [
    ["q′ₘᵀ k′ₙ = qᵀR((n−m)θ)k", true],
    ["m=3, n=5 ⇒ Δ = 2"],
    ["Δθ = (n−m)θ = 1.0 rad", true],
    ["q′ₘᵀ k′ₙ ≈ 1.83", true],
    ["换成 (5,7)：点积仍 ≈ 1.83"],
    ["绝对位置被旋转抵消"],
    ["只依赖相对差 n−m"],
  ],
  frequencies: [
    ["θᵢ = base^(−2i/d_k)", true],
    ["d_k = 128，base = 10⁴", true],
    ["i = 0：θ₀ = 1 rad/token", true],
    ["周期 2π/θ₀ ≈ 6.3 token"],
    ["i = 63：θ₆₃ ≈ 1.16×10⁻⁴", true],
    ["周期 ≈ 5.4×10⁴ token"],
    ["快表盘管词序，慢表盘管段落"],
  ],
  extrapolate: [
    ["训练最长 T = 8000"],
    ["慢表盘 θ₆₃ ≈ 1.16×10⁻⁴", true],
    ["8000：累计 0.92 rad"],
    ["裸外推 32000：3.7 rad"],
    ["→ 角度没见过，分数会偏"],
    ["表现是复读，不是报错"],
  ],
};

const CARD: Record<string, [string, string[]]> = {
  pair: ["位置 0：尚未旋转", ["q = (1.88, 0.68)", "k = (−0.35, −1.97)", "|q| = |k| = 2"]],
  angle: ["示意取值", ["θᵢ = 0.5 rad/token", "m = 3 → 1.5 rad ≈ 85.9°", "q 从 20° 转到 106°"]],
  rotate: [
    "数值（m=3, θ=0.5）",
    ["R(1.5) ≈ [[0.071, −0.997],", " [0.997, 0.071]]", "R(1.5)q = (−0.55, 1.92)"],
  ],
  relative: ["为什么绝对位置消失", ["Rₘᵀ Rₙ = R((n−m)θ)", "m=3, n=5 → R(1.0)", "qᵀ R(1.0) k ≈ 1.83"]],
  frequencies: ["每对的转速", ["θᵢ₊₁/θᵢ = 0.866", "周期每对 ×1.155", "对数坐标下等间距"]],
  extrapolate: [
    "三种选择与代价",
    ["裸外推：角度 OOD", "PI：m′=m/4，短距变糊", "NTK：调大 base", "重训 32k：约 2.1 万元"],
  ],
};

/* 二维平面：|q|=|k|=2，q 基角 20°，k 基角 −100°；θ=0.5 rad/token，m=3，n=5。
   q′ₘ 转 mθ=1.5 rad（约 85.9°），k′ₙ 转 nθ=2.5 rad（约 143.2°）；点积只由 (n−m)θ=1.0 rad 决定。 */
const CX = 220;
const CY = 270;
const Q_BASE = { x: 323.37, y: 232.38 };
const K_BASE = { x: 200.9, y: 378.33 };
const Q_M = { x: 189.78, y: 164.23 };
const K_N = { x: 300.13, y: 194.64 };

const FREQ_I = [0, 9, 18, 27, 36, 45, 54, 63];
const FREQ_BARS = FREQ_I.map((i, k) => {
  const period = (2 * Math.PI) / 10 ** (-i / 16);
  const y = 400 - (Math.log10(period) / 5) * 250;
  return { i, period, y, x: 122 + k * 40 };
});

const EX_X0 = 84;
const EX_X1 = 432;
const EX_Y0 = 392;
const theta63 = 10 ** (-63 / 16);
const exX = (m: number) => EX_X0 + (m / 32000) * (EX_X1 - EX_X0);
const exY = (a: number) => EX_Y0 - a * 59;
const EX_8000 = { x: exX(8000), y: exY(8000 * theta63) };
const EX_32000 = { x: exX(32000), y: exY(32000 * theta63) };
const EX_PI_Y = exY(8000 * theta63);

const TOKENS = [0, 1, 2, 3, 4, 5, 6, 7];
const PAIRS = [0, 1, 2, 3];

export default function RopeScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.pair;
  const headline = HEADLINE[focus] || HEADLINE.pair;
  const title = TITLES[focus] || TITLES.pair;
  const lines = PANEL[focus] || PANEL.pair;
  const card = CARD[focus] || CARD.pair;
  const is = (k: string) => focus === k;
  const planeOn = is("pair") || is("angle") || is("rotate") || is("relative");
  const tokenOn = is("angle") || is("rotate") || is("relative");

  return (
    <div className={`scene scene--rope is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="RoPE 旋转位置编码示意：每两维成对；位置 m 旋转 mθ；旋转矩阵保长度；点积只依赖相对位置 n−m；64 对频率按几何级数分布；长上下文外推时角度超出训练范围"
        className="scene-svg"
      >
        <title>RoPE 旋转位置编码：成对旋转、相对位置、频率阶梯与外推</title>
        <defs>
          <marker id="rope-arrow-q" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="rope-arrow-k" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="rope-arrow-axis" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink-faint)" />
          </marker>
        </defs>

        <text x="54" y="38" className="rope-headline">{headline}</text>
        <text x="680" y="38" className="rope-tag" textAnchor="end">d_k = 128 · base = 10⁴</text>

        {/* 维度对条 */}
        <g className="rope-pairs" aria-hidden={!is("pair")}>
          <text x="52" y="79" className="rope-strip-label" textAnchor="end">维度对</text>
          {PAIRS.map((p) => (
            <g key={p}>
              {[0, 1].map((k) => {
                const dim = p * 2 + k;
                const on = dim === 2 || dim === 3;
                return (
                  <g key={dim} className={on ? "rope-pair-cell rope-pair-cell--on" : "rope-pair-cell"}>
                    <rect x={64 + p * 90 + k * 40} y="66" width="36" height="28" rx="6" />
                    <text x={64 + p * 90 + k * 40 + 18} y="85" textAnchor="middle">{dim}</text>
                  </g>
                );
              })}
              <text
                x={64 + p * 90 + 38}
                y="60"
                textAnchor="middle"
                className={p === 1 ? "rope-pair-lab rope-pair-lab--on" : "rope-pair-lab"}
              >
                i = {p}
              </text>
            </g>
          ))}
          <text x="416" y="85" className="rope-strip-note">共 64 对</text>
        </g>

        {/* token 位置条 */}
        <g className="rope-tokens" aria-hidden={!tokenOn}>
          <text x="52" y="85" className="rope-strip-label" textAnchor="end">位置</text>
          {TOKENS.map((k) => {
            const cls = [
              "rope-tok",
              k === 3 ? "rope-tok--m" : "",
              k === 5 ? "rope-tok--n" : "",
            ]
              .filter(Boolean)
              .join(" ");
            return (
              <g key={k} className={cls}>
                <rect x={64 + k * 44} y="66" width="36" height="28" rx="6" />
                <text x={64 + k * 44 + 18} y="85" textAnchor="middle">{k}</text>
              </g>
            );
          })}
          <text x={64 + 3 * 44 + 18} y="60" className="rope-pos-m" textAnchor="middle">m</text>
          <text x={64 + 5 * 44 + 18} y="60" className="rope-pos-n" textAnchor="middle">n</text>
        </g>

        {/* 二维平面 */}
        <g className="rope-plane" aria-hidden={!planeOn}>
          <circle cx={CX} cy={CY} r="122" className="rope-orbit" />
          <line x1="90" y1="270" x2="364" y2="270" className="rope-axis" markerEnd="url(#rope-arrow-axis)" />
          <line x1="220" y1="410" x2="220" y2="126" className="rope-axis" markerEnd="url(#rope-arrow-axis)" />
          <text x="352" y="288" className="rope-axis-label">2i</text>
          <text x="230" y="142" className="rope-axis-label">2i+1</text>
          <text x="206" y="290" className="rope-axis-label">0</text>

          <g className="rope-base-q" aria-hidden={!is("pair") && !is("relative")}>
            <line x1={CX} y1={CY} x2={Q_BASE.x} y2={Q_BASE.y} markerEnd="url(#rope-arrow-q)" />
            <text x="346" y="214" className="rope-vec-label rope-vec-label--q">q</text>
          </g>
          <g className="rope-base-k" aria-hidden={!is("pair") && !is("relative")}>
            <line x1={CX} y1={CY} x2={K_BASE.x} y2={K_BASE.y} markerEnd="url(#rope-arrow-k)" />
            <text x="188" y="396" className="rope-vec-label rope-vec-label--k" textAnchor="end">k</text>
          </g>

          <g className="rope-arc-m" aria-hidden={!is("angle") && !is("rotate")}>
            <path d="M 293.3 243.32 A 78 78 0 0 0 198.57 195.0" className="rope-angle-arc" />
            <text x="258" y="188" className="rope-arc-label">mθ = 1.5 rad</text>
          </g>
          <g className="rope-arc-d" aria-hidden={!is("relative")}>
            <path d="M 263.71 228.9 A 60 60 0 0 0 203.52 212.31" className="rope-delta-arc" />
            <line x1="242" y1="218" x2="346" y2="234" className="rope-arc-leader" />
            <text x="352" y="238" className="rope-arc-label rope-arc-label--rel">Δθ = 1.0 rad</text>
          </g>

          <g className="rope-qm" aria-hidden={!(is("angle") || is("rotate") || is("relative"))}>
            <line x1={CX} y1={CY} x2={Q_M.x} y2={Q_M.y} markerEnd="url(#rope-arrow-q)" />
            <text x="176" y="152" className="rope-vec-label rope-vec-label--q" textAnchor="end">q′ₘ</text>
          </g>
          <g className="rope-kn" aria-hidden={!is("relative")}>
            <line x1={CX} y1={CY} x2={K_N.x} y2={K_N.y} markerEnd="url(#rope-arrow-k)" />
            <text x="310" y="188" className="rope-vec-label rope-vec-label--k">k′ₙ</text>
          </g>

          <g className="rope-proj" aria-hidden={!is("rotate")}>
            <line x1={Q_M.x} y1={Q_M.y} x2={Q_M.x} y2={CY} className="rope-proj-line" />
            <line x1={Q_M.x} y1={Q_M.y} x2={CX} y2={Q_M.y} className="rope-proj-line" />
            <circle cx={Q_M.x} cy={CY} r="3" className="rope-proj-dot" />
            <circle cx={CX} cy={Q_M.y} r="3" className="rope-proj-dot" />
          </g>

          <g className="rope-tag-pair" aria-hidden={!is("pair")}>
            <rect x="62" y="102" width="196" height="24" rx="12" className="rope-tag-bg" />
            <text x="160" y="118" className="rope-tag-text" textAnchor="middle">位置 0：q、k 尚未旋转</text>
          </g>
          <g className="rope-tag-angle" aria-hidden={!is("angle")}>
            <rect x="62" y="102" width="196" height="24" rx="12" className="rope-tag-bg" />
            <text x="160" y="118" className="rope-tag-text" textAnchor="middle">m = 3 → 1.5 rad ≈ 85.9°</text>
          </g>
          <g className="rope-tag-rotate" aria-hidden={!is("rotate")}>
            <rect x="62" y="102" width="196" height="24" rx="12" className="rope-tag-bg" />
            <text x="160" y="118" className="rope-tag-text" textAnchor="middle">|q′ₘ| = 2：只转向，不伸缩</text>
          </g>
          <g className="rope-tag-relative" aria-hidden={!is("relative")}>
            <rect x="62" y="102" width="196" height="24" rx="12" className="rope-tag-bg" />
            <text x="160" y="118" className="rope-tag-text" textAnchor="middle">q′ₘᵀ k′ₙ ≈ 1.83（Δ=2）</text>
          </g>
        </g>

        {/* 频率阶梯 */}
        <g className="rope-freq" aria-hidden={!is("frequencies")}>
          <rect x="48" y="106" width="400" height="342" rx="14" className="rope-chart-bg" />
          <text x="68" y="134" className="rope-chart-title">转一圈所需 token 数（对数刻度）</text>
          <line x1="88" y1="400" x2="432" y2="400" className="rope-chart-axis" />
          <line x1="88" y1="150" x2="88" y2="408" className="rope-chart-axis" />
          {[
            [350, "10¹"],
            [250, "10³"],
            [150, "10⁵"],
          ].map(([y, label]) => (
            <g key={String(label)}>
              <line x1="88" y1={y as number} x2="432" y2={y as number} className="rope-gridline" />
              <text x="80" y={(y as number) + 4} className="rope-tick" textAnchor="end">{label}</text>
            </g>
          ))}
          {FREQ_BARS.map((bar, k) => (
            <g
              key={bar.i}
              className={`rope-bar ${k <= 1 ? "rope-bar--fast" : k >= 6 ? "rope-bar--slow" : "rope-bar--mid"}`}
            >
              <rect x={bar.x - 14} y={bar.y} width="28" height={400 - bar.y} rx="4" />
              <text x={bar.x} y="416" textAnchor="middle" className="rope-tick">{bar.i}</text>
            </g>
          ))}
          <text x="122" y="353" className="rope-bar-note rope-bar-note--fast" textAnchor="middle">≈6.3</text>
          <text x="402" y="157" className="rope-bar-note rope-bar-note--slow" textAnchor="middle">≈5.4 万</text>
          <text x="88" y="440" className="rope-chart-foot">维度对 i（64 对中抽样 8 个，按几何级数分布）</text>
        </g>

        {/* 外推图 */}
        <g className="rope-extrap" aria-hidden={!is("extrapolate")}>
          <rect x="48" y="106" width="400" height="342" rx="14" className="rope-chart-bg" />
          <text x="68" y="134" className="rope-chart-title">慢表盘 i=63：累计转角 m·θ₆₃</text>
          <rect x={EX_X0} y="154" width={EX_8000.x - EX_X0} height="238" className="rope-region rope-region--train" />
          <rect x={EX_8000.x} y="154" width={EX_X1 - EX_8000.x} height="238" className="rope-region rope-region--extrap" />
          <text x="90" y="172" className="rope-region-label rope-region-label--train">训练见过</text>
          <text x="182" y="172" className="rope-region-label rope-region-label--extrap">裸外推</text>
          {[0, 1, 2, 3, 4].map((v) => (
            <g key={v}>
              <line x1={EX_X0} y1={exY(v)} x2={EX_X1} y2={exY(v)} className="rope-gridline" />
              <text x="78" y={exY(v) + 4} className="rope-tick" textAnchor="end">{v}</text>
            </g>
          ))}
          <line x1="80" y1="392" x2="438" y2="392" className="rope-chart-axis" />
          <line x1="84" y1="150" x2="84" y2="398" className="rope-chart-axis" />
          {[
            [0, "0"],
            [8000, "8000"],
            [16000, "16000"],
            [24000, "24000"],
            [32000, "32000"],
          ].map(([m, label]) => (
            <text key={label} x={exX(m as number)} y="408" className="rope-tick" textAnchor="middle">{label}</text>
          ))}
          <line x1={EX_X0} y1={EX_Y0} x2={EX_8000.x} y2={EX_8000.y} className="rope-extrap-line rope-extrap-line--train" />
          <line x1={EX_8000.x} y1={EX_8000.y} x2={EX_32000.x} y2={EX_32000.y} className="rope-extrap-line rope-extrap-line--bare" />
          <line x1={EX_X0} y1={EX_PI_Y} x2={EX_X1} y2={EX_PI_Y} className="rope-pi-line" />
          <circle cx={EX_8000.x} cy={EX_8000.y} r="5" className="rope-mark rope-mark--train" />
          <circle cx={EX_32000.x} cy={EX_32000.y} r="5" className="rope-mark rope-mark--signal" />
          <text x="88" y="272" className="rope-anno">训练上限 8000 → 0.92 rad</text>
          <text x="428" y="166" className="rope-anno rope-anno--signal" textAnchor="end">32000 → 3.7 rad</text>
          <text x="300" y="330" className="rope-anno rope-anno--amber" textAnchor="middle">PI：位置 ÷4 → 拉回 0.92 rad</text>
          <text x="356" y="204" className="rope-anno rope-anno--signal" textAnchor="middle">裸外推线</text>
          <text x="258" y="432" className="rope-chart-foot" textAnchor="middle">位置 m（token）</text>
        </g>

        {/* 右侧说明面板 */}
        <g className="rope-panel">
          <rect x="466" y="58" width="214" height="392" rx="12" className="rope-panel-bg" />
          <text x="482" y="80" className="rope-panel-kicker">RoPE · 第 i 对维度</text>
          <text x="482" y="102" className="rope-panel-title">{title}</text>
          <line x1="482" y1="114" x2="664" y2="114" className="rope-panel-divider" />
          {lines.map(([t, mono], i) => (
            <text key={`${t}-${i}`} x="482" y={138 + i * 23} className={mono ? "rope-p-line rope-p-mono" : "rope-p-line"}>
              {t}
            </text>
          ))}
          <rect x="478" y="292" width="190" height="142" rx="10" className="rope-card-bg" />
          <text x="490" y="314" className="rope-card-title">{card[0]}</text>
          {card[1].map((t, i) => (
            <text key={`${t}-${i}`} x="490" y={340 + i * 22} className="rope-card-line">{t}</text>
          ))}
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 第 i 对旋转：θ=0.5 rad/token，m=3、n=5；频率示例取 d_k=128、base=10⁴</p>
    </div>
  );
}
