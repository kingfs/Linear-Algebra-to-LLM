import type { SceneProps } from "./types";
import "./SpaceScene.css";

const FOCI = ["span", "independence", "basis", "coordinates", "rank", "subspace"] as const;

const FOCUS_LABEL: Record<string, string> = {
  span: "张成",
  independence: "线性无关",
  basis: "基",
  coordinates: "坐标",
  rank: "秩",
  subspace: "子空间",
};

const CALLOUT: Record<string, [string, string]> = {
  span: ["张成", "span{b₁,b₂}：所有线性组合，铺满平面 R²"],
  independence: ["线性无关", "c₁b₁ + c₂b₂ = 0 只有零解；b₃ = b₁ + b₂ 是冗余"],
  basis: ["基", "无关 + 张成 = 基：不多不少，每个向量坐标唯一"],
  coordinates: ["坐标", "v = 2b₁ + 1·b₂ → [v]_B = (2, 1)ᵀ；换基坐标变，向量不变"],
  rank: ["秩", "rank = 独立方向数 = dim span：3 个向量可能只有 2 个方向"],
  subspace: ["子空间", "过原点 + 对加法/数乘封闭；W = span{b₁} ⊂ R²，dim W = 1"],
};

const VERDICT: Record<string, string> = {
  span: "铺满 R²：任意 v 都能表示",
  independence: "b₁,b₂ 无关；b₃ 冗余",
  basis: "无关 ✓ + 张成 ✓ = 基",
  coordinates: "v = 2b₁ + 1b₂ → (2, 1)",
  rank: "rank = 2：2 个独立方向",
  subspace: "W ⊂ R²，dim W = 1",
};

const ROWS: { key: string; no: string; title: string; value: string }[] = [
  { key: "span", no: "01", title: "张成", value: "span{b₁,b₂} = R²" },
  { key: "independence", no: "02", title: "线性无关", value: "c₁b₁ + c₂b₂ = 0 ⇒ c₁=c₂=0" },
  { key: "basis", no: "03", title: "基", value: "B = {b₁,b₂}：无关 + 张成" },
  { key: "coordinates", no: "04", title: "坐标", value: "[v]_B = (2, 1)ᵀ" },
  { key: "rank", no: "05", title: "秩", value: "rank = 2 = 独立方向数" },
  { key: "subspace", no: "06", title: "子空间", value: "W = span{b₁} ⊂ R²" },
];

/* 平面坐标：像素 = 原点 + (x, -y) × 42；b₁=(2.2,0.4)，b₂=(-0.7,2.2) */
const LATTICE: { x: number; y: number }[] = [];
for (let a = -3; a <= 3; a += 1) {
  for (let b = -3; b <= 3; b += 1) {
    if (a === 0 && b === 0) continue;
    const x = 240 + 42 * (a * 2.2 - b * 0.7);
    const y = 305 - 42 * (a * 0.4 + b * 2.2);
    if (x >= 62 && x <= 418 && y >= 86 && y <= 428) LATTICE.push({ x, y });
  }
}

const W_POINTS = [
  { x: 147.6, y: 321.8, label: "−b₁" },
  { x: 240, y: 305, label: "" },
  { x: 332.4, y: 288.2, label: "" },
  { x: 424.8, y: 271.4, label: "2b₁" },
];

export default function SpaceScene({ focus, copy }: SceneProps) {
  const active = (FOCI as readonly string[]).includes(focus) ? focus : "span";
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.span;
  const stepNo = FOCI.indexOf(active as (typeof FOCI)[number]) + 1;
  const is = (k: string) => focus === k;
  const verdict = VERDICT[focus] || VERDICT.span;

  return (
    <div className={`scene scene--space is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="向量空间示意：R² 平面上的张成、线性无关、基、坐标、秩与子空间"
        className="scene__svg scene-svg"
      >
        <title>向量空间：张成、线性无关、基、坐标、秩与子空间</title>
        <defs>
          <marker id="spc-arrow-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="spc-arrow-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink)" />
          </marker>
          <marker id="spc-arrow-signal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
        </defs>

        <text x="44" y="44" className="spc-head">R² 平面 · 两个坐标轴</text>
        <text x="678" y="44" textAnchor="end" className="spc-step">
          STEP {String(stepNo).padStart(2, "0")} / 06 · {FOCUS_LABEL[active] || active}
        </text>

        {/* 坐标网格 */}
        <g className="spc-grid" aria-hidden="true">
          {[-4, -3, -2, -1, 1, 2, 3, 4].map((k) => (
            <line key={`v${k}`} x1={240 + k * 42} y1="84" x2={240 + k * 42} y2="432" className="spc-grid-line" />
          ))}
          {[-3, -2, -1, 1, 2, 3, 4, 5].map((k) => (
            <line key={`h${k}`} x1="56" y1={305 - k * 42} x2="426" y2={305 - k * 42} className="spc-grid-line" />
          ))}
          <line x1="56" y1="305" x2="426" y2="305" className="spc-axis" />
          <line x1="240" y1="84" x2="240" y2="432" className="spc-axis" />
          <text x="434" y="319" className="spc-axis-label">x</text>
          <text x="248" y="70" className="spc-axis-label">y</text>
          <text x="228" y="323" textAnchor="end" className="spc-axis-label">O</text>
        </g>

        {/* 1 拍：张成——整张平面都被线性组合铺满 */}
        <g className="spc-span" aria-hidden={!is("span")}>
          <rect x="48" y="76" width="384" height="362" rx="12" className="spc-span-plane" />
          {LATTICE.map((p, i) => (
            <circle key={i} cx={p.x} cy={p.y} r="3" className="spc-lattice-dot" />
          ))}
          <g className="spc-note">
            <rect x="58" y="82" width="274" height="52" rx="10" className="spc-note-bg" />
            <text x="70" y="102" className="spc-note-title">span{"{b₁,b₂}"} = R²：铺满整个平面</text>
            <text x="70" y="121" className="spc-note-sub">每个点都能写成 c₁b₁ + c₂b₂</text>
          </g>
        </g>

        {/* 2 拍：线性无关——b₃ = b₁ + b₂ 是多余方向 */}
        <g className="spc-indep" aria-hidden={!is("independence")}>
          <path d="M240 305 L332.4 288.2 L303 195.8 L210.6 212.6 Z" className="spc-para" />
          <line x1="240" y1="305" x2="303" y2="195.8" className="spc-b3" markerEnd="url(#spc-arrow-signal)" />
          <text x="310" y="187" className="spc-vec-label spc-vec-label--b3">b₃</text>
          <g className="spc-note">
            <rect x="58" y="82" width="274" height="52" rx="10" className="spc-note-bg" />
            <text x="70" y="102" className="spc-note-title">b₁,b₂ 无关；b₃ = b₁ + b₂ 冗余</text>
            <text x="70" y="121" className="spc-note-sub">c₁b₁ + c₂b₂ = 0 只有 c₁ = c₂ = 0</text>
          </g>
        </g>

        {/* 3 拍：基——无关 + 张成，不多不少 */}
        <g className="spc-basis" aria-hidden={!is("basis")}>
          <path d="M240 305 L332.4 288.2 L303 195.8 L210.6 212.6 Z" className="spc-para spc-para--basis" />
          <circle cx="332.4" cy="288.2" r="9" className="spc-ring" />
          <circle cx="210.6" cy="212.6" r="9" className="spc-ring" />
          <g className="spc-note">
            <rect x="58" y="82" width="274" height="52" rx="10" className="spc-note-bg" />
            <text x="70" y="102" className="spc-note-title">基 B = {"{b₁,b₂}"}：无关 ✓ + 张成 ✓</text>
            <text x="70" y="121" className="spc-note-sub">不多不少：每个 v 的坐标都唯一</text>
          </g>
        </g>

        {/* 4 拍：坐标——v = 2b₁ + 1·b₂ */}
        <g className="spc-coords" aria-hidden={!is("coordinates")}>
          <line x1="240" y1="305" x2="424.8" y2="271.4" className="spc-coord-b1" markerEnd="url(#spc-arrow-accent)" />
          <line x1="424.8" y1="271.4" x2="395.4" y2="179" className="spc-coord-b2" markerEnd="url(#spc-arrow-ink)" />
          <line x1="240" y1="305" x2="395.4" y2="179" className="spc-coord-v" markerEnd="url(#spc-arrow-signal)" />
          <text x="372" y="296" className="spc-coord-label spc-coord-label--b1">2b₁</text>
          <text x="408" y="238" textAnchor="end" className="spc-coord-label spc-coord-label--b2">+1·b₂</text>
          <g className="spc-note">
            <rect x="58" y="82" width="274" height="52" rx="10" className="spc-note-bg" />
            <text x="70" y="102" className="spc-note-title">v = 2b₁ + 1·b₂ → [v]_B = (2, 1)ᵀ</text>
            <text x="70" y="121" className="spc-note-sub">换一组基，坐标会变；向量本身不变</text>
          </g>
        </g>

        {/* 5 拍：秩——独立方向的个数 */}
        <g className="spc-rank" aria-hidden={!is("rank")}>
          <line x1="240" y1="305" x2="303" y2="195.8" className="spc-b3" markerEnd="url(#spc-arrow-signal)" />
          <text x="310" y="187" className="spc-vec-label spc-vec-label--b3">b₃</text>
          <rect x="62" y="392" width="70" height="30" rx="8" className="spc-chip" />
          <text x="97" y="411" textAnchor="middle" className="spc-chip-text">b₁ ✓</text>
          <rect x="138" y="392" width="70" height="30" rx="8" className="spc-chip" />
          <text x="173" y="411" textAnchor="middle" className="spc-chip-text">b₂ ✓</text>
          <rect x="214" y="392" width="88" height="30" rx="8" className="spc-chip spc-chip--signal" />
          <text x="258" y="411" textAnchor="middle" className="spc-chip-text">b₃ 冗余</text>
          <g className="spc-note">
            <rect x="58" y="82" width="274" height="52" rx="10" className="spc-note-bg" />
            <text x="70" y="102" className="spc-note-title">3 个向量：b₁ ✓、b₂ ✓、b₃ 冗余</text>
            <text x="70" y="121" className="spc-note-sub">独立方向数 = 2 = rank = dim span</text>
          </g>
        </g>

        {/* 6 拍：子空间——过原点、对加法与数乘封闭 */}
        <g className="spc-subspace" aria-hidden={!is("subspace")}>
          <line x1="73.68" y1="335.24" x2="429.42" y2="270.56" className="spc-w-glow" />
          <line x1="73.68" y1="335.24" x2="429.42" y2="270.56" className="spc-w-line" />
          <circle cx="240" cy="305" r="11" className="spc-origin-ring" />
          {W_POINTS.map((p, i) => (
            <circle key={i} cx={p.x} cy={p.y} r="5" className="spc-w-point" />
          ))}
          <text x="136" y="342" textAnchor="end" className="spc-w-label">−b₁</text>
          <text x="428" y="296" textAnchor="end" className="spc-w-label">2b₁</text>
          <rect x="62" y="392" width="94" height="30" rx="8" className="spc-chip spc-chip--hot" />
          <text x="109" y="411" textAnchor="middle" className="spc-chip-text">dim W = 1</text>
          <rect x="164" y="392" width="94" height="30" rx="8" className="spc-chip" />
          <text x="211" y="411" textAnchor="middle" className="spc-chip-text">dim R² = 2</text>
          <rect x="266" y="392" width="86" height="30" rx="8" className="spc-chip spc-chip--hot" />
          <text x="309" y="411" textAnchor="middle" className="spc-chip-text">W ⊂ R² ✓</text>
          <g className="spc-note">
            <rect x="58" y="82" width="274" height="52" rx="10" className="spc-note-bg" />
            <text x="70" y="102" className="spc-note-title">W = span{"{b₁}"}：过原点 + 加法/数乘封闭</text>
            <text x="70" y="121" className="spc-note-sub">W ⊂ R²，dim W = 1：直线是 1 维子空间</text>
          </g>
        </g>

        {/* 常驻锚点：b₁、b₂、v 与原点，跨拍保持可追踪 */}
        <g className="spc-vectors">
          <line x1="240" y1="305" x2="332.4" y2="288.2" className="spc-arrow spc-arrow--b1" markerEnd="url(#spc-arrow-accent)" />
          <line x1="240" y1="305" x2="210.6" y2="212.6" className="spc-arrow spc-arrow--b2" markerEnd="url(#spc-arrow-ink)" />
          <line x1="240" y1="305" x2="395.4" y2="179" className="spc-arrow spc-arrow--v" markerEnd="url(#spc-arrow-signal)" />
          <circle cx="240" cy="305" r="3.5" className="spc-origin" />
          <text x="341" y="283" className="spc-vec-label spc-vec-label--b1">b₁</text>
          <text x="201" y="207" textAnchor="end" className="spc-vec-label spc-vec-label--b2">b₂</text>
          <text x="404" y="172" className="spc-vec-label spc-vec-label--v">v</text>
        </g>

        {/* 右侧：判定清单（每拍高亮当前行） */}
        <text x="456" y="70" className="spc-panel-title">判定清单 · R²</text>
        <g className="spc-ledger">
          {ROWS.map((row, i) => {
            const y = 84 + i * 52;
            return (
              <g key={row.key} className={`spc-row spc-row--${row.key}`}>
                <rect x="456" y={y} width="226" height="46" rx="8" className="spc-row-bg" />
                <rect x="452" y={y + 7} width="3" height="32" rx="1.5" className="spc-row-bar" />
                <text x="468" y={y + 18} className="spc-row-num">{row.no}</text>
                <text x="490" y={y + 19} className="spc-row-title">{row.title}</text>
                <text x="468" y={y + 38} className="spc-row-value">{row.value}</text>
                <circle cx="662" cy={y + 16} r="6" className="spc-check-circle" />
                <path d={`M659 ${y + 16} l2 2 l4 -4`} className="spc-check-mark" />
              </g>
            );
          })}
        </g>
        <g className="spc-verdict">
          <rect x="456" y="404" width="226" height="38" rx="9" className="spc-verdict-bg" />
          <text x="468" y="428" className="spc-verdict-kicker">结论</text>
          <text x="502" y="428" className="spc-verdict-text">{verdict}</text>
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · R² 上的张成、无关、基、坐标、秩与子空间</p>
    </div>
  );
}
