import type { SceneProps } from "./types";
import "./TensorScene.css";

const FOCI = ["scalar", "vector", "matrix", "tensor", "batch", "einsum"] as const;

const FOCUS_LABEL: Record<string, string> = {
  scalar: "标量",
  vector: "向量",
  matrix: "矩阵",
  tensor: "高阶张量",
  batch: "batch 轴",
  einsum: "einsum",
};

const CALLOUT: Record<string, [string, string]> = {
  scalar: ["标量", "0 个下标：一个数，形状是 []"],
  vector: ["向量", "1 个下标 x[i]：一排数，形状 [n]"],
  matrix: ["矩阵", "2 个下标 A[i,j]：行 i × 列 j，形状 [m,n]"],
  tensor: ["高阶张量", "3 个下标 T[k,i,j]：每多一个轴，多一种分类"],
  batch: ["batch 轴", "放在最左的 B：只负责并行，最后两维照常运算"],
  einsum: ["einsum", "字母就是轴名：b/h 对齐保留，d 出现但不在输出 → 求和"],
};

const SHAPE: Record<string, string> = {
  scalar: "[]",
  vector: "[4]",
  matrix: "[3, 4]",
  tensor: "[2, 3, 4]",
  batch: "[B, T, D]",
  einsum: "bhid,bhjd→bhij",
};

const READOUT: Record<string, { ndim: string; axes: string; example: string; long?: boolean }> = {
  scalar: { ndim: "0 阶 · 1 个数", axes: "没有下标，直接取值", example: "x = 3.14" },
  vector: { ndim: "1 阶 · 4 个数", axes: "1 个下标：i", example: "x[2] = 1.0" },
  matrix: { ndim: "2 阶 · 12 个数", axes: "2 个下标：行 i、列 j", example: "A[1,2] = 7" },
  tensor: { ndim: "3 阶 · 24 个数", axes: "k 层 · i 行 · j 列", example: "T[1,2,3] = 7" },
  batch: { ndim: "3 阶 · B×T×D 个数", axes: "B 句 · T token · D 特征", example: "X[1,7,100]" },
  einsum: {
    ndim: "自由 b,h,i,j · 求和 d",
    axes: "Q[b,h,i,d] · K[b,h,j,d]",
    example: "S[b,h,i,j] = Σd Q·K",
    long: true,
  },
};

const VECTOR = ["0.2", "-0.5", "1.0", "0.7"];
const MATRIX = [
  [1, 2, 3, 4],
  [5, 6, 7, 8],
  [9, 10, 11, 12],
];
const VEC_INDEX = [0, 1, 2, 3];
const MATRIX_ROWS = [0, 1, 2];
const MATRIX_COLS = [0, 1, 2, 3];
const SLICE_ROWS = [0, 1, 2];
const SLICE_COLS = [0, 1, 2, 3];
const BATCH_ITEMS = [0, 1, 2];
const SLAB_ROWS = [0, 1, 2];
const SLAB_COLS = [0, 1, 2, 3, 4];

type LetterKind = "shared" | "free" | "sum";

const LETTER_CLASS: Record<LetterKind, string> = {
  shared: "tns-letter tns-letter--shared",
  free: "tns-letter tns-letter--free",
  sum: "tns-letter tns-letter--sum",
};

const LETTER_TEXT_CLASS: Record<LetterKind, string> = {
  shared: "tns-letter-text tns-letter-text--shared",
  free: "tns-letter-text tns-letter-text--free",
  sum: "tns-letter-text tns-letter-text--sum",
};

function Letters({
  x0,
  y,
  letters,
  kinds,
}: {
  x0: number;
  y: number;
  letters: string[];
  kinds: LetterKind[];
}) {
  return (
    <>
      {letters.map((ch, i) => (
        <g key={`${ch}-${i}`}>
          <rect x={x0 + i * 29} y={y} width="24" height="24" rx="6" className={LETTER_CLASS[kinds[i]]} />
          <text x={x0 + i * 29 + 12} y={y + 17} textAnchor="middle" className={LETTER_TEXT_CLASS[kinds[i]]}>
            {ch}
          </text>
        </g>
      ))}
    </>
  );
}

export default function TensorScene({ focus, copy }: SceneProps) {
  const active = (FOCI as readonly string[]).includes(focus) ? focus : "scalar";
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.scalar;
  const readout = READOUT[focus] || READOUT.scalar;
  const shape = SHAPE[focus] || SHAPE.scalar;
  const stepNo = FOCI.indexOf(active as (typeof FOCI)[number]) + 1;
  const is = (k: string) => focus === k;

  return (
    <div className={`scene scene--tensor is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="张量按轴理解形状：标量、向量、矩阵、高阶张量、batch 轴与 einsum 轴名"
        className="scene__svg scene-svg"
      >
        <title>张量按轴理解形状：标量、向量、矩阵、张量、batch 与 einsum</title>
        <defs>
          <marker id="tns-arrow-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="tns-arrow-signal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="tns-arrow-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink)" />
          </marker>
          <marker id="tns-arrow-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink-faint)" />
          </marker>
        </defs>

        {/* 标题与当前拍 */}
        <text x="44" y="44" className="tns-head">张量 = 按轴索引的数组</text>
        <text x="678" y="44" textAnchor="end" className="tns-step">
          STEP {String(stepNo).padStart(2, "0")} / 06 · {FOCUS_LABEL[active] || active}
        </text>

        {/* 形状阶梯：0 阶 → 3 阶；当前拍对应的卡片亮起 */}
        <g className="tns-ladder">
          <g className="tns-card tns-card--scalar">
            <rect x="44" y="74" width="128" height="84" rx="11" className="tns-card-bg" />
            <rect x="58" y="100" width="30" height="30" rx="6" className="tns-icon-cell" />
            <circle cx="73" cy="115" r="3.5" className="tns-icon-dot" />
            <text x="112" y="110" className="tns-card-name">标量</text>
            <text x="112" y="132" className="tns-card-shape">[]</text>
            <circle cx="158" cy="88" r="3.5" className="tns-card-pin" />
          </g>
          <g className="tns-card tns-card--vector">
            <rect x="196" y="74" width="140" height="84" rx="11" className="tns-card-bg" />
            {VEC_INDEX.map((i) => (
              <rect key={i} x={208 + i * 13} y="102" width="10" height="26" rx="3" className="tns-icon-cell" />
            ))}
            <text x="270" y="110" className="tns-card-name">向量</text>
            <text x="270" y="132" className="tns-card-shape">[n]</text>
            <circle cx="322" cy="88" r="3.5" className="tns-card-pin" />
          </g>
          <g className="tns-card tns-card--matrix">
            <rect x="360" y="74" width="140" height="84" rx="11" className="tns-card-bg" />
            {MATRIX_ROWS.map((r) =>
              MATRIX_COLS.slice(0, 3).map((c) => (
                <rect key={`${r}-${c}`} x={372 + c * 14} y={99 + r * 14} width="11" height="11" rx="2.5" className="tns-icon-cell" />
              )),
            )}
            <text x="424" y="110" className="tns-card-name">矩阵</text>
            <text x="424" y="132" className="tns-card-shape">[m, n]</text>
            <circle cx="486" cy="88" r="3.5" className="tns-card-pin" />
          </g>
          <g className="tns-card tns-card--tensor">
            <rect x="524" y="74" width="152" height="84" rx="11" className="tns-card-bg" />
            {[0, 1].map((r) =>
              [0, 1].map((c) => (
                <rect key={`b-${r}-${c}`} x={536 + c * 14} y={98 + r * 14} width="11" height="11" rx="2.5" className="tns-icon-cell" />
              )),
            )}
            {[0, 1].map((r) =>
              [0, 1].map((c) => (
                <rect key={`f-${r}-${c}`} x={543 + c * 14} y={105 + r * 14} width="11" height="11" rx="2.5" className="tns-icon-cell" />
              )),
            )}
            <text x="580" y="110" className="tns-card-name">高阶张量</text>
            <text x="580" y="132" className="tns-card-shape">[n₁, n₂, n₃]</text>
            <circle cx="662" cy="88" r="3.5" className="tns-card-pin" />
          </g>
          <line x1="176" y1="116" x2="191" y2="116" className="tns-link" markerEnd="url(#tns-arrow-muted)" />
          <line x1="340" y1="116" x2="355" y2="116" className="tns-link" markerEnd="url(#tns-arrow-muted)" />
          <line x1="504" y1="116" x2="519" y2="116" className="tns-link" markerEnd="url(#tns-arrow-muted)" />
        </g>

        {/* batch 提示：加在张量卡片上方 */}
        <g className="tns-batch-flag" aria-hidden={!is("batch")}>
          <rect x="524" y="50" width="152" height="22" rx="11" className="tns-flag-bg" />
          <text x="600" y="65" textAnchor="middle" className="tns-flag-text">＋ 前置 batch 轴 B</text>
        </g>

        {/* 主舞台 */}
        <rect x="40" y="184" width="640" height="264" rx="14" className="tns-stage" />

        {/* 左：形状读数面板（每拍更新） */}
        <g className="tns-readout">
          <rect x="52" y="196" width="230" height="240" rx="11" className="tns-readout-bg" />
          <text x="68" y="214" className="tns-kicker">形状 · SHAPE</text>
          <text x="68" y="262" className={readout.long ? "tns-shape tns-shape--long" : "tns-shape"}>{shape}</text>
          <line x1="68" y1="280" x2="266" y2="280" className="tns-rule" />
          <text x="68" y="302" className="tns-field-label">阶数 / 元素</text>
          <text x="68" y="322" className="tns-field-value">{readout.ndim}</text>
          <text x="68" y="348" className="tns-field-label">下标 / 轴</text>
          <text x="68" y="368" className="tns-field-value">{readout.axes}</text>
          <text x="68" y="394" className="tns-field-label">示例</text>
          <text x="68" y="415" className="tns-field-value tns-field-value--mono">{readout.example}</text>
        </g>

        {/* 0 阶：标量 */}
        <g className="tns-vs tns-vs--scalar" aria-hidden={!is("scalar")}>
          <text x="487" y="236" textAnchor="middle" className="tns-mono-note">一个数 · 没有轴</text>
          <circle cx="487" cy="309" r="74" className="tns-scalar-halo" />
          <rect x="432" y="254" width="110" height="110" rx="16" className="tns-scalar-tile" />
          <text x="487" y="322" textAnchor="middle" className="tns-scalar-value">3.14</text>
          <text x="487" y="404" textAnchor="middle" className="tns-vis-note">0 个下标 → 直接取出这个数</text>
        </g>

        {/* 1 阶：向量 */}
        <g className="tns-vs tns-vs--vector" aria-hidden={!is("vector")}>
          <text x="481" y="224" textAnchor="middle" className="tns-mono-note">x[i]：一排数，每个格子一个分量</text>
          {VECTOR.map((v, i) => (
            <g key={i}>
              <text x={385 + i * 64} y="254" textAnchor="middle" className="tns-index">i={i}</text>
              <rect x={357 + i * 64} y="264" width="56" height="56" rx="9" className={i === 2 ? "tns-vec-cell tns-vec-cell--hot" : "tns-vec-cell"} />
              <text x={385 + i * 64} y="298" textAnchor="middle" className={i === 2 ? "tns-vec-val tns-vec-val--hot" : "tns-vec-val"}>
                {v}
              </text>
            </g>
          ))}
          <line x1="513" y1="324" x2="513" y2="356" className="tns-tick" />
          <rect x="448" y="356" width="130" height="32" rx="8" className="tns-badge" />
          <text x="513" y="377" textAnchor="middle" className="tns-badge-text">x[2] = 1.0</text>
          <text x="481" y="422" textAnchor="middle" className="tns-vis-note">1 个下标 i 只定位一个格子</text>
        </g>

        {/* 2 阶：矩阵 */}
        <g className="tns-vs tns-vs--matrix" aria-hidden={!is("matrix")}>
          <text x="481" y="212" textAnchor="middle" className="tns-mono-note">行 i 从上到下，列 j 从左到右</text>
          <rect x="365" y="302" width="224" height="60" rx="9" className="tns-band" />
          <rect x="479" y="244" width="60" height="176" rx="9" className="tns-band" />
          {MATRIX_COLS.map((j) => (
            <text key={j} x={397 + j * 56} y="240" textAnchor="middle" className="tns-index">j={j}</text>
          ))}
          {MATRIX_ROWS.map((i) => (
            <text key={i} x="361" y={281 + i * 56} textAnchor="end" className="tns-index">i={i}</text>
          ))}
          {MATRIX.map((row, i) =>
            row.map((v, j) => {
              const hot = i === 1 && j === 2;
              return (
                <g key={`${i}-${j}`}>
                  <rect x={373 + j * 56} y={252 + i * 56} width="48" height="48" rx="7" className={hot ? "tns-mat-cell tns-mat-cell--hot" : "tns-mat-cell"} />
                  <text x={397 + j * 56} y={281 + i * 56} textAnchor="middle" className={hot ? "tns-mat-val tns-mat-val--hot" : "tns-mat-val"}>
                    {v}
                  </text>
                </g>
              );
            }),
          )}
          <text x="481" y="432" textAnchor="middle" className="tns-vis-note">2 个下标 → 行 i 与列 j 一起定位 A[1,2] = 7</text>
        </g>

        {/* 3 阶：高阶张量（两层 3×4） */}
        <g className="tns-vs tns-vs--tensor" aria-hidden={!is("tensor")}>
          <text x="481" y="216" textAnchor="middle" className="tns-mono-note">多一个轴 k：两层 3×4，先选层再选行列</text>
          <text x="349" y="250" className="tns-index">k=0</text>
          <text x="505" y="250" className="tns-index tns-index--hot">k=1</text>
          {SLICE_ROWS.map((i) =>
            SLICE_COLS.map((j) => (
              <rect key={`l-${i}-${j}`} x={349 + j * 28} y={260 + i * 28} width="24" height="24" rx="5" className="tns-slice-cell tns-slice-cell--back" />
            )),
          )}
          <rect x="501" y="312" width="112" height="36" rx="6" className="tns-slice-band" />
          <rect x="585" y="260" width="28" height="80" rx="6" className="tns-slice-band" />
          {SLICE_ROWS.map((i) =>
            SLICE_COLS.map((j) => {
              const hot = i === 2 && j === 3;
              return (
                <g key={`r-${i}-${j}`}>
                  <rect x={505 + j * 28} y={260 + i * 28} width="24" height="24" rx="5" className={hot ? "tns-slice-cell tns-slice-cell--hot" : "tns-slice-cell tns-slice-cell--front"} />
                  {hot && (
                    <text x="601" y="333" textAnchor="middle" className="tns-slice-val">7</text>
                  )}
                </g>
              );
            }),
          )}
          <path d="M601 342 C601 350 575 350 553 358" className="tns-slice-leader" markerEnd="url(#tns-arrow-accent)" />
          <rect x="411" y="356" width="140" height="32" rx="8" className="tns-badge" />
          <text x="481" y="377" textAnchor="middle" className="tns-badge-text">T[1,2,3] = 7</text>
          <text x="481" y="424" textAnchor="middle" className="tns-vis-note">3 个下标：k 选层，i 选行，j 选列</text>
        </g>

        {/* batch：B 份句子并排，同一套 W 并行算 */}
        <g className="tns-vs tns-vs--batch" aria-hidden={!is("batch")}>
          {BATCH_ITEMS.map((b) => {
            const x = 307 + b * 120;
            const hot = b === 1;
            return (
              <g key={b} className={hot ? "tns-slab tns-slab--hot" : "tns-slab"}>
                <text x={x + 54} y="230" textAnchor="middle" className={hot ? "tns-index tns-index--hot" : "tns-index"}>句 {b}</text>
                <rect x={x} y="240" width="108" height="54" rx="8" className="tns-slab-bg" />
                {SLAB_ROWS.map((r) =>
                  SLAB_COLS.map((c) => (
                    <rect key={`${r}-${c}`} x={x + 8 + c * 19} y={240 + 9 + r * 13} width="16" height="10" rx="2.5" className="tns-slab-cell" />
                  )),
                )}
              </g>
            );
          })}
          <path d="M307 302 V310 H655 V302" className="tns-batch-brace" />
          <text x="481" y="331" textAnchor="middle" className="tns-batch-label">B 句 = batch 轴（放在最左）</text>
          <line x1="481" y1="336" x2="481" y2="347" className="tns-formula-arrow" markerEnd="url(#tns-arrow-accent)" />
          <rect x="314" y="348" width="350" height="42" rx="10" className="tns-formula-panel" />
          <text x="330" y="375" className="tns-formula">
            X<tspan className="tns-formula-hot">[B,T,D]</tspan> @ W[D,K] → <tspan className="tns-formula-hot">[B,T,K]</tspan>
          </text>
          <text x="481" y="418" textAnchor="middle" className="tns-vis-note">同一套 W 并行算 B 份；最后两维照常做矩阵乘</text>
        </g>

        {/* einsum：字母 = 轴名；d 在输入出现、输出没有 → 求和 */}
        <g className="tns-vs tns-vs--einsum" aria-hidden={!is("einsum")}>
          <text x="481" y="204" textAnchor="middle" className="tns-mono-note">共享的字母先对齐；输出里没写的字母求和</text>

          <rect x="300" y="214" width="176" height="48" rx="10" className="tns-ein-panel" />
          <text x="316" y="244" className="tns-ein-name">Q</text>
          <Letters x0={340} y={226} letters={["b", "h", "i", "d"]} kinds={["shared", "shared", "free", "sum"]} />

          <rect x="300" y="282" width="176" height="48" rx="10" className="tns-ein-panel" />
          <text x="316" y="312" className="tns-ein-name">K</text>
          <Letters x0={340} y={294} letters={["b", "h", "j", "d"]} kinds={["shared", "shared", "free", "sum"]} />

          <rect x="492" y="248" width="176" height="60" rx="10" className="tns-ein-panel" />
          <text x="506" y="279" className="tns-ein-name">S</text>
          <text x="506" y="296" className="tns-ein-sub">输出</text>
          <Letters x0={534} y={262} letters={["b", "h", "i", "j"]} kinds={["shared", "shared", "free", "free"]} />

          <path d="M478 238 C486 238 486 260 490 264" className="tns-ein-arrow" markerEnd="url(#tns-arrow-accent)" />
          <path d="M478 306 C486 306 486 292 490 290" className="tns-ein-arrow" markerEnd="url(#tns-arrow-accent)" />

          <rect x="422" y="220" width="34" height="98" rx="10" className="tns-ein-ring" />
          <text x="439" y="276" textAnchor="middle" className="tns-ein-sum">Σd</text>

          <rect x="300" y="346" width="118" height="28" rx="14" className="tns-chip" />
          <circle cx="314" cy="360" r="4" className="tns-chip-dot tns-chip-dot--shared" />
          <text x="326" y="364" className="tns-chip-text">b,h 对齐保留</text>

          <rect x="426" y="346" width="92" height="28" rx="14" className="tns-chip" />
          <circle cx="440" cy="360" r="4" className="tns-chip-dot tns-chip-dot--free" />
          <text x="452" y="364" className="tns-chip-text">i,j 自由轴</text>

          <rect x="526" y="346" width="142" height="28" rx="14" className="tns-chip tns-chip--sum" />
          <circle cx="540" cy="360" r="4" className="tns-chip-dot tns-chip-dot--sum" />
          <text x="552" y="364" className="tns-chip-text">d 不在输出 → 求和</text>

          <text x="481" y="406" textAnchor="middle" className="tns-ein-note">b,h 对齐并保留；i,j 是输出自由轴</text>
          <text x="481" y="428" textAnchor="middle" className="tns-ein-note">d 在两边都出现、输出没有 → 被求和</text>
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · 按轴读形状：阶数 = 下标个数，形状 = 每个轴的长度</p>
    </div>
  );
}
