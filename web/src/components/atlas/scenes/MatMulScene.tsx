import type { SceneProps } from "./types";
import "./MatMulScene.css";

const CALLOUT: Record<string, [string, string]> = {
  inner: ["内积", "C 的每个元素 = A 的第 i 行 · B 的第 j 列"],
  columns: ["列组合", "C 的第 j 列 = A bⱼ：用 B 的列给 A 的列加权求和"],
  rows: ["行组合", "C 的第 i 行 = aᵢᵀB：用 A 的行给 B 的行加权"],
  outer: ["外积", "C = Σₖ aᵏ bₖᵀ：每一对列 × 行贡献一个秩 1 矩阵"],
  blocks: ["分块", "C₁₁ = A₁₁B₁₁ + A₁₂B₂₁：小块乘加，内维对齐"],
  compose: ["复合", "AB 表示先作用 B 再作用 A：(AB)x = A(Bx)"],
};

const HEADLINE: Record<string, string> = {
  inner: "内积视角：A 的一行 · B 的一列 → C 的一个元素",
  columns: "列组合视角：C 的每一列是 A 各列的线性组合",
  rows: "行组合视角：C 的每一行是 B 各行的线性组合",
  outer: "外积视角：C = Σ 列 × 行，累加秩 1 矩阵",
  blocks: "分块视角：切成小块，按块相乘再相加",
  compose: "复合视角：AB 是先做 B、再做 A 的映射",
};

/* A=[[1,2],[3,4]]，B=[[5,6],[7,8]]，C=AB=[[19,22],[43,50]]。 */
const A = [
  [1, 2],
  [3, 4],
];
const B = [
  [5, 6],
  [7, 8],
];
const C = [
  [19, 22],
  [43, 50],
];
const A_BLOCK = [
  ["A₁₁", "A₁₂"],
  ["A₂₁", "A₂₂"],
];
const B_BLOCK = [
  ["B₁₁", "B₁₂"],
  ["B₂₁", "B₂₂"],
];
const C_BLOCK = [
  ["C₁₁", "C₁₂"],
  ["C₂₁", "C₂₂"],
];

const CELL = 56;
const MAT_Y = 100;
const A_X = 64;
const B_X = 244;
const C_X = 468;

function cellState(focus: string, which: "A" | "B" | "C", r: number, c: number): { tone: string; dim: boolean } {
  if (focus === "inner") {
    if (which === "A") return r === 0 ? { tone: "hl", dim: false } : { tone: "", dim: true };
    if (which === "B") return c === 0 ? { tone: "hl", dim: false } : { tone: "", dim: true };
    return r === 0 && c === 0 ? { tone: "hl", dim: false } : { tone: "", dim: true };
  }
  if (focus === "columns") {
    if (which === "A") return { tone: c === 0 ? "t1" : "t2", dim: false };
    if (which === "B") return c === 0 ? { tone: "hl", dim: false } : { tone: "", dim: true };
    return c === 0 ? { tone: "hl", dim: false } : { tone: "", dim: true };
  }
  if (focus === "rows") {
    if (which === "A") return r === 0 ? { tone: "hl", dim: false } : { tone: "", dim: true };
    if (which === "B") return { tone: r === 0 ? "t1" : "t2", dim: false };
    return r === 0 ? { tone: "hl", dim: false } : { tone: "", dim: true };
  }
  if (focus === "outer") {
    if (which === "A") return { tone: c === 0 ? "t1" : "t2", dim: false };
    if (which === "B") return { tone: r === 0 ? "t1" : "t2", dim: false };
    return { tone: "hl", dim: false };
  }
  if (focus === "blocks") {
    if (which === "A") return r === 0 ? { tone: "hl", dim: false } : { tone: "", dim: true };
    if (which === "B") return c === 0 ? { tone: "hl", dim: false } : { tone: "", dim: true };
    return r === 0 && c === 0 ? { tone: "hl", dim: false } : { tone: "", dim: true };
  }
  if (which === "C") return c === 0 ? { tone: "hl", dim: false } : { tone: "", dim: true };
  return { tone: "hl", dim: false };
}

export default function MatMulScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.inner;
  const headline = HEADLINE[focus] || HEADLINE.inner;
  const is = (k: string) => focus === k;

  const matrix = (which: "A" | "B" | "C", data: number[][], blocks: string[][], x0: number) => (
    <g className={`mm-mat mm-mat--${which.toLowerCase()}`}>
      {data.map((row, r) =>
        row.map((val, c) => {
          const st = cellState(focus, which, r, c);
          const x = x0 + c * CELL;
          const y = MAT_Y + r * CELL;
          const cls = [
            "mm-cell",
            `mm-cell--${which.toLowerCase()}`,
            st.tone ? `mm-cell--${st.tone}` : "",
            st.dim ? "mm-cell--dim" : "",
          ]
            .filter(Boolean)
            .join(" ");
          return (
            <g key={`${which}-${r}-${c}`} className={cls}>
              <rect x={x + 3} y={y + 3} width={CELL - 6} height={CELL - 6} rx="7" />
              <text x={x + CELL / 2} y={y + CELL / 2 + 6} textAnchor="middle" className="mm-num">
                {val}
              </text>
              <text x={x + CELL / 2} y={y + CELL / 2 + 5} textAnchor="middle" className="mm-block-label">
                {blocks[r][c]}
              </text>
            </g>
          );
        }),
      )}
    </g>
  );

  return (
    <div className={`scene scene--matmul is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="矩阵乘法示意：A=[[1,2],[3,4]]，B=[[5,6],[7,8]]，C=AB=[[19,22],[43,50]]；分别从内积、列组合、行组合、外积、分块与映射复合六个视角理解"
        className="scene-svg"
      >
        <title>矩阵乘法：内积、列组合、行组合、外积、分块与复合视角</title>
        <defs>
          <marker id="mm-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
        </defs>

        <text x="54" y="38" className="mm-headline">{headline}</text>
        <text x="680" y="38" className="mm-tag" textAnchor="end">A (2×2) · B (2×2) → C (2×2)</text>

        {/* 三个矩阵 */}
        <text x={A_X} y="86" className="mm-mat-label">A</text>
        <text x={A_X + 18} y="86" className="mm-mat-dim">2×2</text>
        <text x={B_X} y="86" className="mm-mat-label">B</text>
        <text x={B_X + 18} y="86" className="mm-mat-dim">2×2</text>
        <text x={C_X} y="86" className="mm-mat-label">C = AB</text>
        <text x={C_X + 68} y="86" className="mm-mat-dim">2×2</text>
        <text x="210" y="164" className="mm-op mm-op--top" textAnchor="middle">×</text>
        <text x="412" y="164" className="mm-op mm-op--top" textAnchor="middle">=</text>
        {matrix("A", A, A_BLOCK, A_X)}
        {matrix("B", B, B_BLOCK, B_X)}
        {matrix("C", C, C_BLOCK, C_X)}

        {/* 底部视角面板 */}
        <rect x="48" y="244" width="624" height="206" rx="14" className="mm-panel" />

        {/* 1. 内积视角 */}
        <g className="mm-detail mm-detail--inner" aria-hidden={!is("inner")}>
          <text x="68" y="272" className="mm-kicker">内积视角：C 的每个元素 = A 的一行 · B 的一列</text>
          <text x="68" y="304" className="mm-mini-label">A 的第 1 行 a₁</text>
          <text x="184" y="304" className="mm-mini-label">B 的第 1 列 b¹</text>
          <g className="mm-chip mm-chip--hl">
            <rect x="68" y="314" width="38" height="34" rx="6" />
            <text x="87" y="337">1</text>
          </g>
          <g className="mm-chip mm-chip--hl">
            <rect x="106" y="314" width="38" height="34" rx="6" />
            <text x="125" y="337">2</text>
          </g>
          <text x="158" y="339" className="mm-op" textAnchor="middle">·</text>
          <g className="mm-chip mm-chip--hl">
            <rect x="184" y="312" width="38" height="28" rx="6" />
            <text x="203" y="331">5</text>
          </g>
          <g className="mm-chip mm-chip--hl">
            <rect x="184" y="340" width="38" height="28" rx="6" />
            <text x="203" y="359">7</text>
          </g>
          <text x="246" y="339" className="mm-op" textAnchor="middle">=</text>
          <text x="270" y="304" className="mm-mini-label">c₁₁</text>
          <g className="mm-chip mm-chip--res">
            <rect x="270" y="314" width="72" height="42" rx="8" />
            <text x="306" y="342">19</text>
          </g>
          <text x="374" y="318" className="mm-formula">c₁₁ = a₁ · b¹</text>
          <text x="374" y="344" className="mm-formula">= 1×5 + 2×7 = 19</text>
          <text x="374" y="380" className="mm-formula">cᵢⱼ = Σₖ aᵢₖ bₖⱼ</text>
          <text x="374" y="406" className="mm-note">第 i 行点乘第 j 列，遍历内维 k</text>
        </g>

        {/* 2. 列组合视角 */}
        <g className="mm-detail mm-detail--columns" aria-hidden={!is("columns")}>
          <text x="68" y="272" className="mm-kicker">列组合视角：C 的第 j 列 = A bⱼ，用 B 的列给 A 的列加权</text>
          <text x="68" y="302" className="mm-mini-label">C 的第 1 列 = 5·a¹ + 7·a²</text>
          <text x="68" y="350" className="mm-coef mm-coef--t1">5 ×</text>
          <g className="mm-vchip mm-chip--t1">
            <rect x="108" y="324" width="36" height="27" rx="5" />
            <text x="126" y="343">1</text>
          </g>
          <g className="mm-vchip mm-chip--t1">
            <rect x="108" y="351" width="36" height="27" rx="5" />
            <text x="126" y="370">3</text>
          </g>
          <text x="155" y="359" className="mm-op" textAnchor="middle">+</text>
          <text x="170" y="350" className="mm-coef mm-coef--t2">7 ×</text>
          <g className="mm-vchip mm-chip--t2">
            <rect x="208" y="324" width="36" height="27" rx="5" />
            <text x="226" y="343">2</text>
          </g>
          <g className="mm-vchip mm-chip--t2">
            <rect x="208" y="351" width="36" height="27" rx="5" />
            <text x="226" y="370">4</text>
          </g>
          <text x="257" y="359" className="mm-op" textAnchor="middle">=</text>
          <g className="mm-vchip mm-chip--res">
            <rect x="284" y="324" width="42" height="27" rx="5" />
            <text x="305" y="343">19</text>
          </g>
          <g className="mm-vchip mm-chip--res">
            <rect x="284" y="351" width="42" height="27" rx="5" />
            <text x="305" y="370">43</text>
          </g>
          <text x="126" y="398" className="mm-mini-label" textAnchor="middle">A 列 1</text>
          <text x="226" y="398" className="mm-mini-label" textAnchor="middle">A 列 2</text>
          <text x="305" y="398" className="mm-mini-label" textAnchor="middle">C 列 1</text>
          <text x="372" y="318" className="mm-formula">C 的第 1 列 = A b¹</text>
          <text x="372" y="344" className="mm-formula">= 5·[1, 3] + 7·[2, 4]</text>
          <text x="372" y="370" className="mm-formula">= [5+14, 15+28] = [19, 43]</text>
          <text x="372" y="402" className="mm-note">B 的第 j 列就是组合系数</text>
          <text x="372" y="426" className="mm-note">C 的列都落在 A 的列空间里</text>
        </g>

        {/* 3. 行组合视角 */}
        <g className="mm-detail mm-detail--rows" aria-hidden={!is("rows")}>
          <text x="68" y="272" className="mm-kicker">行组合视角：C 的第 i 行 = aᵢᵀ B，用 A 的行给 B 的行加权</text>
          <text x="136" y="300" className="mm-mini-label" textAnchor="middle">B 的第 1 行</text>
          <text x="268" y="300" className="mm-mini-label" textAnchor="middle">B 的第 2 行</text>
          <text x="374" y="300" className="mm-mini-label" textAnchor="middle">C 的第 1 行</text>
          <text x="70" y="334" className="mm-coef mm-coef--t1">1 ×</text>
          <g className="mm-chip mm-chip--t1">
            <rect x="104" y="310" width="32" height="36" rx="5" />
            <text x="120" y="334">5</text>
          </g>
          <g className="mm-chip mm-chip--t1">
            <rect x="136" y="310" width="32" height="36" rx="5" />
            <text x="152" y="334">6</text>
          </g>
          <text x="184" y="336" className="mm-op" textAnchor="middle">+</text>
          <text x="200" y="334" className="mm-coef mm-coef--t2">2 ×</text>
          <g className="mm-chip mm-chip--t2">
            <rect x="236" y="310" width="32" height="36" rx="5" />
            <text x="252" y="334">7</text>
          </g>
          <g className="mm-chip mm-chip--t2">
            <rect x="268" y="310" width="32" height="36" rx="5" />
            <text x="284" y="334">8</text>
          </g>
          <text x="316" y="336" className="mm-op" textAnchor="middle">=</text>
          <g className="mm-chip mm-chip--res">
            <rect x="340" y="310" width="34" height="36" rx="5" />
            <text x="357" y="334">19</text>
          </g>
          <g className="mm-chip mm-chip--res">
            <rect x="374" y="310" width="34" height="36" rx="5" />
            <text x="391" y="334">22</text>
          </g>
          <text x="68" y="384" className="mm-formula">C 行 1 = 1·[5, 6] + 2·[7, 8] = [19, 22]</text>
          <text x="68" y="412" className="mm-note">C 的第 i 行 = aᵢᵀ B：系数来自 A 的第 i 行</text>
          <text x="68" y="436" className="mm-note">C 的行空间 ⊆ B 的行空间</text>
        </g>

        {/* 4. 外积视角 */}
        <g className="mm-detail mm-detail--outer" aria-hidden={!is("outer")}>
          <text x="68" y="272" className="mm-kicker">外积视角：C = Σₖ aᵏ bₖᵀ，每次累加一个秩 1 矩阵</text>
          <text x="104" y="306" className="mm-mini-label" textAnchor="middle">a¹ b₁ᵀ</text>
          <text x="204" y="306" className="mm-mini-label" textAnchor="middle">a² b₂ᵀ</text>
          <text x="308" y="306" className="mm-mini-label" textAnchor="middle">C</text>
          {[
            [72, 88, 5],
            [104, 120, 6],
            [72, 88, 15],
            [104, 120, 18],
          ].map(([x, cx, v], i) => (
            <g key={`o1-${i}`} className="mm-vchip mm-chip--t1">
              <rect x={x} y={i < 2 ? 316 : 342} width="32" height="26" rx="5" />
              <text x={cx} y={i < 2 ? 334 : 360}>{v}</text>
            </g>
          ))}
          <text x="152" y="344" className="mm-op" textAnchor="middle">+</text>
          {[
            [172, 188, 14],
            [204, 220, 16],
            [172, 188, 28],
            [204, 220, 32],
          ].map(([x, cx, v], i) => (
            <g key={`o2-${i}`} className="mm-vchip mm-chip--t2">
              <rect x={x} y={i < 2 ? 316 : 342} width="32" height="26" rx="5" />
              <text x={cx} y={i < 2 ? 334 : 360}>{v}</text>
            </g>
          ))}
          <text x="252" y="344" className="mm-op" textAnchor="middle">=</text>
          {[
            [272, 290, 19],
            [308, 326, 22],
            [272, 290, 43],
            [308, 326, 50],
          ].map(([x, cx, v], i) => (
            <g key={`o3-${i}`} className="mm-vchip mm-chip--res">
              <rect x={x} y={i < 2 ? 316 : 342} width="36" height="26" rx="5" />
              <text x={cx} y={i < 2 ? 334 : 360}>{v}</text>
            </g>
          ))}
          <text x="368" y="322" className="mm-formula">a¹ b₁ᵀ = [1, 3]ᵀ [5, 6]</text>
          <text x="368" y="348" className="mm-formula">= [[5, 6], [15, 18]]</text>
          <text x="368" y="380" className="mm-formula">a² b₂ᵀ = [2, 4]ᵀ [7, 8]</text>
          <text x="368" y="406" className="mm-formula">= [[14, 16], [28, 32]]</text>
          <text x="368" y="436" className="mm-note">C = a¹b₁ᵀ + a²b₂ᵀ（按 k 逐项累加）</text>
        </g>

        {/* 5. 分块视角 */}
        <g className="mm-detail mm-detail--blocks" aria-hidden={!is("blocks")}>
          <text x="68" y="272" className="mm-kicker">分块视角：C₁₁ = A₁₁B₁₁ + A₁₂B₂₁，内维必须对齐</text>
          <text x="148" y="302" className="mm-mini-label" textAnchor="middle">A 按列分块</text>
          <text x="336" y="302" className="mm-mini-label" textAnchor="middle">B 按行分块</text>
          <text x="528" y="302" className="mm-mini-label" textAnchor="middle">C = AB</text>
          {(
            [
              ["A₁₁", 72, 312, "t1"],
              ["A₁₂", 150, 312, "t1"],
              ["A₂₁", 72, 354, "dim"],
              ["A₂₂", 150, 354, "dim"],
              ["B₁₁", 260, 312, "t2"],
              ["B₁₂", 338, 312, "dim"],
              ["B₂₁", 260, 354, "t2"],
              ["B₂₂", 338, 354, "dim"],
              ["C₁₁", 452, 312, "hl"],
              ["C₁₂", 530, 312, "dim"],
              ["C₂₁", 452, 354, "dim"],
              ["C₂₂", 530, 354, "dim"],
            ] as [string, number, number, string][]
          ).map(([label, x, y, tone]) => (
            <g key={label} className={`mm-block mm-block--${tone}`}>
              <rect x={x} y={y} width="74" height="38" rx="8" />
              <text x={x + 37} y={y + 24} textAnchor="middle">{label}</text>
            </g>
          ))}
          <text x="436" y="360" className="mm-op" textAnchor="middle">=</text>
          <text x="68" y="420" className="mm-formula">C₁₁ = A₁₁B₁₁ + A₁₂B₂₁</text>
          <text x="68" y="442" className="mm-note">前提：A 的列分块与 B 的行分块对齐（内维 k 一致）</text>
        </g>

        {/* 6. 复合视角 */}
        <g className="mm-detail mm-detail--compose" aria-hidden={!is("compose")}>
          <text x="68" y="272" className="mm-kicker">复合视角：(AB)x = A(Bx)：先作用 B，再作用 A</text>
          <g className="mm-pipe-box">
            <rect x="68" y="298" width="112" height="46" rx="10" />
            <text x="124" y="326" textAnchor="middle">x = (1, 0)</text>
          </g>
          <line x1="186" y1="321" x2="224" y2="321" className="mm-pipe-arrow" markerEnd="url(#mm-arrow)" />
          <text x="205" y="311" className="mm-pipe-label" textAnchor="middle">B</text>
          <g className="mm-pipe-box mm-pipe-box--b">
            <rect x="232" y="298" width="132" height="46" rx="10" />
            <text x="298" y="326" textAnchor="middle">Bx = (5, 7)</text>
          </g>
          <line x1="370" y1="321" x2="408" y2="321" className="mm-pipe-arrow" markerEnd="url(#mm-arrow)" />
          <text x="389" y="311" className="mm-pipe-label" textAnchor="middle">A</text>
          <g className="mm-pipe-box mm-pipe-box--a">
            <rect x="416" y="298" width="152" height="46" rx="10" />
            <text x="492" y="326" textAnchor="middle">A(Bx) = (19, 43)</text>
          </g>
          <text x="582" y="326" className="mm-pipe-eq">= (AB)x</text>
          <text x="68" y="382" className="mm-note">B 先把 x 送到 (5, 7)；A 再把 (5, 7) 送到 (19, 43)</text>
          <text x="68" y="410" className="mm-note">(AB)x 就是先 B 后 A；C 的第 1 列 = (AB)e₁</text>
          <text x="68" y="438" className="mm-formula">顺序不能换：BAx = B(1, 3) = (23, 31) ≠ (19, 43)</text>
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · A=[[1,2],[3,4]]，B=[[5,6],[7,8]]，C=AB=[[19,22],[43,50]]</p>
    </div>
  );
}
