import type { SceneProps } from "./types";
import "./SystemsScene.css";

const FOCI = ["equations", "eliminate", "pivots", "rank", "nullspace", "solution"] as const;

const FOCUS_LABEL: Record<string, string> = {
  equations: "方程组",
  eliminate: "消元",
  pivots: "主元 / LU",
  rank: "秩",
  nullspace: "零空间",
  solution: "解集",
};

const CALLOUT: Record<string, [string, string]> = {
  equations: ["方程组", "3 个方程 3 个未知数：先写增广矩阵 [A | b]"],
  eliminate: ["消元", "R₂−R₁、R₃−2R₁，再 R₃−R₂：化成 U"],
  pivots: ["主元", "每行第一个非零元：第 1、2 列是主元"],
  rank: ["秩", "rank(A) = rank([A|b]) = 2 < 3：有解但不唯一"],
  nullspace: ["零空间", "Ax = 0 的解：N(A) = span{(1, −2, 1)}"],
  solution: ["解集", "x = (2, 4, 0) + t(1, −2, 1)：一条不过原点的直线"],
};

/* A = [[1,1,1],[1,2,3],[2,3,4]]，b = (6,10,16)。
   消元：R₂−R₁、R₃−2R₁ 得 [[1,1,1|6],[0,1,2|4],[0,1,2|4]]；
   再 R₃−R₂ 得 U|c = [[1,1,1|6],[0,1,2|4],[0,0,0|0]]。
   rank(A)=rank([A|b])=2；N(A)=span{(1,−2,1)}；特解 x_p=(2,4,0)；
   通解 x = (2,4,0) + t(1,−2,1)。 */

const A0 = [
  ["1", "1", "1", "6"],
  ["1", "2", "3", "10"],
  ["2", "3", "4", "16"],
];
const M1 = [
  ["1", "1", "1", "6"],
  ["0", "1", "2", "4"],
  ["0", "1", "2", "4"],
];
const UC = [
  ["1", "1", "1", "6"],
  ["0", "1", "2", "4"],
  ["0", "0", "0", "0"],
];
const U0 = [
  ["1", "1", "1", "0"],
  ["0", "1", "2", "0"],
  ["0", "0", "0", "0"],
];
const L_MAT = [
  ["1", "0", "0"],
  ["1", "1", "0"],
  ["2", "1", "1"],
];
const U_MAT = [
  ["1", "1", "1"],
  ["0", "1", "2"],
  ["0", "0", "0"],
];
const A_MAT = [
  ["1", "1", "1"],
  ["1", "2", "3"],
  ["2", "3", "4"],
];

type Mark = "pivot" | "free" | "zero" | "mult" | "none";

type GridMatrixProps = {
  x: number;
  y: number;
  rows: string[][];
  cellW: number;
  cellH: number;
  gap: number;
  marks?: Record<string, Mark>;
  label?: string;
  labelY?: number;
};

function GridMatrix({ x, y, rows, cellW, cellH, gap, marks = {}, label, labelY }: GridMatrixProps) {
  const cols = rows[0].length;
  const width = cols * cellW + (cols - 1) * gap;
  const height = rows.length * cellH + (rows.length - 1) * gap;
  const hasAug = cols === 4;
  const rhsX = x + 3 * (cellW + gap) - gap / 2;

  return (
    <g>
      <path
        d={`M ${x - 6} ${y - 4} L ${x - 12} ${y - 4} L ${x - 12} ${y + height + 4} L ${x - 6} ${y + height + 4}`}
        className="sys-bracket"
      />
      <path
        d={`M ${x + width + 6} ${y - 4} L ${x + width + 12} ${y - 4} L ${x + width + 12} ${y + height + 4} L ${x + width + 6} ${y + height + 4}`}
        className="sys-bracket"
      />
      {hasAug && <line x1={rhsX} y1={y - 2} x2={rhsX} y2={y + height + 2} className="sys-aug-divider" />}
      {label && (
        <text x={x} y={labelY ?? y - 12} className="sys-mat-label">{label}</text>
      )}
      {rows.map((row, r) =>
        row.map((value, c) => {
          const cx = x + c * (cellW + gap);
          const cy = y + r * (cellH + gap);
          const mark = marks[`${r}-${c}`] ?? "none";
          const isRhs = hasAug && c === cols - 1;
          return (
            <g key={`${r}-${c}`}>
              {isRhs && <rect x={cx} y={cy} width={cellW} height={cellH} rx="5" className="sys-cell-bg sys-cell-bg--rhs" />}
              {mark !== "none" && (
                <rect x={cx} y={cy} width={cellW} height={cellH} rx="5" className={`sys-cell-bg sys-cell-bg--${mark}`} />
              )}
              <text
                x={cx + cellW / 2}
                y={cy + cellH / 2 + 4}
                textAnchor="middle"
                className={`sys-cell-text${mark !== "none" ? ` sys-cell-text--${mark}` : ""}${isRhs ? " sys-cell-text--rhs" : ""}`}
              >
                {value}
              </text>
            </g>
          );
        }),
      )}
    </g>
  );
}

export default function SystemsScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.equations;
  const is = (k: string) => focus === k;
  const activeIndex = (FOCI as readonly string[]).indexOf(focus);
  const stepNo = activeIndex >= 0 ? activeIndex + 1 : 1;

  return (
    <div className={`scene scene--systems is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="线性方程组示意：A=[[1,1,1],[1,2,3],[2,3,4]]，b=(6,10,16)；消元得 U=[[1,1,1],[0,1,2],[0,0,0]]，rank=2，零空间 span{(1,-2,1)}，通解 (2,4,0)+t(1,-2,1)；右图为 R³ 中三平面共线、零空间过原点与解集直线"
        className="scene-svg"
      >
        <title>线性方程组：消元、LU、主元、秩、零空间与解集结构</title>
        <defs>
          <marker id="sys-arrow-sig" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="sys-arrow-axis" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink-faint)" />
          </marker>
        </defs>

        {/* 顶部标题 */}
        <text x="44" y="34" className="sys-head">线性方程组 · 消元、LU 与解结构</text>
        <text x="678" y="34" textAnchor="end" className="sys-step">
          STEP {String(stepNo).padStart(2, "0")} / 06 · {FOCUS_LABEL[focus] || focus}
        </text>

        {/* ---------- 左侧：代数推导 ---------- */}
        <rect x="36" y="56" width="408" height="390" rx="12" className="sys-card" />

        {/* 1 拍：方程组与增广矩阵 */}
        <g className="sys-layer sys-layer--equations" aria-hidden={!is("equations")}>
          <text x="56" y="86" className="sys-heading">行图像：每个方程是一张平面</text>
          {[
            ["E₁", "x +  y +  z  = 6"],
            ["E₂", "x + 2y + 3z = 10"],
            ["E₃", "2x + 3y + 4z = 16"],
          ].map(([tag, eq], i) => (
            <g key={tag}>
              <text x="64" y={130 + i * 32} className="sys-eq-tag">{tag}</text>
              <text x="100" y={130 + i * 32} className="sys-eq">{eq}</text>
            </g>
          ))}
          <text x="288" y="114" className="sys-mat-label">增广矩阵 [A | b]</text>
          <GridMatrix x={288} y={124} rows={A0} cellW={26} cellH={26} gap={4} />
          <text x="56" y="248" className="sys-text">每个方程是一张平面；三个方程 = 三张平面的交集</text>
          <rect x="56" y="268" width="166" height="90" rx="9" className="sys-info-box" />
          <text x="70" y="292" className="sys-info-title">行图像</text>
          <text x="70" y="316" className="sys-text">3 张平面求交</text>
          <text x="70" y="338" className="sys-text">交集 = 解集</text>
          <rect x="238" y="268" width="166" height="90" rx="9" className="sys-info-box" />
          <text x="252" y="292" className="sys-info-title">列图像</text>
          <text x="252" y="316" className="sys-text">b 是列向量的组合</text>
          <text x="252" y="338" className="sys-mono-small">x a₁ + y a₂ + z a₃ = b</text>
          <text x="56" y="394" className="sys-caption">右图：三张平面交于同一条直线 → 无穷多解</text>
          <text x="56" y="420" className="sys-note">交于一点则唯一解；两平面平行则无解</text>
        </g>

        {/* 2 拍：消元 */}
        <g className="sys-layer sys-layer--eliminate" aria-hidden={!is("eliminate")}>
          <text x="56" y="86" className="sys-heading">消元：用行变换制造零</text>
          <text x="64" y="108" className="sys-mat-label">A | b</text>
          <GridMatrix x={64} y={118} rows={A0} cellW={26} cellH={26} gap={4} />
          <text x="198" y="136" className="sys-op">R₂ − R₁</text>
          <text x="198" y="152" className="sys-op">R₃ − 2R₁</text>
          <line x1="198" y1="163" x2="232" y2="163" className="sys-op-arrow" markerEnd="url(#sys-arrow-sig)" />
          <text x="248" y="108" className="sys-mat-label">消去 x</text>
          <GridMatrix
            x={248}
            y={118}
            rows={M1}
            cellW={26}
            cellH={26}
            gap={4}
            marks={{ "1-0": "zero", "2-0": "zero" }}
          />

          <text x="64" y="236" className="sys-mat-label">上一步的结果</text>
          <GridMatrix
            x={64}
            y={246}
            rows={M1}
            cellW={26}
            cellH={26}
            gap={4}
            marks={{ "1-0": "zero", "2-0": "zero" }}
          />
          <text x="198" y="272" className="sys-op">R₃ − R₂</text>
          <line x1="198" y1="291" x2="232" y2="291" className="sys-op-arrow" markerEnd="url(#sys-arrow-sig)" />
          <text x="248" y="236" className="sys-mat-label">消去 y</text>
          <GridMatrix
            x={248}
            y={246}
            rows={UC}
            cellW={26}
            cellH={26}
            gap={4}
            marks={{ "2-0": "zero", "2-1": "zero", "2-2": "zero" }}
          />
          <text x="56" y="376" className="sys-caption">初等行变换不改变解集，只是把方程换个写法</text>
          <text x="56" y="402" className="sys-note">R₃ ← R₃ − R₂ 之后第三行变成 0 = 0（冗余）</text>
          <text x="56" y="426" className="sys-note">乘数 1、2、1 稍后存进 L，就是 LU 分解</text>
        </g>

        {/* 3 拍：主元与 LU */}
        <g className="sys-layer sys-layer--pivots" aria-hidden={!is("pivots")}>
          <text x="56" y="86" className="sys-heading">主元：每行第一个非零元</text>
          {["x", "y", "z", "b"].map((h, i) => (
            <text key={h} x={80 + i * 38} y="108" textAnchor="middle" className="sys-mono-small">{h}</text>
          ))}
          <GridMatrix
            x={64}
            y={116}
            rows={UC}
            cellW={32}
            cellH={28}
            gap={6}
            marks={{
              "0-0": "pivot",
              "1-1": "pivot",
              "0-2": "free",
              "1-2": "free",
              "2-0": "zero",
              "2-1": "zero",
              "2-2": "zero",
            }}
          />
          <text x="80" y="232" textAnchor="middle" className="sys-tag sys-tag--pivot">p₁</text>
          <text x="118" y="232" textAnchor="middle" className="sys-tag sys-tag--pivot">p₂</text>
          <text x="156" y="232" textAnchor="middle" className="sys-tag sys-tag--free">自由</text>
          <rect x="246" y="116" width="174" height="112" rx="9" className="sys-info-box" />
          <text x="260" y="140" className="sys-text">主元列：第 1、2 列</text>
          <text x="260" y="164" className="sys-text">自由列：第 3 列 (z)</text>
          <text x="260" y="188" className="sys-text">主元下方全为 0</text>
          <text x="260" y="212" className="sys-text">主元个数 = rank = 2</text>

          <text x="56" y="274" className="sys-subhead">LU 分解：把消元乘数记进 L</text>
          <text x="64" y="292" className="sys-mat-label">L</text>
          <GridMatrix
            x={64}
            y={302}
            rows={L_MAT}
            cellW={26}
            cellH={24}
            gap={4}
            marks={{ "1-0": "mult", "2-0": "mult", "2-1": "mult" }}
          />
          <text x="172" y="352" textAnchor="middle" className="sys-times">×</text>
          <text x="192" y="292" className="sys-mat-label">U</text>
          <GridMatrix x={192} y={302} rows={U_MAT} cellW={26} cellH={24} gap={4} />
          <text x="300" y="352" textAnchor="middle" className="sys-times">=</text>
          <text x="320" y="292" className="sys-mat-label">A</text>
          <GridMatrix x={320} y={302} rows={A_MAT} cellW={26} cellH={24} gap={4} />
          <text x="56" y="412" className="sys-caption">A = L·U：L 存乘数（1、2、1），U 是上三角</text>
          <text x="56" y="434" className="sys-note">换右端项 b 时不必重做消元，前代 + 回代即可</text>
        </g>

        {/* 4 拍：秩 */}
        <g className="sys-layer sys-layer--rank" aria-hidden={!is("rank")}>
          <text x="56" y="86" className="sys-heading">秩：独立约束的个数</text>
          <GridMatrix
            x={64}
            y={116}
            rows={UC}
            cellW={32}
            cellH={28}
            gap={6}
            marks={{
              "0-0": "pivot",
              "1-1": "pivot",
              "2-0": "zero",
              "2-1": "zero",
              "2-2": "zero",
            }}
          />
          <rect x="246" y="116" width="174" height="134" rx="9" className="sys-info-box" />
          <text x="260" y="140" className="sys-mono-small sys-mono-small--hot">rank(A) = 2</text>
          <text x="260" y="164" className="sys-mono-small sys-mono-small--hot">rank([A|b]) = 2</text>
          <text x="260" y="188" className="sys-text">两者相等 → 有解</text>
          <text x="260" y="212" className="sys-mono-small">n − r = 3 − 2 = 1</text>
          <text x="260" y="236" className="sys-text">自由变量 1 个</text>

          <text x="56" y="284" className="sys-text">两个主元 → 独立方程只有 2 个</text>
          <text x="56" y="310" className="sys-text sys-text--hot">rank = 2 &lt; 3 → 相容但解不唯一</text>
          <text x="56" y="336" className="sys-text">行空间 dim = 2，列空间 dim = 2</text>
          <text x="56" y="362" className="sys-text">零空间 dim = 3 − 2 = 1</text>
          <text x="56" y="388" className="sys-text">第 3 行 = 第 1 行 + 第 2 行 → 冗余</text>
          <text x="56" y="420" className="sys-caption">三个平面共线：P₃ 已被 P₁、P₂ 决定</text>
        </g>

        {/* 5 拍：零空间 */}
        <g className="sys-layer sys-layer--nullspace" aria-hidden={!is("nullspace")}>
          <text x="56" y="86" className="sys-heading">零空间：Ax = 0 的所有解</text>
          <text x="64" y="108" className="sys-mat-label">U | 0（齐次）</text>
          <GridMatrix
            x={64}
            y={118}
            rows={U0}
            cellW={26}
            cellH={26}
            gap={4}
            marks={{
              "1-0": "zero",
              "2-1": "zero",
              "2-2": "zero",
              "2-0": "zero",
              "0-2": "free",
              "1-2": "free",
            }}
          />
          <text x="214" y="138" className="sys-mono">x + y + z = 0</text>
          <text x="214" y="162" className="sys-mono">y + 2z = 0</text>
          <line x1="214" y1="180" x2="424" y2="180" className="sys-divider" />
          <text x="214" y="206" className="sys-text">令自由变量 z = t</text>
          <text x="214" y="232" className="sys-mono">y = −2t，x = t</text>
          <text x="214" y="262" className="sys-mono sys-mono--hot">x = t·(1, −2, 1)</text>
          <rect x="56" y="292" width="366" height="76" rx="9" className="sys-result-box" />
          <text x="72" y="320" className="sys-result-title">{"N(A) = span{(1, −2, 1)}"}</text>
          <text x="72" y="346" className="sys-result-text">dim N(A) = 1：过原点的一条直线（见右图）</text>
          <text x="56" y="398" className="sys-caption">每给自由变量一个值，就得到一个解</text>
          <text x="56" y="424" className="sys-note">齐次方程组永远有零解；有自由变量才有非零解</text>
        </g>

        {/* 6 拍：解集 */}
        <g className="sys-layer sys-layer--solution" aria-hidden={!is("solution")}>
          <text x="56" y="86" className="sys-heading">解集：特解 + 零空间</text>
          <text x="64" y="126" className="sys-mono">通解  x = x_p + t·n</text>
          <text x="64" y="156" className="sys-mono">x_p = (2, 4, 0)   （令 z = 0 回代）</text>
          <text x="64" y="184" className="sys-mono">n = (1, −2, 1)    （Ax = 0 的基）</text>
          <text x="64" y="214" className="sys-mono sys-mono--hot">x = (2, 4, 0) + t(1, −2, 1)</text>
          <rect x="56" y="236" width="366" height="112" rx="9" className="sys-result-box" />
          <text x="72" y="262" className="sys-mono">t = 0 → x_p = (2, 4, 0)</text>
          <text x="72" y="286" className="sys-mono">t = 1 → (3, 2, 1)</text>
          <text x="72" y="310" className="sys-mono">t = 2 → (4, 0, 2)</text>
          <text x="72" y="334" className="sys-text">代入均满足三个方程 → A x = b</text>
          <text x="56" y="380" className="sys-caption">一条不经过原点的直线：x_p + t n</text>
          <text x="56" y="406" className="sys-text">特解负责命中 b；零空间方向负责无穷多解</text>
          <text x="56" y="430" className="sys-note">t 取遍实数 → 解集是仿射子空间</text>
        </g>

        {/* ---------- 右侧：R³ 几何 ---------- */}
        <rect x="452" y="56" width="232" height="390" rx="12" className="sys-card sys-card--geo" />

        {/* 平面 + 坐标轴 + 解直线（共享底图） */}
        <g className="sys-planes" aria-hidden="true">
          <polygon points="457.6,322.8 510.4,327.2 558.4,381.2 505.6,376.8" className="sys-plane sys-plane--3" />
          <polygon points="470.8,316.5 521.2,323.5 545.2,387.5 494.8,380.5" className="sys-plane sys-plane--2" />
          <polygon points="504.4,292.6 539.2,360.8 512.8,409.2 476.8,343.2" className="sys-plane sys-plane--1" />
        </g>
        <g className="sys-axes" aria-hidden="true">
          <line x1="556" y1="292" x2="652" y2="332" className="sys-axis" markerEnd="url(#sys-arrow-axis)" />
          <line x1="556" y1="292" x2="460" y2="332" className="sys-axis" markerEnd="url(#sys-arrow-axis)" />
          <line x1="556" y1="292" x2="556" y2="160" className="sys-axis" markerEnd="url(#sys-arrow-axis)" />
          <text x="660" y="341" className="sys-axis-label">x</text>
          <text x="462" y="348" textAnchor="middle" className="sys-axis-label">y</text>
          <text x="566" y="152" className="sys-axis-label">z</text>
          <text x="546" y="300" textAnchor="end" className="sys-axis-label">O</text>
          <circle cx="556" cy="292" r="3.5" className="sys-origin-dot" />
        </g>
        <line x1="461.2" y1="380.6" x2="655.6" y2="261.8" className="sys-sol-line" />
        <line x1="480.4" y1="338.2" x2="631.6" y2="245.8" className="sys-null-line" />

        {/* 几何注解 1：三平面共线 */}
        <g className="sys-geo-layer sys-geo-layer--equations" aria-hidden={!is("equations")}>
          <text x="466" y="84" className="sys-panel-title">R³ 里的图景</text>
          <text x="466" y="104" className="sys-panel-sub">三个平面交于同一条直线</text>
          <line x1="466" y1="122" x2="478" y2="122" className="sys-legend-line sys-legend-line--1" />
          <text x="484" y="125" className="sys-legend-text">P₁: x + y + z = 6</text>
          <line x1="466" y1="138" x2="478" y2="138" className="sys-legend-line sys-legend-line--2" />
          <text x="484" y="141" className="sys-legend-text">P₂: x + 2y + 3z = 10</text>
          <line x1="466" y1="154" x2="478" y2="154" className="sys-legend-line sys-legend-line--3" />
          <text x="484" y="157" className="sys-legend-text">P₃ = P₁ + P₂</text>
          <text x="466" y="434" className="sys-panel-note">交线 = 三个方程共同的解</text>
        </g>

        {/* 几何注解 2：消元 */}
        <g className="sys-geo-layer sys-geo-layer--eliminate" aria-hidden={!is("eliminate")}>
          <text x="466" y="84" className="sys-panel-title">R³ 里的图景</text>
          <text x="466" y="104" className="sys-panel-sub">行变换不改变解集</text>
          <text x="466" y="128" className="sys-panel-note">换的是方程写法，不是直线</text>
          <text x="466" y="434" className="sys-panel-note">直线没动：只是方程换了写法</text>
        </g>

        {/* 几何注解 3：主元 */}
        <g className="sys-geo-layer sys-geo-layer--pivots" aria-hidden={!is("pivots")}>
          <text x="466" y="84" className="sys-panel-title">R³ 里的图景</text>
          <text x="466" y="104" className="sys-panel-sub">2 个主元 → 交线 1 维</text>
          <text x="466" y="128" className="sys-panel-note">自由变量 z 让点沿交线滑动</text>
          <text x="466" y="434" className="sys-panel-note">L 记乘数，U 记消元结果</text>
        </g>

        {/* 几何注解 4：秩 */}
        <g className="sys-geo-layer sys-geo-layer--rank" aria-hidden={!is("rank")}>
          <text x="466" y="84" className="sys-panel-title">R³ 里的图景</text>
          <text x="466" y="104" className="sys-panel-sub">rank = 2：三平面共线</text>
          <text x="466" y="128" className="sys-panel-note">P₃ 冗余：没加新约束</text>
          <text x="466" y="434" className="sys-panel-note">2 个独立约束 → 1 维解集</text>
        </g>

        {/* 几何注解 5：零空间 */}
        <g className="sys-geo-layer sys-geo-layer--nullspace" aria-hidden={!is("nullspace")}>
          <text x="466" y="84" className="sys-panel-title">R³ 里的图景</text>
          <text x="466" y="104" className="sys-panel-sub">N(A)：过原点的直线</text>
          <line x1="556" y1="292" x2="628" y2="248" className="sys-n-arrow" markerEnd="url(#sys-arrow-sig)" />
          <circle cx="556" cy="292" r="4.5" className="sys-sol-point" />
          <text x="668" y="238" textAnchor="end" className="sys-geo-label sys-geo-label--sig">n = (1, −2, 1)</text>
          <text x="466" y="434" className="sys-panel-note">Ax = 0：所有零空间方向</text>
        </g>

        {/* 几何注解 6：解集 */}
        <g className="sys-geo-layer sys-geo-layer--solution" aria-hidden={!is("solution")}>
          <text x="466" y="84" className="sys-panel-title">R³ 里的图景</text>
          <text x="466" y="104" className="sys-panel-sub">解集 = x_p + N(A)</text>
          <line x1="508" y1="352" x2="580" y2="308" className="sys-n-arrow" markerEnd="url(#sys-arrow-sig)" />
          <circle cx="508" cy="352" r="5" className="sys-sol-point" />
          <text x="520" y="372" className="sys-geo-label sys-geo-label--sig">x_p</text>
          <text x="588" y="304" className="sys-geo-label sys-geo-label--sig">n</text>
          <text x="466" y="434" className="sys-panel-note">不过原点：直线平移到 x_p</text>
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · A=[[1,1,1],[1,2,3],[2,3,4]]，b=(6,10,16) 的消元、LU、秩与解集</p>
    </div>
  );
}
