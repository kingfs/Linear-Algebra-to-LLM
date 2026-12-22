import type { SceneProps } from "./types";
import "./IterationScene.css";

const FOCI = ["start", "update", "residual", "adjust", "converge", "rate"] as const;

const FOCUS_LABEL: Record<string, string> = {
  start: "起点",
  update: "更新",
  residual: "残差",
  adjust: "调整方向",
  converge: "收敛",
  rate: "收敛率",
};

const CALLOUT: Record<string, [string, string]> = {
  start: ["起点", "v₀ = (2, 0)，x₀ = 0：一个随机方向，一个初始猜测"],
  update: ["更新", "v₁ ∝ Av₀ = (4, 2)；x₁ = x₀ + α₀p₀ = (1, 0)"],
  residual: ["残差", "r₁ = b − Ax₁ = (0, −1)；副方向每步 ×1/3"],
  adjust: ["调整方向", "归一化 v₁/‖v₁‖；p₁ = r₁ + ¼p₀ 与 p₀ A-共轭"],
  converge: ["收敛", "幂迭代方向 → 45°；CG 第 2 步 r₂ = 0 到 x*"],
  rate: ["收敛率", "幂迭代 ×1/3；CG 由 κ=3 控制，收敛比 ≈ 0.27"],
};

/* A = [[2,1],[1,2]]：λ₁=3 沿 e₁=(1,1)/√2，λ₂=1 沿 e₂=(1,−1)/√2。
   幂迭代：v₀=(2,0) → Av₀=(4,2)（26.6°）→ A²v₀=(10,8)（38.7°）→ A³v₀=(28,26)（42.9°）→ 45°；
   收敛比 |λ₂/λ₁| = 1/3。
   共轭梯度：解 Ax=b，b=(2,0)，x₀=(0,0)；r₀=p₀=(2,0)，α₀=½ → x₁=(1,0)；
   r₁=(0,−1)，β₀=¼，p₁=(0.5,−1)，α₁=2/3 → x₂=(4/3,−2/3)=x*，r₂=0；κ=3，
   CG 收敛比 ≤ (√3−1)/(√3+1) ≈ 0.268。 */

/* 左：单位圆（幂迭代），圆心 (190, 238)，半径 96 */
const CX = 190;
const CY = 238;
const R = 96;
const V0X = CX + R;
const V0Y = CY;
const V1X = CX + R * 0.8944;
const V1Y = CY - R * 0.4472;
const V2X = CX + R * 0.7809;
const V2Y = CY - R * 0.6247;
const V3X = CX + R * 0.7329;
const V3Y = CY - R * 0.6803;
const RAW_X = CX + 132 * 0.8944;
const RAW_Y = CY - 132 * 0.4472;
const FOOT_X = 254.4;
const FOOT_Y = 173.6;

/* 右：CG 等高线（解 Ax=b），中心 x*=(525, 242)，72 px / 单位 */
const SX = 525;
const SY = 242;
const X0X = 429;
const X0Y = 194;
const X1X = 501;
const X1Y = 194;
const R1Y = 266;
const P1X = 537;
const P1Y = 266;

export default function IterationScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.start;
  const is = (k: string) => focus === k;
  const activeIndex = (FOCI as readonly string[]).indexOf(focus);
  const stepNo = activeIndex >= 0 ? activeIndex + 1 : 1;

  return (
    <div className={`scene scene--iteration is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="幂迭代与共轭梯度示意：左图 A=[[2,1],[1,2]] 下 v₀=(2,0) 每步乘 A 再归一化，方向从 0° 转到 26.6°、38.7°、42.9° 逼近主特征方向 45°；右图在椭圆等高线上解 Ax=b，x₀=(0,0) 经 p₀ 到 x₁=(1,0)，再沿 A-共轭的 p₁ 两步到达 x*=(4/3,−2/3)，r₂=0"
        className="scene-svg"
      >
        <title>迭代法：幂迭代的方向收敛与共轭梯度的残差、共轭方向、收敛率</title>
        <defs>
          <marker id="it-arrow-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="it-arrow-sig" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="it-arrow-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink)" />
          </marker>
          <marker id="it-arrow-axis" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--ink-faint)" />
          </marker>
        </defs>

        {/* 顶部标题 */}
        <text x="44" y="34" className="it-head">迭代法 · 幂迭代与共轭梯度</text>
        <text x="678" y="34" textAnchor="end" className="it-step">
          STEP {String(stepNo).padStart(2, "0")} / 06 · {FOCUS_LABEL[focus] || focus}
        </text>

        {/* ================= 左卡：幂迭代 ================= */}
        <rect x="32" y="52" width="326" height="400" rx="12" className="it-card" />
        <text x="48" y="78" className="it-card-title">幂迭代 · A = [[2,1],[1,2]]</text>
        <text x="48" y="97" className="it-card-sub">每步乘 A 再归一化：方向被 e₁ 吸过去</text>

        <g aria-hidden="true">
          <line x1="86" y1={CY} x2="294" y2={CY} className="it-axis" />
          <line x1={CX} y1="144" x2={CX} y2="336" className="it-axis" />
          <text x="298" y={CY - 6} className="it-axis-label">x</text>
          <text x={CX + 8} y="146" className="it-axis-label">y</text>
          <circle cx={CX} cy={CY} r={R} className="it-circle" />
          <line x1="101.6" y1="326.4" x2="278.4" y2="149.6" className="it-eigenline" />
          <text x="300" y="140" textAnchor="end" className="it-eigen-label">e₁ · λ₁ = 3</text>
          <circle cx={CX} cy={CY} r="3.5" className="it-origin-dot" />
          <line x1="48" y1="352" x2="342" y2="352" className="it-divider" />
        </g>

        {/* 左 1 拍：起点 v₀ */}
        <g className="it-layer it-layer--start" aria-hidden={!is("start")}>
          <line x1={CX} y1={CY} x2={V0X} y2={V0Y} className="it-arrow it-arrow--accent" markerEnd="url(#it-arrow-accent)" />
          <circle cx={V0X} cy={V0Y} r="4" className="it-point it-point--accent" />
          <text x={V0X - 4} y={CY + 20} textAnchor="end" className="it-vec-label it-vec-label--accent">v₀</text>
          <path d="M 238 238 A 48 48 0 0 0 223.9 204.1" className="it-arc" />
          <text x="244" y="216" className="it-arc-label">45°</text>
          <text x="48" y="378" className="it-readout it-readout--hot">起点 v₀ = (2, 0)，与主方向夹角 45°</text>
          <text x="48" y="402" className="it-readout">主特征向量 e₁ = (1, 1)/√2，λ₁ = 3</text>
          <text x="48" y="426" className="it-readout">副方向 λ₂ = 1：比值 |λ₂/λ₁| = 1/3</text>
        </g>

        {/* 左 2 拍：更新 v₁ = Av₀ 归一化 */}
        <g className="it-layer it-layer--update" aria-hidden={!is("update")}>
          <line x1={CX} y1={CY} x2={V0X} y2={V0Y} className="it-arrow it-arrow--ghost" />
          <line x1={CX} y1={CY} x2={V1X} y2={V1Y} className="it-arrow it-arrow--sig" markerEnd="url(#it-arrow-sig)" />
          <circle cx={V1X} cy={V1Y} r="4.5" className="it-point it-point--sig" />
          <text x="286" y="204" className="it-vec-label it-vec-label--sig">v₁</text>
          <path d="M 252 238 A 62 62 0 0 0 245.5 210.3" className="it-arc" />
          <text x="258" y="228" className="it-arc-label">26.6°</text>
          <text x="48" y="378" className="it-readout it-readout--hot">Av₀ = (4, 2)，方向 26.6°</text>
          <text x="48" y="402" className="it-readout">乘 A 把方向从 0° 扭到 26.6°</text>
          <text x="48" y="426" className="it-readout">长度 ‖Av₀‖ = √20 ≈ 4.47，再归一化</text>
        </g>

        {/* 左 3 拍：残差（偏离主方向的 e₂ 分量） */}
        <g className="it-layer it-layer--residual" aria-hidden={!is("residual")}>
          <line x1={CX} y1={CY} x2={FOOT_X} y2={FOOT_Y} className="it-arrow it-arrow--accent-ghost" markerEnd="url(#it-arrow-accent)" />
          <line x1={CX} y1={CY} x2={V1X} y2={V1Y} className="it-arrow it-arrow--sig" markerEnd="url(#it-arrow-sig)" />
          <circle cx={V1X} cy={V1Y} r="4.5" className="it-point it-point--sig" />
          <circle cx={FOOT_X} cy={FOOT_Y} r="3" className="it-point it-point--accent" />
          <line x1={FOOT_X} y1={FOOT_Y} x2={V1X} y2={V1Y} className="it-residual" markerEnd="url(#it-arrow-sig)" />
          <text x="246" y="160" textAnchor="end" className="it-vec-label it-vec-label--sig">副方向 ×1/3</text>
          <text x="48" y="378" className="it-readout it-readout--hot">拆到特征方向：v = c₁e₁ + c₂e₂</text>
          <text x="48" y="402" className="it-readout">副方向 c₂ 每步 ×(λ₂/λ₁) = ×1/3</text>
          <text x="48" y="426" className="it-readout">夹角 18.4° → 6.3°：偏离主方向越来越少</text>
        </g>

        {/* 左 4 拍：调整方向（归一化） */}
        <g className="it-layer it-layer--adjust" aria-hidden={!is("adjust")}>
          <line x1={CX} y1={CY} x2={RAW_X} y2={RAW_Y} className="it-arrow it-arrow--raw" markerEnd="url(#it-arrow-accent)" />
          <text x="314" y="176" className="it-vec-label it-vec-label--accent">Av₀</text>
          <line x1={CX} y1={CY} x2={V1X} y2={V1Y} className="it-arrow it-arrow--sig" markerEnd="url(#it-arrow-sig)" />
          <circle cx={V1X} cy={V1Y} r="4.5" className="it-point it-point--sig" />
          <text x="284" y="214" className="it-vec-label it-vec-label--sig">v₁</text>
          <text x="48" y="378" className="it-readout it-readout--hot">归一化：v ← Av / ‖Av‖₂</text>
          <text x="48" y="402" className="it-readout">只把长度钉回 1，方向不变</text>
          <text x="48" y="426" className="it-readout">防止上溢 / 下溢；不改变收敛比 1/3</text>
        </g>

        {/* 左 5 拍：收敛 */}
        <g className="it-layer it-layer--converge" aria-hidden={!is("converge")}>
          <line x1={CX} y1={CY} x2={V0X} y2={V0Y} className="it-arrow it-arrow--ghost" />
          <line x1={CX} y1={CY} x2={V1X} y2={V1Y} className="it-arrow it-arrow--sig" markerEnd="url(#it-arrow-sig)" />
          <line x1={CX} y1={CY} x2={V2X} y2={V2Y} className="it-arrow it-arrow--sig-mid" markerEnd="url(#it-arrow-sig)" />
          <line x1={CX} y1={CY} x2={V3X} y2={V3Y} className="it-arrow it-arrow--sig-strong" markerEnd="url(#it-arrow-sig)" />
          {[
            [V1X, V1Y, "v₁", 288, 202, "start"],
            [V2X, V2Y, "v₂", 276, 174, "start"],
            [V3X, V3Y, "v₃", 250, 166, "end"],
          ].map(([x, y, label, lx, ly, anchor]) => (
            <g key={String(label)}>
              <circle cx={Number(x)} cy={Number(y)} r="3.8" className="it-point it-point--sig" />
              <text x={Number(lx)} y={Number(ly)} textAnchor={String(anchor) as "start" | "end"} className="it-vec-label it-vec-label--sig">
                {label}
              </text>
            </g>
          ))}
          <text x="48" y="378" className="it-readout it-readout--hot">方向 0° → 26.6° → 38.7° → 42.9° → 45°</text>
          <text x="48" y="402" className="it-readout">与主方向夹角：45° → 18.4° → 6.3° → 2.1°</text>
          <text x="48" y="426" className="it-readout">约 7 步后方向几乎与 e₁ 重合</text>
        </g>

        {/* 左 6 拍：收敛率（几何级数衰减条） */}
        <g className="it-layer it-layer--rate" aria-hidden={!is("rate")}>
          <line x1={CX} y1={CY} x2={V0X} y2={V0Y} className="it-arrow it-arrow--ghost" />
          <line x1={CX} y1={CY} x2={V1X} y2={V1Y} className="it-arrow it-arrow--sig" markerEnd="url(#it-arrow-sig)" />
          <line x1={CX} y1={CY} x2={V2X} y2={V2Y} className="it-arrow it-arrow--sig-mid" />
          <line x1={CX} y1={CY} x2={V3X} y2={V3Y} className="it-arrow it-arrow--sig-strong" />
          <text x="48" y="368" className="it-readout it-readout--hot">r = |λ₂/λ₁| = 1/3：残留误差 ×1/3</text>
          {[
            [64, 36, "1", "k=0"],
            [120, 12, "1/3", "k=1"],
            [176, 4, "1/9", "k=2"],
            [232, 1.5, "1/27", "k=3"],
          ].map(([x, h, value, label]) => (
            <g key={String(label)}>
              <rect x={Number(x)} y={430 - Number(h)} width="40" height={Number(h)} rx="3" className="it-decay-bar" />
              <text x={Number(x) + 20} y={430 - Number(h) - 5} textAnchor="middle" className="it-decay-value">{value}</text>
              <text x={Number(x) + 20} y="444" textAnchor="middle" className="it-decay-label">{label}</text>
            </g>
          ))}
        </g>

        {/* ================= 右卡：共轭梯度 ================= */}
        <rect x="362" y="52" width="326" height="400" rx="12" className="it-card" />
        <text x="378" y="78" className="it-card-title">共轭梯度 · 解 Ax = b</text>
        <text x="378" y="97" className="it-card-sub">b = (2, 0)，x* = (4/3, −2/3)；椭圆为 f(x) 等高线</text>

        <g aria-hidden="true">
          <g transform={`rotate(45 ${SX} ${SY})`}>
            <ellipse cx={SX} cy={SY} rx="118" ry="68" className="it-contour" />
            <ellipse cx={SX} cy={SY} rx="80" ry="46" className="it-contour" />
            <ellipse cx={SX} cy={SY} rx="42" ry="24" className="it-contour it-contour--inner" />
          </g>
          <circle cx={SX} cy={SY} r="4.5" className="it-target" />
          <text x={SX + 10} y={SY + 6} className="it-target-label">x*</text>
          <text x="668" y="120" textAnchor="end" className="it-geo-note">等高线 f(x) = c</text>
          <line x1="378" y1="352" x2="672" y2="352" className="it-divider" />
        </g>

        {/* 右 1 拍：起点与 r₀ = p₀ */}
        <g className="it-layer it-layer--start" aria-hidden={!is("start")}>
          <circle cx={X0X} cy={X0Y} r="5" className="it-point it-point--ink" />
          <line x1={X0X} y1={X0Y} x2={X1X + 72} y2={X1Y} className="it-step-arrow" markerEnd="url(#it-arrow-sig)" />
          <text x={X0X - 8} y={X0Y + 20} textAnchor="end" className="it-vec-label">x₀ = 0</text>
          <text x="501" y="184" textAnchor="middle" className="it-vec-label it-vec-label--sig">r₀ = p₀ = (2, 0)</text>
          <text x="378" y="378" className="it-readout it-readout--hot">x₀ = 0，r₀ = b − Ax₀ = (2, 0)</text>
          <text x="378" y="402" className="it-readout">p₀ = r₀：先沿最陡下降方向</text>
          <text x="378" y="426" className="it-readout">目标：压到椭圆中心 x*</text>
        </g>

        {/* 右 2 拍：第一步更新 */}
        <g className="it-layer it-layer--update" aria-hidden={!is("update")}>
          <circle cx={X0X} cy={X0Y} r="4.5" className="it-point it-point--ink" />
          <circle cx={X1X} cy={X1Y} r="5" className="it-point it-point--sig" />
          <line x1={X0X} y1={X0Y} x2={X1X + 72} y2={X1Y} className="it-step-arrow it-step-arrow--ghost" markerEnd="url(#it-arrow-sig)" />
          <line x1={X0X} y1={X0Y} x2={X1X} y2={X1Y} className="it-step-arrow" markerEnd="url(#it-arrow-sig)" />
          <text x={X0X - 8} y={X0Y - 10} textAnchor="end" className="it-vec-label">x₀</text>
          <text x={X1X + 8} y={X1Y - 10} className="it-vec-label it-vec-label--sig">x₁ = (1, 0)</text>
          <text x="465" y="212" textAnchor="middle" className="it-vec-label it-vec-label--sig">p₀</text>
          <text x="378" y="378" className="it-readout it-readout--hot">α₀ = r₀ᵀr₀ / p₀ᵀAp₀ = 4/8 = ½</text>
          <text x="378" y="402" className="it-readout">x₁ = x₀ + α₀p₀ = (1, 0)</text>
          <text x="378" y="426" className="it-readout">第一步走进椭圆内层</text>
        </g>

        {/* 右 3 拍：残差 r₁ */}
        <g className="it-layer it-layer--residual" aria-hidden={!is("residual")}>
          <circle cx={X0X} cy={X0Y} r="4" className="it-point it-point--ink" />
          <circle cx={X1X} cy={X1Y} r="5" className="it-point it-point--sig" />
          <line x1={X0X} y1={X0Y} x2={X1X} y2={X1Y} className="it-step-arrow it-step-arrow--dim" markerEnd="url(#it-arrow-sig)" />
          <line x1={X1X} y1={X1Y} x2={X1X} y2={R1Y} className="it-res-arrow" markerEnd="url(#it-arrow-sig)" />
          <path d="M 491 194 L 491 204 L 501 204" className="it-rightangle" />
          <text x={X0X - 8} y={X0Y - 10} textAnchor="end" className="it-vec-label">x₀</text>
          <text x={X1X + 8} y={X1Y - 10} className="it-vec-label it-vec-label--sig">x₁</text>
          <text x={X1X + 10} y="232" className="it-vec-label it-vec-label--sig">r₁ = (0, −1)</text>
          <text x={X1X + 10} y="286" className="it-geo-note">‖r₁‖ = 1，比 ‖r₀‖ 小</text>
          <text x="378" y="378" className="it-readout it-readout--hot">r₁ = b − A x₁ = (0, −1)</text>
          <text x="378" y="402" className="it-readout">‖r₁‖ = 1，‖r₀‖ = 2</text>
          <text x="378" y="426" className="it-readout">r₁ ⊥ p₀：新残差与旧方向垂直</text>
        </g>

        {/* 右 4 拍：调整方向 p₁（A-共轭） */}
        <g className="it-layer it-layer--adjust" aria-hidden={!is("adjust")}>
          <circle cx={X0X} cy={X0Y} r="4" className="it-point it-point--ink" />
          <circle cx={X1X} cy={X1Y} r="5" className="it-point it-point--sig" />
          <line x1={X0X} y1={X0Y} x2={X1X} y2={X1Y} className="it-step-arrow it-step-arrow--dim" markerEnd="url(#it-arrow-sig)" />
          <line x1={X1X} y1={X1Y} x2={X1X} y2={R1Y} className="it-res-arrow it-res-arrow--dim" markerEnd="url(#it-arrow-sig)" />
          <line x1={X1X} y1={X1Y} x2={P1X} y2={P1Y} className="it-p1-arrow" markerEnd="url(#it-arrow-sig)" />
          <circle cx={X1X} cy={X1Y} r="5" className="it-point it-point--sig" />
          <circle cx={SX} cy={SY} r="5" className="it-target" />
          <text x={X0X - 8} y={X0Y - 10} textAnchor="end" className="it-vec-label">x₀</text>
          <text x={X1X + 8} y={X1Y - 10} className="it-vec-label it-vec-label--sig">x₁</text>
          <text x="540" y="270" className="it-vec-label it-vec-label--sig">p₁</text>
          <text x="378" y="378" className="it-readout it-readout--hot">β₀ = ‖r₁‖² / ‖r₀‖² = 1/4</text>
          <text x="378" y="402" className="it-readout">p₁ = r₁ + β₀p₀ = (0.5, −1)</text>
          <text x="378" y="426" className="it-readout">p₀ᵀ A p₁ = 0：方向 A-共轭，不回头</text>
        </g>

        {/* 右 5 拍：收敛（两步到 x*） */}
        <g className="it-layer it-layer--converge" aria-hidden={!is("converge")}>
          <circle cx={X0X} cy={X0Y} r="4" className="it-point it-point--ink" />
          <circle cx={X1X} cy={X1Y} r="5" className="it-point it-point--sig" />
          <line x1={X0X} y1={X0Y} x2={X1X} y2={X1Y} className="it-step-arrow it-step-arrow--dim" markerEnd="url(#it-arrow-sig)" />
          <line x1={X1X} y1={X1Y} x2={SX} y2={SY} className="it-step-arrow" markerEnd="url(#it-arrow-sig)" />
          <circle cx={SX} cy={SY} r="8" className="it-target-ring" />
          <circle cx={SX} cy={SY} r="4.5" className="it-target" />
          <text x={X0X - 8} y={X0Y - 10} textAnchor="end" className="it-vec-label">x₀</text>
          <text x={X1X + 8} y={X1Y - 10} className="it-vec-label it-vec-label--sig">x₁</text>
          <text x={SX - 12} y={SY + 24} textAnchor="end" className="it-vec-label it-vec-label--sig">x₂ = x*</text>
          <text x={SX + 12} y={SY - 8} className="it-geo-label it-geo-label--hot">r₂ = 0</text>
          <text x="378" y="378" className="it-readout it-readout--hot">α₁ = 2/3 → x₂ = (4/3, −2/3) = x*</text>
          <text x="378" y="402" className="it-readout">r₂ = 0：2 步精确收敛（n = 2）</text>
          <text x="378" y="426" className="it-readout">椭圆中心就是解 x*</text>
        </g>

        {/* 右 6 拍：条件数与收敛率 */}
        <g className="it-layer it-layer--rate" aria-hidden={!is("rate")}>
          <line x1="450" y1="167" x2="600" y2="317" className="it-eigaxis" markerStart="url(#it-arrow-axis)" markerEnd="url(#it-arrow-axis)" />
          <line x1="480" y1="289" x2="570" y2="199" className="it-eigaxis" markerStart="url(#it-arrow-axis)" markerEnd="url(#it-arrow-axis)" />
          <circle cx={SX} cy={SY} r="5" className="it-target" />
          <text x="606" y="342" textAnchor="end" className="it-geo-label">λmin = 1 · 长轴</text>
          <text x="668" y="196" textAnchor="end" className="it-geo-label">λmax = 3 · 短轴</text>
          <text x="378" y="120" className="it-geo-note">κ 越大，椭圆越扁、收敛越慢</text>
          <text x="668" y="138" textAnchor="end" className="it-geo-label it-geo-label--hot">κ = 3 / 1 = 3</text>
          <text x="378" y="378" className="it-readout it-readout--hot">条件数 κ = λmax / λmin = 3</text>
          <text x="378" y="402" className="it-readout">CG 收敛比 ≤ (√κ−1)/(√κ+1) ≈ 0.268</text>
          <text x="378" y="426" className="it-readout">κ 越大山谷越扁，迭代越慢</text>
        </g>

        {/* 底部 callout */}
        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · A=[[2,1],[1,2]]：幂迭代转向 e₁=(1,1)/√2；CG 两步到 x*=(4/3,−2/3)</p>
    </div>
  );
}
