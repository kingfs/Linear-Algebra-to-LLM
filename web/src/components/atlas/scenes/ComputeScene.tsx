import type { SceneProps } from "./types";
import "./ComputeScene.css";

const CALLOUT: Record<string, [string, string]> = {
  matrix: ["GEMM 形状", "C[M,N] = A[M,K] × B[K,N]：每个输出元素是一行 A 与一列 B 的点积"],
  tile: ["分块", "把 C 切成 b×b 的 tile：A、B 的面板在片上被复用，AI ≈ b/4"],
  multiply: ["乘", "一个 C[i,j] 要读 A 的第 i 行与 B 的第 j 列，逐项相乘"],
  accumulate: ["累加", "沿 K 维把乘积加进同一个寄存器：K 次乘加得到 C[i,j]，共 2K FLOP"],
  bandwidth: ["带宽", "不分块时 AI 只有 0.25；分块 b=128 把 HBM 流量从约 550 GB 降到 4.3 GB"],
  roofline: ["Roofline", "拐点 = 峰值算力 ÷ 带宽：bf16 为 150；GEMM 的 AI≈683 落在算力受限区"],
};

const A = Array.from({ length: 12 }, (_, i) => i);
const B = Array.from({ length: 12 }, (_, i) => i);
const C = Array.from({ length: 16 }, (_, i) => i);

export default function ComputeScene({ focus, copy }: SceneProps) {
  const callout = copy?.[focus] || CALLOUT[focus] || CALLOUT.matrix;
  return (
    <div className={`scene scene--compute is-${focus}`} data-focus={focus}>
      <svg
        viewBox="0 0 720 540"
        role="img"
        aria-label="GEMM 与 Roofline 示意：矩阵形状、分块复用、乘加、K 维累加、带宽层次与算术强度拐点"
        className="scene-svg"
      >
        <title>GEMM 与 Roofline：形状、分块、乘加、带宽和拐点</title>
        <defs>
          <marker id="cp-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--signal)" />
          </marker>
          <marker id="cp-arrow-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--accent)" />
          </marker>
          <marker id="cp-arrow-line" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" fill="var(--line-strong)" />
          </marker>
        </defs>

        <g className="cp-head">
          <text x="44" y="50" className="cp-title">GEMM：C[M,N] = A[M,K] × B[K,N]</text>
          <text x="678" y="50" textAnchor="end" className="cp-kicker">BLAS Level-3 · 矩阵乘</text>
          <text x="44" y="72" className="cp-sub">M×K 乘 K×N 得 M×N；每个输出元素 = 一行 A 与一列 B 的点积</text>
        </g>

        {/* 三个矩阵：A[M,K] · B[K,N] = C[M,N] */}
        <g className="cp-matrix-grp">
          <text x="62" y="106" className="cp-mat-label">A · M×K（4×3）</text>
          <text x="224" y="106" className="cp-mat-label">B · K×N（3×4）</text>
          <text x="416" y="106" className="cp-mat-label">C · M×N（4×4）</text>
          <text x="188" y="188" textAnchor="middle" className="cp-op">×</text>
          <text x="372" y="188" textAnchor="middle" className="cp-op">=</text>

          {A.map((i) => {
            const r = Math.floor(i / 3);
            const c = i % 3;
            return (
              <rect key={`a-${i}`} x={62 + c * 30} y={118 + r * 30} width="30" height="30" className="cp-cell cp-cell--a" />
            );
          })}
          {B.map((i) => {
            const r = Math.floor(i / 4);
            const c = i % 4;
            return (
              <rect key={`b-${i}`} x={224 + c * 30} y={118 + r * 30} width="30" height="30" className="cp-cell cp-cell--b" />
            );
          })}
          {C.map((i) => {
            const r = Math.floor(i / 4);
            const c = i % 4;
            return (
              <rect key={`c-${i}`} x={416 + c * 30} y={118 + r * 30} width="30" height="30" className="cp-cell cp-cell--c" />
            );
          })}

          {/* 分块：C 中 b×b tile，对应 A 的 b×K 面板与 B 的 K×b 面板 */}
          <g className="cp-tile-hl">
            <rect x="62" y="148" width="90" height="60" className="cp-tile-a" />
            <rect x="254" y="118" width="60" height="90" className="cp-tile-b" />
            <rect x="446" y="148" width="60" height="60" className="cp-tile-c" />
            <text x="158" y="164" className="cp-hl-tag">b×K 面板</text>
            <text x="262" y="224" className="cp-hl-tag">K×b 面板</text>
            <text x="476" y="184" textAnchor="middle" className="cp-hl-tag cp-hl-tag--mid">b×b</text>
          </g>

          {/* 乘 / 累加：A 第 i 行、B 第 j 列与目标 C[i,j] */}
          <g className="cp-mul-hl">
            <rect x="62" y="148" width="90" height="30" className="cp-row-hl" />
            <rect x="284" y="118" width="30" height="90" className="cp-col-hl" />
            <rect x="476" y="148" width="30" height="30" className="cp-cell-hl" />
            <text x="158" y="166" className="cp-hl-tag">A[i,:]</text>
            <text x="262" y="230" className="cp-hl-tag">B[:,j]</text>
            <text x="480" y="254" className="cp-hl-tag">C[i,j]</text>
          </g>
        </g>

        <g className="cp-dims">
          <text x="62" y="256" className="cp-dim">M=4 · K=3</text>
          <text x="224" y="256" className="cp-dim">K=3 · N=4</text>
          <text x="416" y="256" className="cp-dim">M=4 · N=4</text>
        </g>

        {/* 累加徽标：只在 accumulate 出现 */}
        <g className="cp-acc-badge">
          <circle cx="478" cy="148" r="12" className="cp-acc-dot" />
          <text x="478" y="153" textAnchor="middle" className="cp-acc-sigma">Σ</text>
        </g>

        {/* 右侧读数卡：每步换一个关键量 */}
        <g className="cp-readout">
          <rect x="556" y="100" width="124" height="144" rx="10" className="cp-readout-bg" />
          <g className="cp-ro cp-ro-matrix">
            <text x="618" y="152" textAnchor="middle" className="cp-ro-big">2MNK</text>
            <text x="618" y="176" textAnchor="middle" className="cp-ro-label">FLOPs</text>
            <text x="618" y="202" textAnchor="middle" className="cp-ro-small">M=N=K=n</text>
            <text x="618" y="222" textAnchor="middle" className="cp-ro-small">n=4096 → 1.37e11</text>
          </g>
          <g className="cp-ro cp-ro-tile">
            <text x="618" y="152" textAnchor="middle" className="cp-ro-big">b/4</text>
            <text x="618" y="176" textAnchor="middle" className="cp-ro-label">分块后 AI</text>
            <text x="618" y="202" textAnchor="middle" className="cp-ro-small">b=128 → 32</text>
            <text x="618" y="222" textAnchor="middle" className="cp-ro-small">FLOP/byte</text>
          </g>
          <g className="cp-ro cp-ro-multiply">
            <text x="618" y="152" textAnchor="middle" className="cp-ro-big">2K</text>
            <text x="618" y="176" textAnchor="middle" className="cp-ro-label">每个 C[i,j]</text>
            <text x="618" y="202" textAnchor="middle" className="cp-ro-small">K 个乘加</text>
            <text x="618" y="222" textAnchor="middle" className="cp-ro-small">K=3 → 6 FLOP</text>
          </g>
          <g className="cp-ro cp-ro-accumulate">
            <text x="618" y="152" textAnchor="middle" className="cp-ro-big">K</text>
            <text x="618" y="176" textAnchor="middle" className="cp-ro-label">次乘加 / 输出</text>
            <text x="618" y="202" textAnchor="middle" className="cp-ro-small">每次 2 FLOP</text>
            <text x="618" y="222" textAnchor="middle" className="cp-ro-small">累加进寄存器</text>
          </g>
          <g className="cp-ro cp-ro-bandwidth">
            <text x="618" y="152" textAnchor="middle" className="cp-ro-big">201 MB</text>
            <text x="618" y="176" textAnchor="middle" className="cp-ro-label">三矩阵一遍</text>
            <text x="618" y="202" textAnchor="middle" className="cp-ro-small">4(MK+KN+MN)</text>
            <text x="618" y="222" textAnchor="middle" className="cp-ro-small">不分块 550 GB</text>
          </g>
        </g>

        {/* 面板 A：形状 */}
        <g className="cp-sheet cp-sheet--matrix">
          <rect x="44" y="270" width="634" height="182" rx="10" className="cp-sheet-bg" />
          <text x="62" y="298" className="cp-sheet-title">先看形状：M×K 乘 K×N 得 M×N</text>
          <text x="62" y="320" className="cp-sheet-sub">中间维度 K 必须相等；输出有 M×N 个元素，每个都要做 K 次乘加</text>
          <rect x="62" y="336" width="118" height="60" rx="8" className="cp-box cp-box--a" />
          <text x="121" y="362" textAnchor="middle" className="cp-box-main">A</text>
          <text x="121" y="384" textAnchor="middle" className="cp-box-sub">M × K</text>
          <text x="196" y="372" textAnchor="middle" className="cp-op-sm">×</text>
          <rect x="212" y="336" width="118" height="60" rx="8" className="cp-box cp-box--b" />
          <text x="271" y="362" textAnchor="middle" className="cp-box-main">B</text>
          <text x="271" y="384" textAnchor="middle" className="cp-box-sub">K × N</text>
          <text x="346" y="372" textAnchor="middle" className="cp-op-sm">=</text>
          <rect x="362" y="336" width="118" height="60" rx="8" className="cp-box cp-box--c" />
          <text x="421" y="362" textAnchor="middle" className="cp-box-main">C</text>
          <text x="421" y="384" textAnchor="middle" className="cp-box-sub">M × N</text>
          <text x="504" y="356" className="cp-mono-hot">FLOPs = 2MNK</text>
          <text x="504" y="380" className="cp-note">每个输出 2K FLOP</text>
          <text x="504" y="400" className="cp-note">n=4096：1.37e11</text>
          <text x="62" y="432" className="cp-note">示例：M=N=K=4096；bf16 300 TFLOPS 下算力约 0.46 ms，理想访存 201 MB 约 0.10 ms</text>
        </g>

        {/* 面板 B：分块 */}
        <g className="cp-sheet cp-sheet--tile">
          <rect x="44" y="270" width="634" height="182" rx="10" className="cp-sheet-bg" />
          <text x="62" y="298" className="cp-sheet-title">分块（tiling）：让每个字节被复用 b 次</text>
          <text x="62" y="320" className="cp-sheet-sub">输出切 b×b tile：读入 A 的 b×K 面板与 B 的 K×b 面板，算完一块再换下一块</text>
          <rect x="62" y="336" width="104" height="48" rx="7" className="cp-box cp-box--a" />
          <text x="114" y="357" textAnchor="middle" className="cp-box-main">A 的 b×K</text>
          <text x="114" y="373" textAnchor="middle" className="cp-box-sub">面板</text>
          <text x="180" y="366" textAnchor="middle" className="cp-op-sm">+</text>
          <rect x="190" y="336" width="104" height="48" rx="7" className="cp-box cp-box--b" />
          <text x="242" y="357" textAnchor="middle" className="cp-box-main">B 的 K×b</text>
          <text x="242" y="373" textAnchor="middle" className="cp-box-sub">面板</text>
          <line x1="298" y1="360" x2="320" y2="360" className="cp-link-a" markerEnd="url(#cp-arrow-a)" />
          <rect x="326" y="336" width="104" height="48" rx="7" className="cp-box cp-box--c" />
          <text x="378" y="357" textAnchor="middle" className="cp-box-main">C 的 b×b</text>
          <text x="378" y="373" textAnchor="middle" className="cp-box-sub">tile</text>
          <text x="62" y="408" className="cp-note">每个 tile 有 b² 个输出；K 维循环留在片上</text>
          <text x="62" y="432" className="cp-note">tile 不能无限大：共享内存 / 寄存器 / 并行度都限制 b</text>
          <text x="456" y="334" className="cp-note">分块后的算术强度</text>
          <text x="456" y="362" className="cp-mono-sm">b=64</text>
          <rect x="506" y="354" width="104" height="10" rx="5" className="cp-bar-track" />
          <rect x="506" y="354" width="26" height="10" rx="5" className="cp-bar-fill" />
          <text x="618" y="362" className="cp-bar-val">16</text>
          <text x="456" y="386" className="cp-mono-sm cp-mono-hot">b=128</text>
          <rect x="506" y="378" width="104" height="10" rx="5" className="cp-bar-track" />
          <rect x="506" y="378" width="52" height="10" rx="5" className="cp-bar-fill cp-bar-fill--hot" />
          <text x="618" y="386" className="cp-bar-val cp-bar-val--hot">32</text>
          <text x="456" y="410" className="cp-mono-sm">b=256</text>
          <rect x="506" y="402" width="104" height="10" rx="5" className="cp-bar-track" />
          <rect x="506" y="402" width="104" height="10" rx="5" className="cp-bar-fill" />
          <text x="618" y="410" className="cp-bar-val">64</text>
          <text x="456" y="434" className="cp-note">b=128 → AI = b/4 = 32 FLOP/byte</text>
        </g>

        {/* 面板 C：乘 */}
        <g className="cp-sheet cp-sheet--multiply">
          <rect x="44" y="270" width="634" height="182" rx="10" className="cp-sheet-bg" />
          <text x="62" y="298" className="cp-sheet-title">乘：C[i,j] 是一行 A 与一列 B 的点积</text>
          <text x="62" y="320" className="cp-sheet-sub">示例 i=2、j=3：A[2,:] = [1, 2, 3]，B[:,3] = [4, 5, 6]^T</text>
          <rect x="62" y="340" width="136" height="46" rx="7" className="cp-box cp-box--a" />
          <text x="130" y="368" textAnchor="middle" className="cp-box-main">k=1：1 × 4 = 4</text>
          <text x="208" y="370" textAnchor="middle" className="cp-op-inline">+</text>
          <rect x="218" y="340" width="136" height="46" rx="7" className="cp-box cp-box--a" />
          <text x="286" y="368" textAnchor="middle" className="cp-box-main">k=2：2 × 5 = 10</text>
          <text x="364" y="370" textAnchor="middle" className="cp-op-inline">+</text>
          <rect x="374" y="340" width="136" height="46" rx="7" className="cp-box cp-box--a" />
          <text x="442" y="368" textAnchor="middle" className="cp-box-main">k=3：3 × 6 = 18</text>
          <text x="525" y="370" textAnchor="middle" className="cp-op-inline">=</text>
          <rect x="540" y="340" width="120" height="46" rx="7" className="cp-box cp-box--c" />
          <text x="600" y="368" textAnchor="middle" className="cp-box-main">C[2,3] = 32</text>
          <text x="62" y="414" className="cp-note">K=3：3 次乘法 + 2 次加法；每个 C 元素共 2K = 6 FLOP</text>
          <text x="62" y="438" className="cp-note">整次矩阵乘：2MNK FLOP（MN 个输出 × 每个 2K）</text>
        </g>

        {/* 面板 D：累加 */}
        <g className="cp-sheet cp-sheet--accumulate">
          <rect x="44" y="270" width="634" height="182" rx="10" className="cp-sheet-bg" />
          <text x="62" y="298" className="cp-sheet-title">累加：沿 K 维把乘积加进同一个寄存器</text>
          <text x="62" y="320" className="cp-sheet-sub">acc ← acc + A[i,k]·B[k,j]；k 从 1 到 K，K=3 的示例</text>
          <rect x="62" y="340" width="104" height="54" rx="7" className="cp-box cp-box--a" />
          <text x="114" y="364" textAnchor="middle" className="cp-box-main">acc = 0</text>
          <text x="114" y="382" textAnchor="middle" className="cp-box-sub">寄存器初值</text>
          <line x1="170" y1="367" x2="184" y2="367" className="cp-link" markerEnd="url(#cp-arrow)" />
          <rect x="188" y="340" width="100" height="54" rx="7" className="cp-box cp-box--a" />
          <text x="238" y="362" textAnchor="middle" className="cp-box-main">k=1</text>
          <text x="238" y="380" textAnchor="middle" className="cp-box-sub">+1×4 = 4</text>
          <line x1="292" y1="367" x2="306" y2="367" className="cp-link" markerEnd="url(#cp-arrow)" />
          <rect x="310" y="340" width="100" height="54" rx="7" className="cp-box cp-box--a" />
          <text x="360" y="362" textAnchor="middle" className="cp-box-main">k=2</text>
          <text x="360" y="380" textAnchor="middle" className="cp-box-sub">+2×5 = 14</text>
          <line x1="414" y1="367" x2="428" y2="367" className="cp-link" markerEnd="url(#cp-arrow)" />
          <rect x="432" y="340" width="100" height="54" rx="7" className="cp-box cp-box--a" />
          <text x="482" y="362" textAnchor="middle" className="cp-box-main">k=3</text>
          <text x="482" y="380" textAnchor="middle" className="cp-box-sub">+3×6 = 18</text>
          <line x1="536" y1="367" x2="550" y2="367" className="cp-link" markerEnd="url(#cp-arrow)" />
          <rect x="554" y="340" width="106" height="54" rx="7" className="cp-box cp-box--c" />
          <text x="607" y="362" textAnchor="middle" className="cp-box-main">C[2,3]</text>
          <text x="607" y="380" textAnchor="middle" className="cp-box-sub">= 32</text>
          <text x="62" y="420" className="cp-note">每次乘加 = 2 FLOP；FMA 把乘与加合成一条指令</text>
          <text x="62" y="442" className="cp-note">K 维循环留在片上：同一 tile 的 A 行 / B 列不重复读 HBM</text>
        </g>

        {/* 面板 E：带宽 */}
        <g className="cp-sheet cp-sheet--bandwidth">
          <rect x="44" y="270" width="634" height="182" rx="10" className="cp-sheet-bg" />
          <text x="62" y="298" className="cp-sheet-title">带宽：每个字节能换来多少次计算（算术强度）</text>
          <text x="62" y="320" className="cp-sheet-sub">A、B 各读一遍、C 写一遍：Bytes = 4(MK + KN + MN)；n=4096 约 201 MB</text>
          <rect x="62" y="340" width="88" height="52" rx="7" className="cp-box cp-box--a" />
          <text x="106" y="362" textAnchor="middle" className="cp-box-main">HBM</text>
          <text x="106" y="382" textAnchor="middle" className="cp-box-sub">2 TB/s</text>
          <line x1="154" y1="366" x2="166" y2="366" className="cp-link-a" markerEnd="url(#cp-arrow-a)" />
          <rect x="170" y="340" width="70" height="52" rx="7" className="cp-box cp-box--a" />
          <text x="205" y="362" textAnchor="middle" className="cp-box-main">L2</text>
          <text x="205" y="380" textAnchor="middle" className="cp-box-sub">数十 MB</text>
          <line x1="244" y1="366" x2="256" y2="366" className="cp-link-a" markerEnd="url(#cp-arrow-a)" />
          <rect x="260" y="340" width="88" height="52" rx="7" className="cp-box cp-box--a" />
          <text x="304" y="362" textAnchor="middle" className="cp-box-main">SMEM/L1</text>
          <text x="304" y="380" textAnchor="middle" className="cp-box-sub">tile 常驻</text>
          <line x1="352" y1="366" x2="364" y2="366" className="cp-link-a" markerEnd="url(#cp-arrow-a)" />
          <rect x="368" y="340" width="84" height="52" rx="7" className="cp-box cp-box--c" />
          <text x="410" y="362" textAnchor="middle" className="cp-box-main">寄存器</text>
          <text x="410" y="380" textAnchor="middle" className="cp-box-sub">acc</text>
          <text x="62" y="414" className="cp-note">逐级搬近算力单元；tile 复用越多，HBM 流量越少</text>
          <text x="470" y="338" className="cp-note">算术强度 AI（FLOP/byte）</text>
          <text x="470" y="368" className="cp-mono-sm">GEMV（M=1）</text>
          <text x="660" y="368" textAnchor="end" className="cp-mono-sm cp-mono-hot">AI≈1</text>
          <rect x="470" y="374" width="184" height="10" rx="5" className="cp-bar-track" />
          <rect x="470" y="374" width="6" height="10" rx="3" className="cp-bar-fill cp-bar-fill--hot" />
          <text x="470" y="397" className="cp-mono-sm">GEMM（n=4096）</text>
          <text x="660" y="397" textAnchor="end" className="cp-mono-sm cp-mono-hot">AI≈683</text>
          <rect x="470" y="403" width="184" height="10" rx="5" className="cp-bar-track" />
          <rect x="470" y="403" width="180" height="10" rx="5" className="cp-bar-fill" />
          <line x1="509" y1="350" x2="509" y2="418" className="cp-threshold" />
          <text x="514" y="354" className="cp-threshold-label">拐点 150</text>
          <text x="470" y="436" className="cp-note">GEMV 带宽受限；GEMM 算力受限</text>
          <text x="62" y="442" className="cp-note">不分块 AI≈0.25 → 0.275 s；b=128 → 4.3 GB、2.15 ms</text>
        </g>

        {/* 面板 F：Roofline（整幅图替换矩阵区） */}
        <g className="cp-roofline">
          <rect x="44" y="84" width="634" height="368" rx="10" className="cp-sheet-bg" />
          <text x="62" y="114" className="cp-sheet-title">Roofline：两个天花板取较小者</text>
          <text x="62" y="138" className="cp-sheet-sub">T = max(FLOPs / 峰值算力, Bytes / 带宽)；拐点 = 峰值算力 ÷ 带宽</text>
          <text x="92" y="176" className="cp-note">↑ 性能（TFLOPS，对数）</text>
          <text x="646" y="424" textAnchor="end" className="cp-note">AI（FLOP/byte，对数）→</text>
          <line x1="86" y1="186" x2="86" y2="430" className="cp-axis" />
          <line x1="86" y1="430" x2="646" y2="430" className="cp-axis" />
          <line x1="90" y1="404" x2="483" y2="254" className="cp-roof-band" />
          <line x1="483" y1="254" x2="636" y2="254" className="cp-roof-plateau cp-roof-plateau--bf16" />
          <line x1="270" y1="335" x2="636" y2="335" className="cp-roof-plateau cp-roof-plateau--fp32" />
          <line x1="600" y1="254" x2="600" y2="335" className="cp-roof-drop" />
          <line x1="90" y1="430" x2="90" y2="436" className="cp-axis-tick" />
          <line x1="270" y1="430" x2="270" y2="436" className="cp-axis-tick" />
          <line x1="450" y1="430" x2="450" y2="436" className="cp-axis-tick" />
          <line x1="630" y1="430" x2="630" y2="436" className="cp-axis-tick" />
          <text x="90" y="447" textAnchor="middle" className="cp-axis-label">1</text>
          <text x="270" y="447" textAnchor="middle" className="cp-axis-label">10</text>
          <text x="450" y="447" textAnchor="middle" className="cp-axis-label">100</text>
          <text x="630" y="447" textAnchor="middle" className="cp-axis-label">1000</text>
          <circle cx="270" cy="335" r="5" className="cp-ridge" />
          <circle cx="483" cy="254" r="5" className="cp-ridge" />
          <text x="630" y="244" textAnchor="end" className="cp-roof-label cp-roof-label--bf16">bf16 峰值 300 TFLOPS</text>
          <text x="282" y="325" className="cp-roof-label cp-roof-label--fp32">fp32 峰值 20 TFLOPS</text>
          <text x="278" y="355" className="cp-roof-note">拐点 10</text>
          <text x="491" y="274" className="cp-roof-note">拐点 150</text>
          <text x="230" y="420" className="cp-roof-note">带宽上限 2 TB/s</text>
          <text x="592" y="300" textAnchor="end" className="cp-roof-note">GEMM n=4096 · AI≈683</text>
          <circle cx="90" cy="404" r="6" className="cp-roof-dot cp-roof-dot--signal" />
          <text x="102" y="420" className="cp-roof-note">GEMV M=1 · AI≈1</text>
          <circle cx="600" cy="254" r="5.5" className="cp-roof-dot cp-roof-dot--bf16" />
          <circle cx="600" cy="335" r="5.5" className="cp-roof-dot cp-roof-dot--fp32" />
        </g>

        <g className="scene-callout">
          <rect x="40" y="474" width="640" height="46" rx="10" className="scene-callout-bg" />
          <text x="58" y="503" className="scene-mono scene-callout-kicker">{callout[0]}</text>
          <text x="172" y="503" className="scene-callout-text">{callout[1]}</text>
        </g>
      </svg>
      <p className="scene__foot">概念示意 · GEMM 与 Roofline；数值按量级估算，非实测</p>
    </div>
  );
}
