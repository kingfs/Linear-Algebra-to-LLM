import { useEffect, useRef, useState } from "react";
import MathText from "../../lib/MathText";
import { idbGet, idbPut, type Progress } from "../../lib/db";
import { withBase } from "../../lib/base";
import VectorScene from "./scenes/VectorScene";
import TransformScene from "./scenes/TransformScene";
import AttentionScene from "./scenes/AttentionScene";
import OptimizationScene from "./scenes/OptimizationScene";
import DistributionScene from "./scenes/DistributionScene";
import MemoryScene from "./scenes/MemoryScene";
import DecisionScene from "./scenes/DecisionScene";
import PrecisionScene from "./scenes/PrecisionScene";
import TensorScene from "./scenes/TensorScene";
import SpaceScene from "./scenes/SpaceScene";
import LinearMapScene from "./scenes/LinearMapScene";
import DeterminantScene from "./scenes/DeterminantScene";
import EigenScene from "./scenes/EigenScene";
import ComputeScene from "./scenes/ComputeScene";
import QuantScene from "./scenes/QuantScene";
import NormScene from "./scenes/NormScene";
import ProjectionScene from "./scenes/ProjectionScene";
import SystemsScene from "./scenes/SystemsScene";
import IterationScene from "./scenes/IterationScene";
import ConstraintScene from "./scenes/ConstraintScene";
import MarkovScene from "./scenes/MarkovScene";
import MatMulScene from "./scenes/MatMulScene";
import RopeScene from "./scenes/RopeScene";
import MoeScene from "./scenes/MoeScene";
import SamplingScene from "./scenes/SamplingScene";
import BackpropScene from "./scenes/BackpropScene";
import StateScene from "./scenes/StateScene";
import ContextScene from "./scenes/ContextScene";
import PipelineScene from "./scenes/PipelineScene";
import SchedulingScene from "./scenes/SchedulingScene";

export type AtlasStep = { focus: string; title: string; body: string; note: string };
export type AtlasCheck = { prompt: string; options: string[]; answer: number; explanation: string };
export type AtlasLessonData = {
  id: string;
  order: number;
  scene: string;
  concept: string;
  source: string;
  sourceRoute: string;
  route: string;
  title: string;
  subtitle: string;
  summary: string;
  minutes: number;
  difficulty: number;
  steps: AtlasStep[];
  check: AtlasCheck;
  sceneCopy?: Record<string, [string, string]>;
  sceneConfig?: Record<string, unknown>;
};
export type AtlasLessonMeta = { id: string; route: string; title: string; order: number };

const SCENES: Record<string, typeof VectorScene> = {
  vectors: VectorScene,
  transform: TransformScene,
  attention: AttentionScene,
  optimization: OptimizationScene,
  distribution: DistributionScene,
  memory: MemoryScene,
  decision: DecisionScene,
  precision: PrecisionScene,
  tensor: TensorScene,
  space: SpaceScene,
  "linear-map": LinearMapScene,
  determinant: DeterminantScene,
  eigen: EigenScene,
  compute: ComputeScene,
  quant: QuantScene,
  norm: NormScene,
  projection: ProjectionScene,
  systems: SystemsScene,
  iteration: IterationScene,
  constraint: ConstraintScene,
  markov: MarkovScene,
  matmul: MatMulScene,
  rope: RopeScene,
  moe: MoeScene,
  sampling: SamplingScene,
  backprop: BackpropScene,
  state: StateScene,
  context: ContextScene,
  pipeline: PipelineScene,
  scheduling: SchedulingScene,
};

const SCENE_LABELS: Record<string, string> = {
  vectors: "向量 / 投影",
  transform: "矩阵 / 变换",
  attention: "Attention / 链路",
  optimization: "优化 / 迭代",
  distribution: "分布 / 数据",
  memory: "显存 / 预算",
  decision: "评测 / 决策",
  precision: "数值 / 浮点",
  tensor: "张量 / 形状",
  space: "空间 / 基",
  "linear-map": "矩阵 / 线性映射",
  determinant: "行列式 / 面积",
  eigen: "特征值 / 方向",
  compute: "GEMM / 算力",
  quant: "量化 / 尺度",
  norm: "范数 / 归一化",
  projection: "投影 / 正交化",
  systems: "方程组 / 消元",
  iteration: "迭代 / 收敛",
  constraint: "约束优化",
  markov: "马尔可夫链",
  matmul: "矩阵乘法",
  rope: "位置编码 / RoPE",
  moe: "MoE 路由",
  sampling: "采样",
  backprop: "反向传播",
  state: "状态 / 循环",
  context: "长上下文",
  pipeline: "推理管线",
  scheduling: "调度 / 并发",
};

export default function AtlasLesson({
  lesson,
  lessons,
}: {
  lesson: AtlasLessonData;
  lessons: AtlasLessonMeta[];
}) {
  const total = lesson.steps.length;
  const [step, setStep] = useState(0);
  const [completed, setCompleted] = useState(false);
  const [ready, setReady] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);
  const [submitted, setSubmitted] = useState(false);
  const [checkCorrect, setCheckCorrect] = useState(false);
  const record = useRef<Progress>({ route: lesson.route, readAt: 0, atlasStep: 0, atlasCompletedAt: 0 });

  useEffect(() => {
    let alive = true;
    idbGet<Progress>("progress", lesson.route)
      .then((saved) => {
        if (!alive || !saved) return;
        record.current = {
          route: lesson.route,
          readAt: saved.readAt || 0,
          atlasStep: saved.atlasStep ?? 0,
          atlasCompletedAt: saved.atlasCompletedAt || 0,
        };
        if (typeof saved.atlasStep === "number") setStep(Math.min(total - 1, Math.max(0, saved.atlasStep)));
        if (saved.atlasCompletedAt) setCompleted(true);
      })
      .catch(() => {})
      .finally(() => {
        if (alive) setReady(true);
      });
    return () => {
      alive = false;
    };
  }, [lesson.route, total]);

  useEffect(() => {
    if (!ready) return;
    const next = { ...record.current, route: lesson.route, atlasStep: step };
    record.current = next;
    idbPut("progress", next).catch(() => {});
  }, [step, ready, lesson.route]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
      const el = e.target as HTMLElement | null;
      if (el && (el.closest("input, textarea, select, [contenteditable='true']"))) return;
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        setStep((s) => Math.min(total - 1, Math.max(0, s + (e.key === "ArrowRight" ? 1 : -1))));
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [total]);

  function go(index: number) {
    setStep(Math.min(total - 1, Math.max(0, index)));
    setPicked(null);
    setSubmitted(false);
    setCheckCorrect(false);
  }

  function markComplete() {
    if (completed) return;
    setCompleted(true);
    const next = { ...record.current, atlasCompletedAt: record.current.atlasCompletedAt || Date.now() };
    record.current = next;
    idbPut("progress", next).catch(() => {});
  }

  const current = lesson.steps[step];
  const Scene = SCENES[lesson.scene];
  const nextLesson = lessons.find((l) => l.order === lesson.order + 1);
  const last = step === total - 1;
  const paragraphs = current.body.split(/\n\s*\n/).filter(Boolean);

  return (
    <div className="atlas-lesson">
      <div className="atlas-stage">
        <div className="atlas-stage-top">
          <span className="badge accent">FIG. {lesson.concept}</span>
          <span className="badge">{SCENE_LABELS[lesson.scene] || lesson.scene}</span>
          <span className="badge">STEP {step + 1} / {total}</span>
          <span className="qcount">约 {lesson.minutes} 分钟</span>
        </div>

        {Scene ? (
          <Scene focus={current.focus} stepIndex={step} copy={lesson.sceneCopy} config={lesson.sceneConfig} />
        ) : (
          <div className="empty">这个 scene 还没有注册：{lesson.scene}</div>
        )}

        <div className="atlas-controls">
          <button type="button" className="btn" onClick={() => go(step - 1)} disabled={step === 0}>
            ← 上一步
          </button>
          <div className="atlas-dots" role="tablist" aria-label="课程步骤">
            {lesson.steps.map((s, i) => (
              <button
                type="button"
                key={s.focus}
                role="tab"
                className={`atlas-dot ${i === step ? "active" : ""} ${i < step ? "done" : ""}`}
                aria-selected={i === step}
                aria-current={i === step ? "step" : undefined}
                aria-label={`第 ${i + 1} 步：${s.title}`}
                onClick={() => go(i)}
              >
                {i + 1}
              </button>
            ))}
          </div>
          <button type="button" className="btn primary" onClick={() => go(step + 1)} disabled={last}>
            下一步 →
          </button>
        </div>
      </div>

      <div className="atlas-narrative" aria-live="polite">
        <div className="atlas-eyebrow">
          {String(step + 1).padStart(2, "0")} / {String(total).padStart(2, "0")} · {current.focus}
        </div>
        <h2><MathText text={current.title} /></h2>
        {paragraphs.map((p, i) => (
          <p key={i}>
            <MathText text={p} />
          </p>
        ))}
        <div className="atlas-note">
          <span className="atlas-note-kicker">观察点</span>
          <p><MathText text={current.note} /></p>
        </div>

        {last && (
          <div className="atlas-check">
            <div className="atlas-check-head">
              <span className="eyebrow">Checkpoint</span>
              <h3>最后判断一次</h3>
            </div>
            <p className="atlas-check-prompt"><MathText text={lesson.check.prompt} /></p>
            {completed ? (
              <div className="atlas-success" role="status">
                <strong>✓ 本节已完成</strong>
                <p><MathText text={lesson.check.explanation} /></p>
              </div>
            ) : (
              <>
                <div className="atlas-options">
                  {lesson.check.options.map((opt, i) => {
                    const selected = picked === i;
                    const isAnswer = i === lesson.check.answer;
                    const cls = [
                      "atlas-option",
                      selected ? "selected" : "",
                      submitted && isAnswer ? "correct" : "",
                      submitted && selected && !isAnswer ? "wrong" : "",
                    ].filter(Boolean).join(" ");
                    return (
                      <button
                        type="button"
                        key={i}
                        className={cls}
                        aria-pressed={selected}
                        disabled={submitted}
                        onClick={() => setPicked(i)}
                      >
                        <span className="atlas-option-key">{String.fromCharCode(65 + i)}</span>
                        <MathText text={opt} />
                      </button>
                    );
                  })}
                </div>
                {submitted && !checkCorrect && (
                  <div className="atlas-feedback bad" role="status">
                    <strong>✗ 还不对</strong>
                    <p><MathText text={lesson.check.explanation} /></p>
                  </div>
                )}
                <div className="atlas-check-actions">
                  {submitted ? (
                    <button type="button" className="btn" onClick={() => { setPicked(null); setSubmitted(false); }}>
                      再试一次
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn primary"
                      disabled={picked === null}
                      onClick={() => {
                        if (picked === null) return;
                        setSubmitted(true);
                        const ok = picked === lesson.check.answer;
                        setCheckCorrect(ok);
                        if (ok) markComplete();
                      }}
                    >
                      提交判断
                    </button>
                  )}
                </div>
              </>
            )}
            {completed && (
              <div className="atlas-actions">
                {nextLesson ? (
                  <a className="btn primary" href={withBase(nextLesson.route)}>下一课：{nextLesson.title} →</a>
                ) : (
                  <a className="btn primary" href={withBase("/atlas/")}>回图解课堂</a>
                )}
                <a className="btn" href={withBase(lesson.sourceRoute || "/")}>对照原文</a>
                <a className="btn ghost" href={withBase("/practice/")}>去练习场</a>
              </div>
            )}
          </div>
        )}

        {!last && (
          <div className="atlas-actions">
            <a className="btn ghost" href={withBase(lesson.sourceRoute || "/")}>先读原文</a>
            <a className="btn ghost" href={withBase("/atlas/")}>回图解课堂</a>
          </div>
        )}
      </div>
    </div>
  );
}
