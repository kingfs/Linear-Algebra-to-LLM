# 图解课堂（Teaching Atlas）

> 这是把 `teaching-atlas` skill 用在「从线性代数到大模型」上的试点：先分析全部知识点，再把教学 UI 往 **Paper（Well-Kept Secrets 气质）** 方向整体调整，并新增 3 节可逐步推进的图版课。
> 源文件只在这里维护：`atlas/lessons.yaml` 与 `atlas/scenes.json`；`web/src/data/atlas.json`、`knowledge-map.json` 是同步生成物，不入库。

## 1. 为什么选 Paper 风格

课程是「从几何直觉一路讲到大模型」的连续叙事，不是协议浏览/字节检查器，所以主风格选 **Paper**，而不是 Blueprint：

- 暖纸底、墨线、绿主交互、锈橙信号；标签/数字用等宽，中文正文保持可读 sans；
- 课程树 + 图版舞台 + 讲解三栏（窄屏单列）；图版带纸面点阵与硬偏移阴影；
- 场景采用「单位圆 / 投影 / 椭圆 / 注意力表」这类纸面示意图，而不是通用卡片。

对齐结果（按 `references/reference-styles.md` 的 8 项自查）：

| # | 维度 | 本次落地 |
|---|---|---|
| 1 | 版式 | 原有课程树侧栏 + 图解课「舞台 / 讲解」两栏；`/atlas/` 有课程卡片与知识图谱 |
| 2 | 字体 | 标签/编号等宽，中文正文 15–16px，标题保留编辑感 |
| 3 | 色彩 | 浅色暖纸 + 深色 Midnight 两套 token，绿=主路径，锈橙=变化/信号 |
| 4 | 场景质感 | 点阵纸面、墨线、硬偏移阴影；向量投影、SVD 变换、Attention 三类场景 |
| 5 | 步进变化 | 每课 6 个 focus；每步至少 3 类变化（对象/路径、高亮、callout、面板） |
| 6 | 动效 | 淡入/状态切换约 320ms；`prefers-reduced-motion` 下全部关闭，静态仍可读 |
| 7 | 交互 | 深链、`←/→`、圆点、上一/下一步、检查题错可重试、完成幂等；进度写回现有 IndexedDB `progress` |
| 8 | 工程与可访问性 | 无后端/无外部请求；场景 `role=img` + `<title>`；键盘可用；移动端无横向溢出 |

> 仍需人工复核：多主题下的实际对比度、场景文字重叠情况与参考站并排截图。本次已跑构建、链接/渲染检查与 Playwright 冒烟。

## 2. 全部知识点分析

`web/scripts/sync-content.mjs` 在同步阶段读取 103 篇概念文档、66 张图、452 道题，按「模块基础母题 + 标题关键词覆盖」给每个知识点打标签，输出 `web/src/data/knowledge-map.json`（生成物，不入库）。`/atlas/` 页展示这张知识图谱。

统计（同步时自动计算）：

- **103 个知识点**，都有题库（452 题）；**14 个**知识点挂有首图。
- 视觉母题分布：
  - 空间与几何 18
  - 矩阵与变换 23
  - 求解与优化 19
  - 概率与数据 6
  - 数值与硬件 6
  - 模型与系统链路 23
  - 评测与决策 8
- **64 个**知识点能映射到本次已有场景（vectors / transform / attention）；其余 39 个映射到规划场景（optimization / distribution / memory / decision），只是规划，尚未实现。
- 目前有 **3 节**试点图解课（占 3/103），剩余 100 个知识点仍以原文 + 随堂测为主。这是有意的 L0/L1 节奏：先验证体验，再扩量。

分类是启发式（例如标题含「量化」归到数值、含「评测」归到评测），不是人工逐条定稿；新增内容后应抽查分类。

## 3. 试点课与数据契约

| 课 | 来源概念 | 场景 | 6 个 focus |
|---|---|---|---|
| 点积：一个数里的长度与方向 | 1.3 点积 | `vectors` | pair → shadow → sign → scale → cosine → attention |
| SVD 的几何：旋转—拉伸—旋转 | 7.1 SVD | `transform` | circle → rotate → stretch → ellipse → rank1 → lora |
| Attention：先打分，再软查表 | 11.3 Attention QKV | `attention` | tokens → qkv → scores → weighted → heads → cache |

- `atlas/scenes.json`：每个场景声明的有序 focus 列表。
- `atlas/lessons.yaml`：每课的 `scene`、`source`（必须是真实 Markdown 且与 `concept` 匹配）、6 个 `steps`、检查题与封面图。
- 同步校验会拦住：未知 scene、focus 数量/顺序不符、source 不存在或与 concept 不一致、检查题选项/答案非法、cover 图缺失。
- 场景组件在 `web/src/components/atlas/scenes/`，课程交互在 `web/src/components/atlas/AtlasLesson.tsx`，页面在 `web/src/pages/atlas/`。
- 进度沿用 IndexedDB `progress` store（keyPath `route`，route 为 `/atlas/<id>/`），新增可选字段 `atlasStep`、`atlasCompletedAt`；不影响原有阅读进度统计。

## 4. 后续

1. 补齐另外 4 类场景（优化轨迹、分布/数据、显存/数值、评测决策），再扩到各模块的核心概念。
2. 每次只把「真的有逐步变化」的概念写成图解课；其余保持原文 + 随堂测。
3. 与参考站并排截图复核版式、字号、对比度与移动端。
4. 视需要把图解课进度显示到 `/progress/`，但不混入答题正确率/每日题数。
