# 图解课堂（Teaching Atlas）

> 这是把 `teaching-atlas` skill 用在「从线性代数到大模型」上的试点：先分析全部知识点，再把教学 UI 往 **Paper（Well-Kept Secrets 气质）** 方向整体调整，当前上线 **22 节**可逐步推进的图版课、**15 类**可复用场景，覆盖全部 15 个模块。
> 全量适切性盘点与“哪些适合但未做 / 哪些不建议硬做”见 `suitability-audit.md`。
> 源文件只在这里维护：`atlas/lessons.yaml` 与 `atlas/scenes.json`；`web/src/data/atlas.json`、`knowledge-map.json` 是同步生成物，不入库。

## 1. 为什么选 Paper 风格

课程是「从几何直觉一路讲到大模型」的连续叙事，不是协议浏览/字节检查器，所以主风格选 **Paper**，而不是 Blueprint：

- 暖纸底、墨线、绿主交互、锈橙信号；标签/数字用等宽，中文正文保持可读 sans；
- 课程树 + 图版舞台 + 讲解三栏（窄屏单列）；图版带纸面点阵与硬偏移阴影；
- 场景采用「单位圆 / 投影 / 椭圆 / 注意力表 / 显存预算」这类纸面示意图，而不是通用卡片。

对齐结果（按 `references/reference-styles.md` 的 8 项自查）：

| # | 维度 | 本次落地 |
|---|---|---|
| 1 | 版式 | 原有课程树侧栏 + 图解课「舞台 / 讲解」两栏；`/atlas/` 有课程卡片与知识图谱 |
| 2 | 字体 | 标签/编号等宽，中文正文 15–16px，标题保留编辑感 |
| 3 | 色彩 | 浅色暖纸 + 深色 Midnight 两套 token，绿=主路径，锈橙=变化/信号 |
| 4 | 场景质感 | 点阵纸面、墨线、硬偏移阴影；15 类场景（向量、变换、注意力、优化、分布、显存、决策、浮点、张量、空间、线性映射、行列式、特征值、GEMM、量化） |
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
- 7 类母题都已有多套可复用场景（vectors / transform / attention / optimization / distribution / memory / decision / precision / tensor / space / linear-map / determinant / eigen / compute / quant）；**22 个知识点**已经写成图解课，**全部 15 个模块**至少覆盖 1 节，剩余 **81 个**知识点仍以原文 + 随堂测为主。
- “数值与硬件”类已有浮点误差、GEMM、量化 3 节；稀疏矩阵、条件数、迭代法等仍可在后续扩成图解课，不要以为有了场景族就自动适合做图解课。

分类是启发式（例如标题含「量化」归到数值、含「评测」归到评测），不是人工逐条定稿；新增内容后应抽查分类。

## 3. 当前图解课

| # | 课 | 来源概念 | 场景 |
|---|---|---|---|
| 1 | 标量到张量：按轴读形状 | 0.3 | `tensor` |
| 2 | 点积：一个数里的长度与方向 | 1.3 | `vectors` |
| 3 | 余弦相似度：只比方向 | 1.5 | `vectors`（sceneCopy） |
| 4 | 基与维数：最少的坐标轴 | 2.4 | `space` |
| 5 | 矩阵乘向量：列组合、行点积与空间变换 | 3.2 | `linear-map` |
| 6 | 最小二乘：无解时找最近的投影 | 4.4 | `optimization`（sceneCopy） |
| 7 | 行列式：体积缩放因子与定向 | 5.1 | `determinant` |
| 8 | 特征值与特征向量：不转向的方向 | 6.1 | `eigen` |
| 9 | SVD 的几何：旋转—拉伸—旋转 | 7.1 | `transform` |
| 10 | 梯度下降：学习率与牛顿步 | 8.7 | `optimization` |
| 11 | PCA：找方差最大的方向 | 9.3 | `distribution` |
| 12 | 白化：去相关与尺度归一 | 9.4 | `distribution`（mode: whitening） |
| 13 | 浮点数：舍入与误差 | 10.1 | `precision` |
| 14 | GEMM：GPU 为什么偏爱大矩阵乘 | 10.3 | `compute` |
| 15 | Attention：先打分，再软查表 | 11.3 | `attention` |
| 16 | KV Cache：把历史存下来 | 11.7 | `memory` |
| 17 | 量化：用整数刻度近似浮点 | 11.9 | `quant` |
| 18 | einsum：把形状写成下标公式 | 12.1 | `tensor`（sceneCopy） |
| 19 | 推理的数学：吞吐、延迟与显存 | 13.1 | `memory`（sceneCopy） |
| 20 | 选型与部署：把账单算清 | 13.5 | `decision`（sceneCopy） |
| 21 | 评测的数学：分数不是全部 | 14.1 | `decision`（sceneCopy） |
| 22 | 读表与选型：把榜单变成决策 | 14.7 | `decision`（sceneCopy） |

重点：**一个场景服务多节课**。`vectors` 同时服务 1.3 与 1.5，`distribution` 同时服务 9.3 与 9.4，`memory` 同时服务 11.7 与 13.1，`decision` 同时服务 13.5 / 14.1 / 14.7。不同课通过 `sceneCopy` 覆盖场景里的 callout 文案，通过 `sceneConfig` 切换场景模式（例如白化模式），而不是每课复制一个场景组件。

## 4. 数据契约

- `atlas/scenes.json`：每个场景声明的有序 focus 列表（当前 15 个场景）。
- `atlas/lessons.yaml`：每课的 `scene`、`source`（必须是真实 Markdown 且与 `concept` 匹配）、6 个 `steps`、检查题、封面图；可选 `sceneCopy`（覆盖 callout 文案）与 `sceneConfig`（如 `{mode: whitening}`）。
- 同步校验会拦住：未知 scene、focus 数量/顺序不符、source 不存在或与 concept 不一致、检查题选项/答案非法、cover 图缺失、`sceneCopy` 的 key 不属于该 scene 的 focus、文案不是两个非空字符串、`sceneConfig` 不是对象。
- 场景组件在 `web/src/components/atlas/scenes/`，课程交互在 `web/src/components/atlas/AtlasLesson.tsx`，页面在 `web/src/pages/atlas/`。
- 进度沿用 IndexedDB `progress` store（keyPath `route`，route 为 `/atlas/<id>/`），新增可选字段 `atlasStep`、`atlasCompletedAt`；不影响原有阅读进度统计。
- e2e 会检查 103 个知识点图谱、22 节图解课、检查题、进度持久化、新场景切换与移动端布局。

## 5. 后续

1. 继续把剩余 81 个适合图解的知识点扩成课（例如 10.5 稀疏矩阵、13.2/13.7 量化格式、11.4 多头 attention、6.6 幂迭代）。
2. 给已有场景加模式而非复制场景（例如 compute 的 GEMM/算子融合、quant 的 per-block 变体）。
3. 与参考站并排截图复核版式、字号、对比度与移动端。
4. 视需要把图解课进度显示到 `/progress/`，但不混入答题正确率/每日题数。
