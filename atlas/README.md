# 图解课堂（Teaching Atlas）

> 这是把 `teaching-atlas` skill 用在「从线性代数到大模型」上的试点：先分析全部知识点，再把教学 UI 往 **Paper（Well-Kept Secrets 气质）** 方向整体调整，当前上线 **61 节**可逐步推进的图版课、**30 类**可复用场景，覆盖全部 15 个模块。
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
| 4 | 场景质感 | 点阵纸面、墨线、硬偏移阴影；30 类场景（向量/变换/注意力/优化/分布/显存/决策/浮点/张量/空间/线性映射/行列式/特征值/GEMM/量化，以及本轮新增的范数、投影、方程组、迭代、约束、马尔可夫、矩阵乘法、RoPE、MoE、采样、反向传播、状态、长上下文、推理管线、调度） |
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
- 7 类母题共有 30 类可复用场景；**61 个知识点**已经写成图解课，**全部 15 个模块**至少覆盖 1 节；剩余 **42 个**知识点中，19 个低优先候选 + 23 个不建议硬做（见 `suitability-audit.md`）。
- “数值与硬件”类已有浮点误差、GEMM、量化、条件数、迭代法 5 节；剩余如 10.5 稀疏矩阵仍属于低优先候选。

分类是启发式（例如标题含「量化」归到数值、含「评测」归到评测），不是人工逐条定稿；新增内容后应抽查分类。

## 3. 当前图解课

| # | 课 | 来源概念 | 场景 |
|---|---|---|---|
| 1 | 标量到张量：按轴读形状 | 0.3 | `tensor` |
| 2 | 点积：一个数里的长度与方向 | 1.3 | `vectors` |
| 3 | 范数与距离：同一误差三种大小 | 1.4 | `norm`（sceneCopy） |
| 4 | 余弦相似度：只比方向 | 1.5 | `vectors`（sceneCopy） |
| 5 | 正交投影：最近点与垂直残差 | 1.6 | `projection`（sceneCopy） |
| 6 | 线性无关：没有冗余的方向 | 2.3 | `space`（sceneCopy） |
| 7 | 基与维数：最少的坐标轴 | 2.4 | `space` |
| 8 | 坐标与基变换：换尺子不换向量 | 2.5 | `space`（sceneCopy） |
| 9 | 秩：矩阵真正撑起多少维 | 2.6 | `space`（sceneCopy） |
| 10 | Gram–Schmidt：减投影得正交基 | 2.7 | `projection`（sceneCopy） |
| 11 | 矩阵乘向量：列组合、行点积与空间变换 | 3.2 | `linear-map` |
| 12 | 矩阵乘法：四种视角一笔账 | 3.3 | `matmul`（sceneCopy） |
| 13 | 逆矩阵：撤销键与条件数 | 3.4 | `linear-map`（sceneCopy） |
| 14 | 高斯消元：把求解录成 LU | 3.5 | `systems`（sceneCopy） |
| 15 | 线性方程组的几何：约束的交点 | 4.1 | `systems`（sceneCopy） |
| 16 | 解的存在性与通解：特解加零空间 | 4.2 | `systems`（sceneCopy） |
| 17 | 最小二乘：无解时找最近的投影 | 4.4 | `optimization`（sceneCopy） |
| 18 | 条件数：误差被放大多少倍 | 4.6 | `optimization`（sceneCopy） |
| 19 | 行列式：体积缩放因子与定向 | 5.1 | `determinant` |
| 20 | Jacobian 行列式：局部面积汇率 | 5.4 | `determinant`（sceneCopy） |
| 21 | 特征值与特征向量：不转向的方向 | 6.1 | `eigen` |
| 22 | 对角化：换一双顺着特征方向的眼睛 | 6.3 | `eigen`（sceneCopy） |
| 23 | 对称矩阵与谱定理：一定能正交对角化 | 6.4 | `eigen`（sceneCopy） |
| 24 | 二次型与正定：碗、槽还是马鞍 | 6.5 | `eigen`（sceneCopy） |
| 25 | 幂迭代与 PageRank：让主方向自己浮现 | 6.6 | `iteration`（sceneCopy） |
| 26 | SVD 的几何：旋转—拉伸—旋转 | 7.1 | `transform` |
| 27 | 低秩近似：只留前 k 层条纹 | 7.3 | `transform`（sceneCopy） |
| 28 | 方向导数与梯度下降：沿最陡方向迈小步 | 8.2 | `optimization`（sceneCopy） |
| 29 | Hessian 与二阶近似：碗、帽与马鞍 | 8.4 | `optimization`（sceneCopy） |
| 30 | 梯度下降：学习率与牛顿步 | 8.7 | `optimization` |
| 31 | 拉格朗日乘子：约束上的最优点 | 8.8 | `constraint`（sceneCopy） |
| 32 | 多元高斯：协方差画出椭圆 | 9.2 | `distribution`（sceneCopy）（mode: gaussian） |
| 33 | PCA：找方差最大的方向 | 9.3 | `distribution` |
| 34 | 白化：去相关与尺度归一 | 9.4 | `distribution`（sceneCopy）（mode: whitening） |
| 35 | 马尔可夫链：反复左乘到稳态 | 9.5 | `markov`（sceneCopy） |
| 36 | 浮点数：舍入与误差 | 10.1 | `precision` |
| 37 | 矩阵范数与条件数：映射与误差的放大尺 | 10.2 | `optimization`（sceneCopy） |
| 38 | GEMM：GPU 为什么偏爱大矩阵乘 | 10.3 | `compute` |
| 39 | 迭代法与共轭梯度：不消元也能解 | 10.4 | `iteration`（sceneCopy） |
| 40 | Attention：先打分，再软查表 | 11.3 | `attention` |
| 41 | softmax 与多头：把分数变成注意力预算 | 11.4 | `attention`（sceneCopy） |
| 42 | RoPE：用旋转把相对位置写进点积 | 11.5 | `rope` |
| 43 | LayerNorm 与 RMSNorm：把每个 token 摆正 | 11.6 | `norm`（sceneCopy） |
| 44 | KV Cache：把历史存下来 | 11.7 | `memory` |
| 45 | LoRA：冻结基座，只学低秩更新 | 11.8 | `transform`（sceneCopy） |
| 46 | 量化：用整数刻度近似浮点 | 11.9 | `quant` |
| 47 | MoE：路由器只叫醒少数专家 | 11.10 | `moe` |
| 48 | logits 与采样：把分数变成一次掷骰子 | 11.11 | `sampling` |
| 49 | 反向传播与稳定性：穿过一串 Jacobian | 11.12 | `backprop` |
| 50 | Mamba：把历史压进一个固定状态 | 11.14 | `state` |
| 51 | RWKV 与线性注意力：把 softmax 换成可累加状态 | 11.15 | `state`（sceneCopy） |
| 52 | 长上下文外推：让没见过的位置仍可分辨 | 11.17 | `context` |
| 53 | einsum：把形状写成下标公式 | 12.1 | `tensor`（sceneCopy） |
| 54 | 推理的数学：吞吐、延迟与显存 | 13.1 | `memory`（sceneCopy） |
| 55 | 引擎解剖：从请求到 token 的流水线 | 13.3 | `pipeline` |
| 56 | 调度与并发：在 KV 预算里交换吞吐与延迟 | 13.4 | `scheduling` |
| 57 | 选型与部署：把账单算清 | 13.5 | `decision`（sceneCopy） |
| 58 | 块与超级块量化：同一 4.5 bpw，尺子不同 | 13.7 | `quant`（sceneCopy） |
| 59 | 码本与三值：极低比特换的是误差来源 | 13.8 | `quant`（sceneCopy） |
| 60 | 评测的数学：分数不是全部 | 14.1 | `decision`（sceneCopy） |
| 61 | 读表与选型：把榜单变成决策 | 14.7 | `decision`（sceneCopy） |

重点：**一个场景服务多节课**。`vectors` 同时服务 1.3 与 1.5，`distribution` 同时服务 9.2 / 9.3 / 9.4，`optimization` 同时服务 4.4 / 4.6 / 8.2 / 8.4 / 8.7 / 10.2，`memory` 同时服务 11.7 与 13.1，`systems` 同时服务 3.5 / 4.1 / 4.2，`state` 同时服务 11.14 与 11.15，`quant` 同时服务 11.9 / 13.7 / 13.8。不同课通过 `sceneCopy` 覆盖场景里的 callout 文案，通过 `sceneConfig` 切换场景模式（例如白化模式），而不是每课复制一个场景组件。

## 4. 数据契约

- `atlas/scenes.json`：每个场景声明的有序 focus 列表（当前 30 个场景）。
- `atlas/lessons.yaml`：每课的 `scene`、`source`（必须是真实 Markdown 且与 `concept` 匹配）、6 个 `steps`、检查题、封面图；可选 `sceneCopy`（覆盖 callout 文案）与 `sceneConfig`（如 `{mode: whitening}`）。
- 同步校验会拦住：未知 scene、focus 数量/顺序不符、source 不存在或与 concept 不一致、检查题选项/答案非法、cover 图缺失、`sceneCopy` 的 key 不属于该 scene 的 focus、文案不是两个非空字符串、`sceneConfig` 不是对象。
- 场景组件在 `web/src/components/atlas/scenes/`，课程交互在 `web/src/components/atlas/AtlasLesson.tsx`，页面在 `web/src/pages/atlas/`。
- 进度沿用 IndexedDB `progress` store（keyPath `route`，route 为 `/atlas/<id>/`），新增可选字段 `atlasStep`、`atlasCompletedAt`；不影响原有阅读进度统计。
- e2e 会检查 103 个知识点图谱、61 节图解课、检查题、进度持久化、新场景切换与移动端布局。

## 5. 后续

1. 剩余 42 个知识点：19 个低优先候选（见 `suitability-audit.md`）按教学价值再挑；23 个不建议硬做，保持原文/表格/静态图。
2. 新增场景优先“加模式而不是复制组件”；每扩一批先验证 1 节，再批量写。
3. 与参考站并排截图复核版式、字号、对比度与移动端。
4. 视需要把图解课进度显示到 `/progress/`，但不混入答题正确率/每日题数。
