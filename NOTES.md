# Teaching Notes

- 用户希望用中文、细致、分阶段学习 SR-GNN 代码。
- 用户代码基础较薄弱，适合用极小例子手推变量变化，例如 `[1, 2, 3, 2]`、`[2, 3, 0, 0]`。
- 用户喜欢先建立“骨架”，再进入关键函数逐行拆解。
- 当前已完成：`main.py` 总入口、pickle 数据结构、`Data.__init__()`、padding、mask、`np.asarray`、shuffle、`generate_batch()`。
- 当前正在学习：`Data.get_slice()` 中的会话图构建，尤其是 `items`、`n_node`、`A`、`alias_inputs`、入边/出边邻接矩阵。
- 教学时要持续连接到用户研究目标：会话推荐中的会话意图建模。
- 后续 HTML 课程应沿用阶段 5 修订后的设计：标题克制、开头先列代码文件/行号/内容、删除不重要装饰信息，正文对代码新手更细致。
- 2026-07-22 用户反馈 HTML 课程比对话讲解不够详细。后续课程应采用“外观克制、内容细致”的标准：关键代码逐行拆解、用小例子代入、列变量对照表、讲清 PyTorch 基础机制和易混点。
- 2026-07-24 创建阶段 6 HTML 课程：GNNCell 门控传播。用户明确要求制作 HTML 课程时才创建/修改课程文件；否则默认在对话中讲解。
- 2026-07-26 创建阶段 7 HTML 课程：alias_inputs 与 seq_hidden。重点是从 GNN 的图节点顺序恢复原始 session 点击顺序。
- 2026-07-26 创建阶段 8 HTML 课程：compute_scores() 会话表示。重点是 ht 局部表示、attention 全局表示 a、hybrid/nonhybrid，以及 scores 与 targets - 1 的对应关系。
- 2026-07-27 创建阶段 9 HTML 课程：打分、损失和评估。重点是 scores 列与原始物品 id 的映射、targets - 1、CrossEntropyLoss、反向传播、topk(20)、Hit@20 和 MRR@20。
- 2026-07-28 创建阶段 10 HTML 课程：训练入口与实验控制。补齐 main.py 参数、验证集划分、n_node、模型初始化、最佳结果记录、early stopping、学习率调度与未启用的 build_graph。
- 2026-07-28 创建阶段 11 HTML 课程：preprocess.py 数据预处理。覆盖日志聚合、过滤、时间切分、训练集物品重编号、测试未知物品过滤、前缀样本展开与 pickle 输出。
- 2026-07-28 创建 TensorFlow 版实现对照附录，明确其与 PyTorch 主线的边界及关键变量映射。
