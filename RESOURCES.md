# Session Recommendation Code Learning Resources

## Knowledge

- [Paper: _Session-based Recommendation with Graph Neural Networks_ — Wu et al., AAAI 2019](https://ojs.aaai.org/index.php/AAAI/article/view/3804)
  SR-GNN 原论文。Use for: 对照会话图构建、入边/出边邻接矩阵、GNN 门控传播、local/global session representation、hybrid 表示、打分和损失。
- [PDF: _Session-based Recommendation with Graph Neural Networks_](https://ojs.aaai.org/index.php/AAAI/article/view/3804/3682)
  SR-GNN 官方论文 PDF。Use for: 查公式、模型结构图和实验指标定义。
- Local code: [`pytorch_code/main.py`](/Users/xiaoyong/Documents/Code/SR-GNN/pytorch_code/main.py)
  当前 SR-GNN PyTorch 入口。Use for: 学习参数、数据加载、模型创建、训练循环。
- Local code: [`pytorch_code/utils.py`](/Users/xiaoyong/Documents/Code/SR-GNN/pytorch_code/utils.py)
  当前 SR-GNN 数据处理与会话图构建。Use for: 学习 `Data`、padding、mask、batch、`get_slice()`、`items/A/alias_inputs`。
- Local code: [`pytorch_code/model.py`](/Users/xiaoyong/Documents/Code/SR-GNN/pytorch_code/model.py)
  当前 SR-GNN PyTorch 模型实现。Use for: 学习 embedding、GNNCell、session representation、scores、loss、Hit/MRR。

## Wisdom (Communities)

- [RecSys community](https://recsys.acm.org/)
  推荐系统学术社区。Use for: 了解推荐系统主流会议、方向和术语。
- [Papers With Code: Session-based Recommendation](https://paperswithcode.com/task/session-based-recommendation)
  论文与代码索引。Use for: 查找会话推荐基线、后续模型和公开代码。

## Gaps

- 还需要补充 MIA-SRec 的高可信论文入口、官方/主流代码仓库、以及与“会话意图”直接相关的后续模型资源。
- 还需要建立一份会话推荐术语表，用于统一解释 session、item、target、intent、local/global preference 等概念。
