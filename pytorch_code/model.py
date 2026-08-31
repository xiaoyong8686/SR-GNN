#!/usr/bin/env python36
# -*- coding: utf-8 -*-
"""
Created on July, 2018

@author: Tangrizzly
"""

import datetime
import math
import numpy as np
import torch
from torch import nn
from torch.nn import Module, Parameter
import torch.nn.functional as F


class GNN(Module):
    #定义需要哪些参数、参数的形状、传播次数以及入边/出边线性层
    def __init__(self, hidden_size, step=1):
        super(GNN, self).__init__()
        self.step = step
        self.hidden_size = hidden_size
        self.input_size = hidden_size * 2
        self.gate_size = 3 * hidden_size
        self.w_ih = Parameter(torch.Tensor(self.gate_size, self.input_size))
        self.w_hh = Parameter(torch.Tensor(self.gate_size, self.hidden_size))
        self.b_ih = Parameter(torch.Tensor(self.gate_size))
        self.b_hh = Parameter(torch.Tensor(self.gate_size))
        self.b_iah = Parameter(torch.Tensor(self.hidden_size))
        self.b_oah = Parameter(torch.Tensor(self.hidden_size))

        self.linear_edge_in = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.linear_edge_out = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.linear_edge_f = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
    
    #对应论文具体计算过程
    def GNNCell(self, A, hidden):
        #A[batch维, 节点维, 邻接信息维]，A[:, :, :A.shape[1]]表示前面两维全部都要，而邻接信息维取对应的入度信息和出度信息
        #matmul是 matrix multiplication，矩阵乘法。对应论文里面的公式（1）。hidden = 当前传播步开始前的节点表示。hidden.shape = [B, M, H]
        input_in = torch.matmul(A[:, :, :A.shape[1]], self.linear_edge_in(hidden)) + self.b_iah
        input_out = torch.matmul(A[:, :, A.shape[1]: 2 * A.shape[1]], self.linear_edge_out(hidden)) + self.b_oah
        #GNNCell 先分别得到入边消息和出边消息，再把它们拼成一个 2H 维向量，作为门控更新的输入
        inputs = torch.cat([input_in, input_out], 2)
        #gi是由图聚合消息 inputs 计算出来的三组门控预激活值；gh是由旧节点表示 hidden 计算出来的三组门控预激活值。
        #gi 提供 W_z a_i^t、W_r a_i^t、W_o a_i^t；gh 提供 U_z v_i^{t-1}、U_r v_i^{t-1}、U_o v_i^{t-1}
        gi = F.linear(inputs, self.w_ih, self.b_ih)
        gh = F.linear(hidden, self.w_hh, self.b_hh)
        i_r, i_i, i_n = gi.chunk(3, 2)
        h_r, h_i, h_n = gh.chunk(3, 2)
        #重置门resetgate，对应公式（3）
        resetgate = torch.sigmoid(i_r + h_r)
        #更新门updategate，对应公式（2）
        inputgate = torch.sigmoid(i_i + h_i)
        #候选隐藏状态
        newgate = torch.tanh(i_n + resetgate * h_n)
        #hy = inputgate * hidden + (1 - inputgate) * newgate
        hy = newgate + inputgate * (hidden - newgate)
        return hy
        
    #gnncell执行几次
    def forward(self, A, hidden):
        for i in range(self.step):
            hidden = self.GNNCell(A, hidden)
        return hidden


class SessionGraph(Module):
    def __init__(self, opt, n_node):
        super(SessionGraph, self).__init__()
        self.hidden_size = opt.hiddenSize
        self.n_node = n_node
        self.batch_size = opt.batchSize
        self.nonhybrid = opt.nonhybrid
        #创建一个可学习的 embedding 表。一共有 self.n_node 行；每一行是一个 self.hidden_size 维的向量。
        self.embedding = nn.Embedding(self.n_node, self.hidden_size)
        #创建gnn模块，参数准备好了，但是没有输入数据，也没有输出hidden；step是模型传播的次数
        self.gnn = GNN(self.hidden_size, step=opt.step)
        #权重矩阵被封装了，Linear(x) = x @ W.T + b
        #nn.Linear(输入特征数, 输出特征数)
        self.linear_one = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.linear_two = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.linear_three = nn.Linear(self.hidden_size, 1, bias=False)
        self.linear_transform = nn.Linear(self.hidden_size * 2, self.hidden_size, bias=True)
        #初始化定义损失函数为交叉熵函数
        self.loss_function = nn.CrossEntropyLoss()
        #使用adam优化器；self.parameters()为当前sessiongraph中所有可学习参数；后面参数为学习率和l2正则化强度
        self.optimizer = torch.optim.Adam(self.parameters(), lr=opt.lr, weight_decay=opt.l2)
        #学习率调度器，专门控制adam的学习率；默认参数为step_size = 3、gamma = 0.1，也就是每经过 3 次调度，学习率乘以 0.1。
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=opt.lr_dc_step, gamma=opt.lr_dc)
        #调用模型自己的初始化函数
        self.reset_parameters()

    def reset_parameters(self):
        #stdv不是标准差，而是standard value（尺度大小），表示参数初始化时随机取值范围的半边长度
        stdv = 1.0 / math.sqrt(self.hidden_size)
        #随机初始化Item embedding、GGNN参数、Attention参数，并且让参数服从均匀分布
        #现在不推荐.data.uniform_()写法，.data 会绕过 autograd。可能造成：计算图状态不一致。
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)
    
    def compute_scores(self, hidden, mask):
        #ht表示最后真实点击
        #mask.shape[0]求得mask第0个维度的大小，即行数或者batch size大小；
        #torch.sum(mask, 1) 表示：沿着第 1 个维度求和。这里就是按照序列长度维进行求和，后面再减1就是把真实长度变成最后真实点击的位置下标。
        #seq_hidden传给这里的hidden，通过高级索引为batch中的每条 session 取出最后一个真实点击物品的向量表示。ht.shape 是 [B, H]
        ht = hidden[torch.arange(mask.shape[0]).long(), torch.sum(mask, 1) - 1]  # batch_size x latent_size
        #view() 的作用是给 q1 补出一个“序列位置维度”，让它能和 q2 中每个位置的向量相加。
        q1 = self.linear_one(ht).view(ht.shape[0], 1, ht.shape[1])  # batch_size x 1 x latent_size
        q2 = self.linear_two(hidden)  # batch_size x seq_length x latent_size
        alpha = self.linear_three(torch.sigmoid(q1 + q2))
        #a为全局会话表示。
        #首先，mask.view(mask.shape[0], -1, 1)把mask的[B,L]变为[B, L, 1]，多出的最后一维是为了让一个 0 或 1 能同时作用于物品向量的所有 H 个数字；alpha * hidden * mask.view(mask.shape[0], -1, 1）是指每一个位置都会根据注意力分数和掩码进行乘积，最后torch.sum(xxx,1)就是按照“序列位置维度 L”求和得到最终会话表示。
        a = torch.sum(alpha * hidden * mask.view(mask.shape[0], -1, 1).float(), 1)
        if not self.nonhybrid:
            a = self.linear_transform(torch.cat([a, ht], 1))
        #由于embedding表中第0行表示padding物品，不是真实物品。所以[1：]表示从第一行开始取，得到最终真实物品嵌入向量表b
        b = self.embedding.weight[1:]  # (n_node - 1) x latent_size
      #transpose(dim0，dim1)表示交换两个维度；b.shape=[物品个数，嵌入向量维度]，b.transpose(1, 0）交换了行列的维度，就变为了[嵌入向量维度,物品个数]。便于后面打分时乘积计算
        scores = torch.matmul(a, b.transpose(1, 0))
        return scores

    def forward(self, inputs, A):
        hidden = self.embedding(inputs)
        #gnn根据邻接矩阵和初始embedding来更新节点嵌入向量表示
        hidden = self.gnn(A, hidden)
        return hidden


def trans_to_cuda(variable):
    if torch.cuda.is_available():
        return variable.cuda()
    else:
        return variable


def trans_to_cpu(variable):
    if torch.cuda.is_available():
        return variable.cpu()
    else:
        return variable


def forward(model, i, data):
    alias_inputs, A, items, mask, targets = data.get_slice(i)
    #转成 Tensor
    alias_inputs = trans_to_cuda(torch.Tensor(alias_inputs).long())
    items = trans_to_cuda(torch.Tensor(items).long())
    A = trans_to_cuda(torch.Tensor(A).float())
    mask = trans_to_cuda(torch.Tensor(mask).long())
    hidden = model(items, A)
    #定义一个get函数，给它第i条session的编号，返回第i条session按原始点击顺序排列后的节点表示
    #hidden的形状为[B,M,H],alias_inputs的形状为[B,L],L为原始session序列长度，包含 padding 后的长度。
    #那么hidden[i]为[M, H]，第i条session图里，每个节点的GNN表示。[alias_inputs[i]是从中取出第i条session的原始序列到图节点位置的映射。
    #图节点顺序”还原成“原始点击顺序”
    get = lambda i: hidden[i][alias_inputs[i]]
    #hidden 是图节点表示；seq_hidden 是原始点击序列每个位置的表示。后面要做会话表示，所以必须用 seq_hidden。
    #get[0]=hidden[0][alias_inputs[0]]
    #get(i) 的形状是 [L, H]，torch.stack的作用就是把多个形状完全相同的张量，沿着一个新的维度叠在一起。最终seq_hidden 的形状是 [B, L, H]。
    seq_hidden = torch.stack([get(i) for i in torch.arange(len(alias_inputs)).long()])
    return targets, model.compute_scores(seq_hidden, mask)


def train_test(model, train_data, test_data):
    #学习率调度器向前走一步
    model.scheduler.step()
    print('start training: ', datetime.datetime.now())
    model.train()
    total_loss = 0.0
    
    
    #generate_batch返回样本索引，索引表示每一个batch里面包含哪些样本
    #slices = [
    #[0,1,2],
    #[3,4,5],
    #[6,7]
    #]
    #for j,i in enumerate(slices): 表示遍历所有 batch，同时让 j 保存当前 batch 编号，让 i 保存当前 batch 的样本索引。在 SR-GNN 中，i 用于取训练数据，j 用于控制日志打印、训练进度显示等。
    
    
    slices = train_data.generate_batch(model.batch_size)
    for i, j in zip(slices, np.arange(len(slices))):
        #清空上一个batch的梯度
        model.optimizer.zero_grad()
        targets, scores = forward(model, i, train_data)
        targets = trans_to_cuda(torch.Tensor(targets).long())
        #交叉熵损失函数里面已经包含了softmax
        loss = model.loss_function(scores, targets - 1)
        #计算梯度
        loss.backward()
        #更新
        model.optimizer.step()
        total_loss += loss
        #打印当前batch，以及损失值
        if j % int(len(slices) / 5 + 1) == 0:
            print('[%d/%d] Loss: %.4f' % (j, len(slices), loss.item()))
    print('\tLoss:\t%.3f' % total_loss)

    print('start predicting: ', datetime.datetime.now())
    model.eval()
    hit, mrr = [], []
    slices = test_data.generate_batch(model.batch_size)
    for i in slices:
        targets, scores = forward(model, i, test_data)
        #tensor.top（k）返回（values，indices），values为最高的20个预测分数，indices为top（20）物品对应的编号位置
        sub_scores = scores.topk(20)[1]
        sub_scores = trans_to_cpu(sub_scores).detach().numpy()
        #zip的作用就是把每一个 session 的预测结果和真实标签绑定。
        for score, target, mask in zip(sub_scores, targets, test_data.mask):
            #这里的score是从sub_scores取得，不是推荐得分，而是top（20）物品对应的编号位置
            #np.isin()判断一个元素是否存在于另一个数组中，并返回true/false
            hit.append(np.isin(target - 1, score)) #hit = [True, False, True, ...]
        
          
          #(1)score == target - 1:[5, 0, 2, 8, 1] == 2 逐元素比较后返回[False, False, True, False, False]
         #（2）np.where([False, False, True, False, False])返回(array([2]),)，最外面是一个数组
         #（3）np.where(...)[0]为array([2]，np.where(...)[0][0]返回2
         #（4）len(np.where(score == target - 1)[0]) == 0，if判断为false，进入else语句判断计算具体的mrr
         #（5）mrr.append(1 / (np.where(score == target - 1)[0][0] + 1))这后面要加1是因为score列表位置是从0开始计数的，但是真实排名要从1开始计数
          
          
            if len(np.where(score == target - 1)[0]) == 0:
                mrr.append(0)
            else:
                mrr.append(1 / (np.where(score == target - 1)[0][0] + 1))
    hit = np.mean(hit) * 100
    mrr = np.mean(mrr) * 100
    return hit, mrr
    

    
