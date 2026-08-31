#!/usr/bin/env python36
# -*- coding: utf-8 -*-
"""
Created on July, 2018

@author: Tangrizzly
"""

import networkx as nx
import numpy as np


def build_graph(train_data):
    graph = nx.DiGraph()
    for seq in train_data:
        for i in range(len(seq) - 1):
            if graph.get_edge_data(seq[i], seq[i + 1]) is None:
                weight = 1
            else:
                weight = graph.get_edge_data(seq[i], seq[i + 1])['weight'] + 1
            graph.add_edge(seq[i], seq[i + 1], weight=weight)
    for node in graph.nodes:
        sum = 0
        for j, i in graph.in_edges(node):
            sum += graph.get_edge_data(j, i)['weight']
        if sum != 0:
            for j, i in graph.in_edges(i):
                graph.add_edge(j, i, weight=graph.get_edge_data(j, i)['weight'] / sum)
    return graph

#数据掩码操作
#返回补齐后的输入序列、相应mask矩阵、会话最大长度
def data_masks(all_usr_pois, item_tail):
    us_lens = [len(upois) for upois in all_usr_pois]
    len_max = max(us_lens)
    us_pois = [upois + item_tail * (len_max - le) for upois, le in zip(all_usr_pois, us_lens)]
    us_msks = [[1] * le + [0] * (len_max - le) for le in us_lens]
    return us_pois, us_msks, len_max


def split_validation(train_set, valid_portion):
    train_set_x, train_set_y = train_set
    n_samples = len(train_set_x)
    sidx = np.arange(n_samples, dtype='int32')
    np.random.shuffle(sidx)
    n_train = int(np.round(n_samples * (1. - valid_portion)))
    valid_set_x = [train_set_x[s] for s in sidx[n_train:]]
    valid_set_y = [train_set_y[s] for s in sidx[n_train:]]
    train_set_x = [train_set_x[s] for s in sidx[:n_train]]
    train_set_y = [train_set_y[s] for s in sidx[:n_train]]

    return (train_set_x, train_set_y), (valid_set_x, valid_set_y)

#将session整理成为统一的数据格式
class Data():
    def __init__(self, data, shuffle=False, graph=None):
        inputs = data[0]
        inputs, mask, len_max = data_masks(inputs, [0])
        #原本的inputs为普通的python列表，通过asarray变为numpy数组；方便后面打乱数据，按照batch下标取数据
        self.inputs = np.asarray(inputs)
        self.mask = np.asarray(mask)
        #每一条会话填充后的统一长度，看横向长度
        self.len_max = len_max
        self.targets = np.asarray(data[1])
        #计算inputs的外层列表长度，得到数据集的训练样本个数；看纵向长度
        self.length = len(inputs)
        #决定后面生成batch时是否打乱数据；训练时打乱顺序喂给模型，更稳定。而测试时不更新参数，打不打乱结果理论上差不多，但保持固定顺序方便复现和检查。
        self.shuffle = shuffle
        self.graph = graph
        
    #不直接返回数据，而是返回每个batch对应的样本下标
    def generate_batch(self, batch_size):
        #随机打乱顺序，按照新顺序重新调整inputs、mask、targets
        if self.shuffle:
            #如果self.length=3，那么np.arange(self.length)得到array([0, 1, 2])，当前有 3 条样本，它们的下标分别是 0、1、2。
            #shuffled_arg = [0, 1, 2]
            shuffled_arg = np.arange(self.length)
            #随机打乱shuffled_arg，并按照打乱后的顺序得到新的inputs、mask、targets
            np.random.shuffle(shuffled_arg)
            self.inputs = self.inputs[shuffled_arg]
            self.mask = self.mask[shuffled_arg]
            self.targets = self.targets[shuffled_arg]
        #计算batch数量
        n_batch = int(self.length / batch_size)
        if self.length % batch_size != 0:
            n_batch += 1    
        #生成每一个batch的下标；根据 batch_size 把样本编号分成若干批
        slices = np.split(np.arange(n_batch * batch_size), n_batch)
        #最后一个batch可能没有那么多样本，编号多了，所以要修正
        slices[-1] = slices[-1][:(self.length - batch_size * (n_batch - 1))]
        return slices

#把同一个batch内的会话转成 SR-GNN 需要的“会话图输入”
    def get_slice(self, i):
        #下面的数据类型都是经过上面Data类转换后的array类型，这里的i是一个batch下标数组，不是单个数字
        #根据当前 batch 的样本下标 i，取出当前 batch 的输入序列、mask 和 target。
        inputs, mask, targets = self.inputs[i], self.mask[i], self.targets[i]
        """
        items是当前 batch 中每条会话去重后的物品 id 列表，并且会补齐到 batch 内最大节点数。
        n_node保存的是每条session的唯一节点数量，不是节点编码。
        A是一个列表，里面保存当前 batch 中每条 session 图自己的邻接矩阵。
        alias_inputs：原始session序列中每个位置，对应到去重后图节点列表items/node中的位置索引。
        """
        items, n_node, A, alias_inputs = [], [], [], []
        for u_input in inputs:
            n_node.append(len(np.unique(u_input)))
        max_n_node = np.max(n_node)
        
        for u_input in inputs:
            node = np.unique(u_input)
            #同一个batch内的会话图中节点大小要保持一致，为了让 items 和 A 能组成统一形状的张量，便于组成整齐的矩阵送入模型
            items.append(node.tolist() + (max_n_node - len(node)) * [0])
            u_A = np.zeros((max_n_node, max_n_node))
            #短会话被paddding后，在构建邻接矩阵时0也会有对应的行和列吗，但是不会被连边
            #根据相邻点击生成边，构造邻接矩阵A
            for i in np.arange(len(u_input) - 1):
                #当发现下一个位置是 0 时，说明真实 session 已经结束，停止构造边。
                if u_input[i + 1] == 0:
                    break
                """
                邻接矩阵不是用物品id当作下标，而是去重后的节点列表 node 中的位置下标。
                （1）这里的node == u_input[i]返回结果是True/False，判断node里面哪个位置等于当前物品。例如array([True, False, False])；
                （2）而np.where(node == u_input[i])会返回满足条件的位置下标。这里只有第0个位置满足，会用tuple 的形式返回，结果为(array([0]),)；
                 (3)第一个 [0]是取出满足条件的位置下标数组。
                （4）第二个 [0]是取出具体的位置数字。
                """
                u = np.where(node == u_input[i])[0][0]
                v = np.where(node == u_input[i + 1])[0][0]
                u_A[u][v] = 1
                
            #入边和出边邻接矩阵
            #这里的 0 表示沿着第 0 维求和，也就是按列求和。
            u_sum_in = np.sum(u_A, 0)
            #把0改成1，为了避免除以0，不会凭空产生边；归一化u_A_in = u_A / u_sum_in
            u_sum_in[np.where(u_sum_in == 0)] = 1
            u_A_in = np.divide(u_A, u_sum_in)
            #这里的 1 表示沿着第 1 维求和，也就是按行求和
            u_sum_out = np.sum(u_A, 1)
            u_sum_out[np.where(u_sum_out == 0)] = 1
            #用转置后的矩阵归一化
            u_A_out = np.divide(u_A.transpose(), u_sum_out)
            #入度矩阵与出度矩阵进行拼接。由于默认是按第 0 维拼接，也就是上下拼接，所以拼接之后再转置。就会变为公式里左边是入度矩阵，右边是出度矩阵。
            u_A = np.concatenate([u_A_in, u_A_out]).transpose()
            A.append(u_A)
            
            #记录原始 session 序列里的每个物品，在去重节点列表 node 里的位置。alias_inputs就是一个映射表
            alias_inputs.append([np.where(node == i)[0][0] for i in u_input])
        #把当前 batch 处理好的五样东西返回给模型前向计算
        return alias_inputs, A, items, mask, targets
        
        
