# -*- coding: utf-8 -*-
"""PLM5ACE 数据集 v2 公共加载与聚类工具。"""
import csv, os, collections

WS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(WS)
BASE = os.path.join(ROOT, 'data', 'raw_sources')

def read_body(fn):
    lines = open(os.path.join(BASE, fn), encoding='utf-8-sig', errors='ignore').read().splitlines()
    return [l.strip().upper() for l in lines if l.strip() and not l.startswith('>')]

def load_candidates():
    return list(csv.DictReader(open(os.path.join(ROOT, 'data', 'new_pos_candidates.tsv'), encoding='utf-8'), delimiter='\t'))

def load_final():
    """返回 (pos_list, neg_list, new_rows, conflicts)
    pos_list: 541 条最终正样本序列（含旧 488 + 新 53）
    neg_list: 620 条最终负样本（626 - 6 条冲突）
    new_rows: 53 条新增阳性候选（含 SY/YP 从旧负样本改判）
    conflicts: 6 条旧负样本中应剔除并判阳的序列
    """
    old_pos = read_body('正样本_pos.txt')
    old_neg = read_body('负样本_neg.txt')
    oldp, oldn = set(old_pos), set(old_neg)
    cand = load_candidates()
    new_rows = []
    for r in cand:
        s = r['seq'].upper()
        if s in oldp:
            continue
        if 'HYP' in s:   # 含非标准残基 Hyp，暂不纳入 20 种标准氨基酸建模集
            continue
        new_rows.append(r)
    newp = [r['seq'].upper() for r in new_rows]
    conflicts = (oldp & oldn) | (set(newp) & oldn)
    pos = sorted(set(old_pos) | set(newp))
    neg = sorted(set(old_neg) - conflicts)
    return pos, neg, new_rows, conflicts

class DSU:
    def __init__(self, n):
        self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra

def substring_clusters(seqs):
    """按“整条序列互为子串”（长度>=2）建立连通分量，返回 [list_of_seqs,...]"""
    n = len(seqs)
    d = DSU(n)
    for i in range(n):
        a = seqs[i]
        if len(a) < 2:
            continue
        for j in range(i + 1, n):
            b = seqs[j]
            if len(b) < 2:
                continue
            if a in b or b in a:
                d.union(i, j)
    groups = collections.defaultdict(list)
    for i, s in enumerate(seqs):
        groups[d.find(i)].append(s)
    return list(groups.values())
