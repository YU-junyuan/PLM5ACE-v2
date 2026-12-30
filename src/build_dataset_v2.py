# -*- coding: utf-8 -*-
"""构建 PLM5ACE 数据集 v2：合并 2025-2026 新增阳性、裁决冲突、按子串聚类分组并 8:2 重划分。"""
import os, sys, csv, json, random, collections, statistics, shutil
sys.stdout.reconfigure(encoding='utf-8')
import dsv2_common as d
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

WS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(WS)
DATA = os.path.join(ROOT, 'data')
OUT = os.environ.get('PLM5ACE_OUT', DATA)
os.makedirs(OUT, exist_ok=True)

pos, neg, new_rows, conflicts = d.load_final()
oldp = set(d.read_body('正样本_pos.txt'))
old_du = set(d.read_body('旧数据正样本数据合集.txt'))
old_supp = set(d.read_body('正样本补充数据.txt'))
oldneg = set(d.read_body('负样本_neg.txt'))
pmap = json.load(open(os.path.join(DATA, 'raw_sources', 'pmcid_to_pmid.json'), encoding='utf-8'))

# ---------- 新增阳性元数据（53 条） ----------
new_meta = {}
for r in new_rows:
    pmc = r.get('pmcid', '').strip()
    pmid = r.get('pmid', '').strip()
    if pmc and pmc in pmap:
        pmid = pmap[pmc].get('pmid', pmid)
        if not r.get('doi'):
            r['doi'] = pmap[pmc].get('doi', '')
    r['pmid'] = pmid
    new_meta[r['seq'].upper()] = r

# ---------- 聚类（组内整条序列子串关系，最短长度 >=3） ----------
def clusters_min3(seqs):
    n = len(seqs); ds = d.DSU(n)
    for i in range(n):
        a = seqs[i]
        if len(a) < 3: continue
        for j in range(i + 1, n):
            b = seqs[j]
            if len(b) < 3: continue
            if a in b or b in a: ds.union(i, j)
    g = collections.defaultdict(list)
    for i, s in enumerate(seqs): g[ds.find(i)].append(s)
    return list(g.values())

def assign_clusters(clusters, frac=0.8, seed=42):
    """随机 80/20 分簇，再用单例簇修复到精确目标规模。"""
    rng = random.Random(seed)
    clusters = list(clusters)
    rng.shuffle(clusters)
    n = sum(len(c) for c in clusters)
    tgt_te = n - round(n * frac)
    test = [c for c in clusters if rng.random() < (1 - frac)]
    train = [c for c in clusters if c not in test]
    # repair
    def total(x): return sum(len(c) for c in x)
    guard = 0
    while total(test) != tgt_te and guard < 10000:
        guard += 1
        diff = tgt_te - total(test)
        if diff > 0:
            # move from train to test: prefer singleton, else size <= diff
            cands = [c for c in train if len(c) == 1] or [c for c in train if len(c) <= diff]
            if not cands: break
            c = rng.choice(cands); train.remove(c); test.append(c)
        else:
            cands = [c for c in test if len(c) == 1] or [c for c in test if len(c) <= -diff]
            if not cands: break
            c = rng.choice(cands); test.remove(c); train.append(c)
    return train, test

split_info = {}
for cls, seqs in (('pos', pos), ('neg', neg)):
    cs = clusters_min3(seqs)
    tr, te = assign_clusters(cs, 0.8, 42)
    cid = 0
    seq2cluster, seq2split = {}, {}
    prefix = 'P' if cls == 'pos' else 'N'
    for group, sp in ((tr, 'train'), (te, 'test')):
        for c in sorted(group, key=lambda x: (-len(x), x)):
            cid += 1
            cname = f'{prefix}{cid:03d}'
            for s in c:
                seq2cluster[s] = (cname, len(c))
                seq2split[s] = sp
    split_info[cls] = dict(seq2cluster=seq2cluster, seq2split=seq2split, nclusters=len(cs),
                           ntrain=len(tr), ntest=len(te), ntrain_seq=sum(map(len, tr)), ntest_seq=sum(map(len, te)))

# ---------- 组装总表 ----------
rows = []
for s in pos:
    if s in old_du: grp, src = '旧正样本', 'Du 2024 基准数据集（394 条）'
    elif s in old_supp: grp, src = '旧正样本', 'Li 2025 综述补充（94 条，已并入旧 488）'
    else:
        r = new_meta[s]; grp = '新增阳性'
        src = r.get('source', '')
    cname, csz = split_info['pos']['seq2cluster'][s]
    rows.append(dict(sequence=s, length=len(s), label=1, source_group=grp, source=src,
                     ic50_uM=(float(new_meta[s]['ic50_uM']) if s in new_meta else ''),
                     ic50_text=(new_meta[s]['ic50_text'] if s in new_meta else ''),
                     pmid=(new_meta[s].get('pmid', '') if s in new_meta else ''),
                     pmcid=(new_meta[s].get('pmcid', '') if s in new_meta else ''),
                     doi=(new_meta[s].get('doi', '') if s in new_meta else ''),
                     year=(new_meta[s].get('year', '') if s in new_meta else ''),
                     journal=(new_meta[s].get('journal', '') if s in new_meta else ''),
                     note=(new_meta[s].get('note', '') if s in new_meta else ''),
                     split=split_info['pos']['seq2split'][s], cluster=cname, cluster_size=csz))
for s in neg:
    cname, csz = split_info['neg']['seq2cluster'][s]
    rows.append(dict(sequence=s, length=len(s), label=0, source_group='旧负样本', source='Du 2024 基准数据集（626 条，剔除 6 条冲突后保留 620）',
                     ic50_uM='', ic50_text='', pmid='', pmcid='', doi='', year='', journal='', note='',
                     split=split_info['neg']['seq2split'][s], cluster=cname, cluster_size=csz))
rows.sort(key=lambda r: (r['label'] == 0, r['split'] == 'test', r['sequence']))
print('total rows', len(rows), 'pos', sum(1 for r in rows if r['label'] == 1), 'neg', sum(1 for r in rows if r['label'] == 0))
for cls in ('pos', 'neg'):
    si = split_info[cls]
    print(cls, 'clusters', si['nclusters'], 'train', si['ntrain_seq'], 'test', si['ntest_seq'],
          'train_clusters', si['ntrain'], 'test_clusters', si['ntest'])
print('new pos in train:', sum(1 for r in rows if r['source_group'] == '新增阳性' and r['split'] == 'train'),
      'test:', sum(1 for r in rows if r['source_group'] == '新增阳性' and r['split'] == 'test'))

# ---------- 校验 ----------
def contains_pairs(listA, listB, minlen=3):
    out = []
    for a in listA:
        if len(a) < minlen: continue
        for b in listB:
            if len(b) < minlen: continue
            if a in b or b in a: out.append((a, b))
    return out

pos_tr = [r['sequence'] for r in rows if r['label'] == 1 and r['split'] == 'train']
pos_te = [r['sequence'] for r in rows if r['label'] == 1 and r['split'] == 'test']
neg_tr = [r['sequence'] for r in rows if r['label'] == 0 and r['split'] == 'train']
neg_te = [r['sequence'] for r in rows if r['label'] == 0 and r['split'] == 'test']
checks = {
    'pos_train': len(pos_tr), 'pos_test': len(pos_te), 'neg_train': len(neg_tr), 'neg_test': len(neg_te),
    'overlap_pos_neg': len(set(pos_tr + pos_te) & set(neg_tr + neg_te)),
    'exact_dup_across_sets': len((set(pos_tr) & set(pos_te)) | (set(neg_tr) & set(neg_te))),
    'substring_leak_pos': len(contains_pairs(pos_tr, pos_te, 3)),
    'substring_leak_neg': len(contains_pairs(neg_tr, neg_te, 3)),
    'substring_leak_pos_neg_other': len(contains_pairs(pos_tr, neg_te, 3)) + len(contains_pairs(neg_tr, pos_te, 3)),
}
# 任意共享 3-mer 的跨集序列对（不只是整条包含）
def kmer(s, k=3): return {s[i:i+k] for i in range(len(s)-k+1)} if len(s) >= k else set()
def shared_kmer_pairs(A, B, k=3):
    bm = [(b, kmer(b, k)) for b in B if len(b) >= k]
    cnt = 0; pairs = []
    for a in A:
        ka = kmer(a, k)
        if not ka: continue
        for b, kb in bm:
            if ka & kb:
                cnt += 1
                if len(pairs) < 5: pairs.append((a, b, sorted(ka & kb)[0]))
    return cnt, pairs
for key, A, B in (('pos', pos_tr, pos_te), ('neg', neg_tr, neg_te)):
    c, ex = shared_kmer_pairs(A, B, 3); checks['shared_3mer_pairs_' + key] = c
    print('shared 3mer pairs', key, c, ex)
print('checks', json.dumps(checks, ensure_ascii=False))
print('mean length train pos', statistics.mean(map(len, pos_tr)), 'test pos', statistics.mean(map(len, pos_te)))
print('mean length train neg', statistics.mean(map(len, neg_tr)), 'test neg', statistics.mean(map(len, neg_te)))

# ---------- 冲突与待定 ----------
conflict_rows = [
    ('AHEPVK', '旧正样本 ∩ 旧负样本', '判为阳性，从负样本剔除', '香菇状侧耳 Pleurotus cystidiosus 来源 ACE 抑制肽（PMID 24215325）；旧正样本已收录'),
    ('GPSMR', '旧正样本 ∩ 旧负样本', '判为阳性，从负样本剔除', 'Pleurotus cystidiosus 来源 ACE 抑制肽（PMID 24215325）；旧正样本已收录'),
    ('LNVPGEIVE', '旧正样本 ∩ 旧负样本', '判为阳性，从负样本剔除', '奶酪/发酵乳肽组学中报道的已知 ACE 抑制序列；旧正样本已收录，作为正样本保留'),
    ('SLPQ', '旧正样本 ∩ 旧负样本', '判为阳性，从负样本剔除', '山羊乳蛋白源 ACE 抑制肽 SLPQ，体内降压有效（PMID 39517176 / PMC11545510）'),
    ('SY', '旧负样本；2026 新实测阳性', '判为阳性，从负样本剔除并加入新阳性', 'PMC13704619 Foods 2026 二肽模块实测 IC50 = 11.70 ± 1.75 μM'),
    ('YP', '旧负样本；2026 新实测阳性', '判为阳性，从负样本剔除并加入新阳性', 'PMC13704619 Foods 2026 二肽模块实测 IC50 = 16.24 ± 0.98 μM'),
]
pending_rows = []
for r in d.load_candidates():
    if 'HYP' in r['seq'].upper():
        pending_rows.append(r)

# ---------- 写出 CSV / FASTA / JSON ----------
csv_path = os.path.join(OUT, 'PLM5ACE_dataset_v2_split.csv')
with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# 同步导出 4 个建模划分 CSV（与 data/ 下已有文件同口径、同列顺序）
pos_cols = ['sequence', 'label', 'split', 'cluster', 'source_group', 'ic50_uM', 'ic50_text', 'pmid', 'doi']
neg_cols = ['sequence', 'label', 'split', 'cluster']
for fname, lab, sp, cols, enc in [
        ('pos_train.csv', 1, 'train', pos_cols, 'utf-8'),
        ('pos_test.csv', 1, 'test', pos_cols, 'utf-8'),
        ('neg_train.csv', 0, 'train', neg_cols, 'utf-8-sig'),
        ('neg_test.csv', 0, 'test', neg_cols, 'utf-8-sig')]:
    sub = sorted([r for r in rows if r['label'] == lab and r['split'] == sp], key=lambda r: r['sequence'])
    with open(os.path.join(OUT, fname), 'w', newline='', encoding=enc) as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader(); w.writerows(sub)

def write_fasta(path, seqs, prefix):
    with open(path, 'w', encoding='utf-8') as f:
        for i, s in enumerate(seqs, 1):
            f.write(f'>{prefix}_{i} | length={len(s)}\n{s}\n')
for name, seqs, pre in [('pos_train.fasta', pos_tr, 'Positive_train'), ('pos_test.fasta', pos_te, 'Positive_test'),
                        ('neg_train.fasta', neg_tr, 'Negative_train'), ('neg_test.fasta', neg_te, 'Negative_test'),
                        ('pos_all.fasta', sorted(pos), 'Positive'), ('neg_all.fasta', sorted(neg), 'Negative')]:
    write_fasta(os.path.join(OUT, name), seqs, pre)
json.dump({'checks': checks, 'counts': {'pos': len(pos), 'neg': len(neg), 'new_pos': len(new_rows)},
           'split': {'pos_train': len(pos_tr), 'pos_test': len(pos_te), 'neg_train': len(neg_tr), 'neg_test': len(neg_te)}},
          open(os.path.join(OUT, 'split_validation.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

# ---------- Excel ----------
wb = Workbook()
thin = Side(style='thin', color='D0D7DE')
border = Border(left=thin, right=thin, top=thin, bottom=thin)
hdr_fill = PatternFill('solid', fgColor='1F4E78')
hdr_font = Font(color='FFFFFF', bold=True, size=11)
title_font = Font(bold=True, size=14, color='1F4E78')
wrap = Alignment(wrap_text=True, vertical='top')
center = Alignment(horizontal='center', vertical='center', wrap_text=True)

def style_table(ws, nheader=1, widths=None):
    for c in ws[1]:
        c.fill = hdr_fill; c.font = hdr_font; c.alignment = center; c.border = border
    ws.freeze_panes = 'A2'
    ws.auto_filter.ref = ws.dimensions
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.border = border
            c.alignment = wrap
    if widths:
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w

# 01 说明
ws = wb.active; ws.title = '01 说明'
lines = [
    ('PLM5ACE 数据集 v2（2025-2026 阳性增补 + 重划分）', title_font),
    ('', None),
    ('一、规模', Font(bold=True, size=12)),
    ('阳性样本：541 条 = 旧正样本 488（Du 2024 的 394 + Li 2025 综述补充 94，补充 94 已含在 488 内）+ 本次新增 53 条（均来自 2025-2026 新文献，逐篇核读 IC50 ≤ 50 μM）', None),
    ('阴性样本：620 条 = 旧负样本 626 条 - 6 条冲突（原有 4 条 + 新发现 2 条 SY/YP）', None),
    ('合计：1161 条；旧版总计 1114 条（488+626）。', None),
    ('', None),
    ('二、纳入/裁决规则', Font(bold=True, size=12)),
    ('1. 阳性阈值：沿用 Du 2024 口径，IC50 ≤ 50 μM；>50 μM 仅记录不入正集，也不混入负样本。', None),
    ('2. 新增阳性均来自 2025-2026 年实验测定的单肽 IC50（设计/合成肽在备注中标注）；综述转引的旧值不计入新增。', None),
    ('3. 正负冲突：凡有实验证据（文献 IC50 或体内降压）的序列一律判阳性，并从负样本剔除，避免同一序列双标签。', None),
    ('4. 含羟脯氨酸 Hyp 的 2 条肽（Hyp-GAR、GA-Hyp-GAR）暂不进入 20 种标准氨基酸建模集，单列在“07_待定_Hyp”。', None),
    ('5. 标题/表格不一致：PMC12841349 正文出现 APWRL，但表格为 APWLR，以表格为准并备注。', None),
    ('', None),
    ('三、重划分协议', Font(bold=True, size=12)),
    ('1. 去冗余分组：同类内若一条序列是另一条的子串（最短长度 ≥3 aa），合并为同一簇；二肽各自成簇。', None),
    ('2. 按簇整体分配，8:2 分层：阳性 433/108，阴性 496/124；固定随机种子 seed=42。', None),
    ('3. 校验：训练/测试无精确重复；训练/测试之间整条序列互为子串（≥3 aa）的泄漏对为 0。', None),
    ('4. 新增 53 条阳性按簇随机分布到训练/测试（见 05_划分结果）。', None),
    ('', None),
    ('四、文件清单（PLM5ACE_数据集v2 文件夹）', Font(bold=True, size=12)),
    ('PLM5ACE_dataset_v2_split.csv：总表（含 split / cluster / 文献来源）', None),
    ('pos_train.fasta / pos_test.fasta / neg_train.fasta / neg_test.fasta：模型输入', None),
    ('pos_all.fasta / neg_all.fasta：全量正/负样本', None),
    ('PLM5ACE_数据集_v2.xlsx：本工作簿', None),
    ('split_validation.json：划分校验指标', None),
]
for i, (txt, font) in enumerate(lines, 1):
    c = ws.cell(row=i, column=1, value=txt)
    if font: c.font = font
    c.alignment = Alignment(wrap_text=True, vertical='top')
ws.column_dimensions['A'].width = 130

# helper for table sheets
def add_sheet(name, headers, data, widths):
    ws = wb.create_sheet(name)
    ws.append(headers)
    for row in data: ws.append(row)
    style_table(ws, widths=widths)
    return ws

# 02 阳性样本
pos_rows = [r for r in rows if r['label'] == 1]
headers = ['序列', '长度', '来源组', '来源/食品', 'IC50 (μM)', 'IC50 原文', 'PMID', 'PMCID', 'DOI', '年份', '期刊', '划分', '簇ID', '簇大小', '备注']
data = [[r['sequence'], r['length'], r['source_group'], r['source'], r['ic50_uM'], r['ic50_text'], r['pmid'], r['pmcid'], r['doi'], r['year'], r['journal'], r['split'], r['cluster'], r['cluster_size'], r['note']] for r in pos_rows]
add_sheet('02 阳性样本', headers, data, [22, 6, 10, 28, 10, 18, 11, 14, 26, 7, 22, 8, 8, 8, 40])

# 03 阴性样本
neg_rows = [r for r in rows if r['label'] == 0]
data = [[r['sequence'], r['length'], r['split'], r['cluster'], r['cluster_size'], r['source']] for r in neg_rows]
add_sheet('03 阴性样本', ['序列', '长度', '划分', '簇ID', '簇大小', '来源/说明'], data, [22, 6, 8, 8, 8, 55])

# 04 新增阳性53
new_rows_out = [r for r in rows if r['source_group'] == '新增阳性']
data = [[r['sequence'], r['length'], r['source'], r['ic50_uM'], r['ic50_text'], r['pmid'], r['pmcid'], r['doi'], r['year'], r['journal'], r['split'], r['note']] for r in new_rows_out]
add_sheet('04 新增阳性53', ['序列', '长度', '来源/食品', 'IC50 (μM)', 'IC50 原文', 'PMID', 'PMCID', 'DOI', '年份', '期刊', '划分', '备注'], data, [22, 6, 30, 10, 18, 11, 14, 26, 7, 22, 8, 50])

# 05 划分结果
data = [[r['sequence'], r['label'], '正' if r['label'] == 1 else '负', r['split'], r['cluster'], r['cluster_size'], r['source_group']] for r in rows]
add_sheet('05 划分结果', ['序列', '标签(1正/0负)', '类别', '划分', '簇ID', '簇大小', '来源组'], data, [22, 12, 6, 8, 8, 8, 12])

# 06 冲突裁决
add_sheet('06 冲突裁决', ['序列', '冲突情况', '裁决', '依据'], [list(x) for x in conflict_rows], [20, 26, 30, 80])

# 07 待定 Hyp
data = [[r['seq'], r['ic50_uM'], r['ic50_text'], r.get('pmid', ''), r.get('doi', ''), r.get('year', ''), r.get('journal', ''), r.get('source', ''), r.get('note', '')] for r in pending_rows]
add_sheet('07 待定_Hyp', ['序列', 'IC50 (μM)', 'IC50 原文', 'PMID', 'DOI', '年份', '期刊', '来源', '备注'], data, [20, 10, 12, 11, 28, 7, 12, 28, 50])

# 08 排除与筛选记录
excl = [
    ('PMC12346769', 'Foods 2025', '金针菇', 'FAGGP 29.17, FHPGY 14.79, WADP 41.27 纳入；FDGY 91.55 排除', '部分纳入', 'FDGY IC50>50'),
    ('PMC13801772', 'Foods 2026', '浮萍', '7 条纳入：IYI 27.73, IRI 21.11, WKLPMF 13.40, FTSIVGNVFGFKALRA 44.48, ATNFVPGK 23.01, GIFF 17.54, TSI 34.17；其余 >50 排除（RAI 124.02, INI 172.78, TSIVGNVF 76.67, VEYI 1118, ARELGVPIVM 237.16, VTI 114.36, MTLGF 133.34, IAYKPT 162.52, IEPVA 86.95）', '部分纳入', ''),
    ('PMC12841349', 'Foods 2026', '芝麻蛋白', '17 条全部 ≤50 纳入；APWLR 正文另一处写作 APWRL，以表格为准', '纳入 17 条', ''),
    ('PMC12985553', 'Molecules 2026', '深海贻贝', 'LAAHFAR 6.01, YAAPYR 10.17, NGAGPYGRP 11.86, FTTFGK 41.15', '纳入 4 条', ''),
    ('PMC13164353', 'Foods 2026', '蜂王浆蛋白', 'IDFDF 16.9, DVNFR 42.5 纳入；SFHRL 242.6 排除；KNYPF/VEIPH 未测 IC50', '部分纳入', ''),
    ('PMC12273483', 'Curr Res Food Sci 2025', '核桃', 'VYLEQ 27.88 纳入；VLSPQ 104.75 排除', '部分纳入', ''),
    ('PMC12298423', 'Mar Drugs 2025', '水母毒液', 'IVGRPLANG 23.81, IGDEPRHQYL 5.68', '纳入 2 条', ''),
    ('PMC12538393', 'RSC Adv 2025', '3D-QSAR 设计三肽', 'LRN 0.129, DRY 0.112, VRY 0.078 μM（原文单位写 μmol）', '纳入 3 条', '设计/合成肽'),
    ('PMC13704619', 'Foods 2026', '二肽模块替换', 'SYPVK 12.83, EYPVK 14.82；二肽 EY 2.68, SY 11.70, KY 7.70, VY 16.12, LY 38.50, YP 16.24, PV 32.15, VK 23.68；KY/VY/LY/VK 旧正已有，SY/YP 原在旧负样本→改判阳性', '纳入新 6 条（2+4）', '设计肽/二肽；SY、YP 冲突改判'),
    ('PMC12596521', 'Ultrason Sonochem 2025', '大蒜副产物', 'HDCF 4.5', '纳入 1 条', ''),
    ('PMID 41134446', 'Plant Foods Hum Nutr 2025', '紫苏籽', 'TLVY 31, LLVY 44（摘要；Springer 503 未取全文）', '纳入 2 条', '摘要来源'),
    ('PMID 42313066', 'J Agric Food Chem 2026', '金枪鱼肉 DeepAngio', 'LLRP 3.44, LHWPR 17.67, RFLR 42.52（摘要）', '纳入 3 条', '摘要来源'),
    ('PMID 42584139', 'J Agric Food Chem 2026', '序列设计肽 YWLKP', '5.02±0.62 μg/mL，按 MW 615.33 换算约 8.16 μM（ACS 订阅全文）', '纳入 1 条', '设计肽'),
    ('中草药 2026,57(14):5428-5441', '中草药 2026', '珍珠贝废弃壳', 'SPAR 33.46±0.56；摘要称共 9 条合成、8 条新活性肽，仅 SPAR 给出序列', '纳入 1 条', '其余 8 条待全文'),
    ('PMID 40649326', 'Molecules 2025', '鲫鱼鱼鳔', 'Hyp-GAR 12.2, GA-Hyp-GAR 4.00；含非标准 Hyp', '待定', '见 07 表'),
    ('PMC13115288', 'Foods 2026', '延边牛血红蛋白', 'FHDYL 179.08, GFHLD 207.61, DLGHF 71.47, NFGYDL 54.95', '排除 >50', ''),
    ('PMC11820866', 'Molecules 2025', '猪肝/胎盘', 'FWG 470, MFLG 70, SDPPLVFVG 1160, FFNDA 830', '排除 >50', ''),
    ('PMC11807808', 'Front Nutr 2025', '西兰花', 'HLVNK 60, HLEVR 3190, LTEVR 17070, LEHGF 640, LLDGR 2810 μM', '排除 >50', ''),
    ('PMC12681514', '2025', '草鱼鱼鳔', 'FPSPFR 81.34, LWDPPEGAP 206.91；AINDPF 无活性', '排除 >50', ''),
    ('PMC11901700', 'Nutrients 2025', '甜杏仁', 'PMYGGGMV 121.16；其余 7 条未测出 IC50', '排除 >50', ''),
    ('PMC12005989', 'Front Nutr 2025', '杏仁/郁李仁', 'PVDFAGFY 105.61', '排除 >50', ''),
    ('PMC13763512', 'Foods 2026', '苦荞', 'VPIY ACE 140.85, IPLIGF 199.85（DPP-IV 活性更好）', '排除 >50', ''),
    ('PMC13512709', '2026', '甲鱼肉', 'YK-17 479.3；其余仅弱抑制', '排除 >50', ''),
    ('PMC12735907', '2026', '富硒牡蛎', 'SeMFRTSSK≈857, QASeMNEATGGK≈735 μM', '排除 >50', ''),
    ('PMC13567030', 'Molecules 2026', '山桐子', 'WNWD 3529 μM', '排除 >50', ''),
    ('PMC11988861', '2025', '鲍鱼', '14 条 IC50 0.05–0.54 mg/mL；FDRLF≈72, FDFRQF≈140 μM', '排除 >50', ''),
    ('PMC13099277', 'Food Sci Nutr 2026', '红米黄酒', 'YR 158.93±0.39', '排除 >50', ''),
    ('PMC13297009', 'Biomolecules 2026', '薏米', 'ENWAAL 210.57±11.11', '排除 >50', ''),
    ('PMC13217502', '2026', '蛋壳膜', 'SICR 106.5 μg/mL(≈218 μM), MTKW 55.23 μg/mL(≈103 μM), KMEF 5775, SHHF 1148, GHGY 1343 μg/mL', '排除 >50', ''),
    ('PMC12785803', 'Foods 2025', '蜂王浆蛋白', 'PYPDWSFAK 110, RPYPDWSF 204', '排除 >50', ''),
    ('PMC12703502', 'ACS Med Chem Lett 2025', '新型 ACE 抑制肽', 'MSFLEHFLELK 331.2, VWTNCYHLYPAH 88.63', '排除 >50', ''),
    ('PMC12356190', 'J Agric Food Chem 2025', '枸杞渣', 'GPFN 324.44±8.93', '排除 >50', ''),
    ('PMC13442743', 'J Sci Food Agric 2026', '骨骼肌肌动蛋白', 'LYA 0.52 mM(520 μM), LY 2.01 mM, YA 9.59 mM, DLYA 11.05 mM', '排除 >50', ''),
    ('PMC13165283', 'Nutrients 2026', '骆驼酪蛋白', 'MVPFLQPK 277.1, VPFLQPKVM 396.9, QKWKFL 486.9 μM', '排除 >50', ''),
    ('摘要', 'Mar Drugs 2026', '鲭鱼内脏', 'GPPVPGP 130.54, SPGPVGMP 220.53, GPMGPMGP 241.03', '排除 >50', ''),
    ('摘要', '2026', '红大眼鲷', '8aa 肽 0.163 mg/mL(≈190 μM)', '排除 >50', ''),
    ('PMC11857160', 'Mar Drugs 2025', '鱿鱼皮', '17 条仅虚拟筛选，未报道单肽 IC50', '无单肽 IC50', ''),
    ('PMC12109513', 'Biology 2025', '班巴拉豆', '仅 in silico 预测', '无单肽 IC50', ''),
    ('PMC12138630', 'ACS Omega 2025', '石莼 Ulva rigida', '仅预测/组分活性', '无单肽 IC50', ''),
    ('PMC11765387', 'Foods 2025', '番茄渣', '仅酶解物 IC50 1.46–2.05 mg/mL', '无单肽 IC50', ''),
    ('PMC12552469', 'NPJ Sci Food 2025', '橙汁', '未报道单肽 IC50', '无单肽 IC50', ''),
    ('PMC12765606', 'Prev Nutr Food Sci 2025', 'Lamtoro 芽', '仅酶解物', '无单肽 IC50', ''),
    ('PMC12399911', 'Prev Nutr Food Sci 2025', '豆豉', '酶解物 IC50 119.9/149.65 μg/mL，未给单肽 IC50', '无单肽 IC50', ''),
    ('PMC12691913', 'Foods 2025', '蚕蛹/蚕', '仅抗氧化 IC50', '无 ACE 单肽 IC50', ''),
    ('PMC13541559', 'Front Nutr 2026', '金枪鱼副产物', '仅膜分离组分', '无单肽 IC50', ''),
    ('PMC13858241', 'Foods 2026', 'Tetradesmus obliquus', '未测定单肽 IC50（作者列为后续工作）', '无单肽 IC50', ''),
    ('PMC12848775', 'Food Sci Nutr 2026', '羊皮', '仅引用文献片段 IC50', '无新单肽 IC50', ''),
    ('PMC12844674', 'Pharmaceuticals 2026', '银环蛇', '仅有细胞毒性 IC50', '无 ACE 单肽 IC50', ''),
]
add_sheet('08 排除与筛选记录', ['来源ID', '期刊/年份', '原料', '肽/结果', '结论', '备注'], [list(x) for x in excl], [22, 26, 20, 90, 16, 30])

# 09 泄漏校验
val_rows = [
    ('总样本数', len(rows), '正 541 + 负 620'),
    ('阳性 训练/测试', f'{len(pos_tr)} / {len(pos_te)}', '8:2 = 433 / 108'),
    ('阴性 训练/测试', f'{len(neg_tr)} / {len(neg_te)}', '8:2 = 496 / 124'),
    ('正负交集', checks['overlap_pos_neg'], '应为 0'),
    ('跨集精确重复', checks['exact_dup_across_sets'], '应为 0'),
    ('正样本跨集子串泄漏(≥3aa)', checks['substring_leak_pos'], '训练/测试整条序列互为子串的对数，应为 0'),
    ('负样本跨集子串泄漏(≥3aa)', checks['substring_leak_neg'], '应为 0'),
    ('正←→负 跨类子串泄漏(≥3aa)', checks['substring_leak_pos_neg_other'], '参考值'),
    ('正样本跨集共享任意 3-mer 对', checks['shared_3mer_pairs_pos'], '非整条包含，仅局部 motif 相同，参考'),
    ('负样本跨集共享任意 3-mer 对', checks['shared_3mer_pairs_neg'], '参考'),
    ('新增阳性 训练/测试', f'{sum(1 for r in rows if r["source_group"]=="新增阳性" and r["split"]=="train")} / {sum(1 for r in rows if r["source_group"]=="新增阳性" and r["split"]=="test")}', '53 条'),
]
add_sheet('09 泄漏校验', ['指标', '数值', '说明'], [list(x) for x in val_rows], [34, 18, 60])

xlsx_path = os.path.join(OUT, 'PLM5ACE_数据集_v2.xlsx')
wb.save(xlsx_path)
print('saved', xlsx_path, csv_path)
print('new pos by paper:')
for k, v in collections.Counter((r['pmcid'] or r['journal'] + ' ' + r['year']) for r in new_rows_out).items():
    print(' ', k, v)
