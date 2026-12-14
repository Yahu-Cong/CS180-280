"""Audit vertex scores, compare identical images, and export experiment report."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .dataset import SOURCES, digest, write_json
from .evaluate import auc
from .protocol_evaluate import evaluate_protocol, export_score_csv
from .vertex_faces import read_rows, sector_pixels


def paired_comparison(primary, vertices, iterations=1000):
    """Identical images for both methods; same caption draws for their delta."""
    baseline = {r['id']:r for r in primary}
    common = [r for r in vertices if r['score'] is not None and baseline[r['id']]['score'] is not None]
    groups = sorted({r['caption_group'] for r in vertices})
    group_index = {g:i for i,g in enumerate(groups)}
    sources = {}
    for source in SOURCES:
        rows = [r for r in common if r['source']==source]
        sources[source] = {
            'groups':np.array([group_index[r['caption_group']] for r in rows],dtype=int),
            'vertex':np.array([r['score'] for r in rows]),
            'edge':np.array([baseline[r['id']]['score'] for r in rows]),
        }
    def calc(counts, key):
        real = sources['real']
        real_scores=np.repeat(real[key],counts[real['groups']])
        return {s:auc(real_scores,np.repeat(sources[s][key],counts[sources[s]['groups']])) for s in SOURCES[1:]}
    points = {key:calc(np.ones(len(groups),dtype=int),key) for key in ['edge','vertex']}
    bootstrap={key:{s:[] for s in [*SOURCES[1:],'pooled']} for key in ['edge','vertex','delta']}
    rng=np.random.default_rng(180)
    for _ in range(iterations):
        counts=np.bincount(rng.integers(0,len(groups),len(groups)),minlength=len(groups))
        edge,vertex=calc(counts,'edge'),calc(counts,'vertex')
        for source in SOURCES[1:]:
            if edge[source] is not None and vertex[source] is not None:
                bootstrap['edge'][source].append(edge[source])
                bootstrap['vertex'][source].append(vertex[source])
                bootstrap['delta'][source].append(vertex[source]-edge[source])
        if all(edge[s] is not None and vertex[s] is not None for s in SOURCES[1:]):
            e,v=np.mean(list(edge.values())),np.mean(list(vertex.values()))
            bootstrap['edge']['pooled'].append(float(e))
            bootstrap['vertex']['pooled'].append(float(v))
            bootstrap['delta']['pooled'].append(float(v-e))
    result={'images':len(common),'real_images':len(sources['real']['edge']),
            'source_counts':{s:len(sources[s]['edge']) for s in SOURCES},
            'bootstrap_iterations':iterations,'seed':180,'unit':'caption group',
            'comparison':'both methods restricted to identical scored image IDs',
            'per_generator':{}}
    for source in [*SOURCES[1:],'pooled']:
        item={}
        if source=='pooled':
            e=float(np.mean(list(points['edge'].values())))
            v=float(np.mean(list(points['vertex'].values())))
        else:
            e,v=points['edge'][source],points['vertex'][source]
        for key,value in [('edge',e),('vertex',v),('delta',v-e if e is not None and v is not None else None)]:
            samples=bootstrap[key][source]
            item[key]={'auroc' if key!='delta' else 'difference':value,
                       'ci95':np.quantile(samples,[.025,.975]).tolist() if samples else None,
                       'valid_bootstrap_resamples':len(samples)}
        if source=='pooled':result['pooled']=item
        else:result['per_generator'][source]=item
    return result


def audit(primary, output, radius):
    report={}
    selection=json.loads((output/'selection.json').read_text())
    assert selection['protocol_sha256']==digest(output/'protocol.json')
    for split in ['train','val','test']:
        folder=output/split/f'radius_{radius}'
        rows=read_rows(folder/'scores.jsonl')
        originals={r['id']:r for r in read_rows(primary/split/'manifest.jsonl')}
        candidates={r['id']:r['vertices'] for r in read_rows(output/split/'candidates.jsonl')}
        provenance=json.loads((output/split/'candidate_provenance.json').read_text())
        complete=json.loads((folder/'complete.json').read_text())
        assert provenance['junction']==selection['selected_junction']
        expected_protocol = (selection['selected_protocol_sha256'] if split=='val'
                             else selection['protocol_sha256'])
        assert provenance['protocol_sha256']==expected_protocol
        assert digest(output/split/'candidates.jsonl')==provenance['candidates_sha256']==complete['candidates_sha256']
        assert digest(primary/split/'manifest.jsonl')==provenance['manifest_sha256']==complete['source_manifest_sha256']
        assert digest(folder/'scores.jsonl')==complete['scores_sha256']
        assert len(rows)==len(originals) and len({r['id'] for r in rows})==len(rows)
        assert set(candidates)==set(originals)
        for row in rows:
            original=originals[row['id']]
            for key in ['split','source','caption_group','instance','image_sha256','path']:
                assert row[key]==original[key],(row['id'],key)
            scores=[v['score'] for v in row['vertices'] if v['status']=='ok']
            assert [v['annotation'] for v in row['vertices']]==candidates[row['id']]
            assert len(scores)==row['accepted_vertices']
            assert len(row['vertices'])==row['candidate_count']
            if scores:
                assert row['status']=='ok' and np.isclose(row['score'],np.median(scores))
                for v in row['vertices']:
                    if v['status']=='ok':
                        assert np.isclose(v['score'],np.linalg.norm(np.array(v['projected_vertex'])-v['annotation']['vertex'])/np.hypot(256,256))
            else:assert row['score'] is None
        report[split]={'images':len(rows),'scored':sum(r['score'] is not None for r in rows),
                       'scores_sha256':digest(folder/'scores.jsonl'),
                       'manifest_sha256':digest(primary/split/'manifest.jsonl')}
    report['all_checks_passed']=True
    report['code_sha256']={f:digest(Path(__file__).parent/f) for f in
                           ['vertex_faces.py','report_vertex_faces.py','geometry.py','protocol_evaluate.py']}
    write_json(output/'validation.json',report)
    return report


def overlays(rows, root, output, radius):
    # Seeded selection among scored candidates only for diagnostic illustration.
    # It cannot estimate semantic precision or overall coverage.
    scored=sorted([r for r in rows if r['score'] is not None],key=lambda r:r['id'])
    indices=np.random.default_rng(180).choice(len(scored),min(12,len(scored)),replace=False)
    selected=[scored[i] for i in indices]
    write_json(output/'review_ids.json',{'ids':[r['id'] for r in selected],
               'sampling':'seed 180, uniform over scored test images; first accepted vertex',
               'not_used_for_selection':True})
    folder=output/'review_overlays';folder.mkdir(exist_ok=True)
    tiles=[]
    colors=[(30,180,255),(255,170,40),(200,70,240)]
    for row in selected:
        image=Image.open(root/row['path']).convert('RGB')
        result=next(v for v in row['vertices'] if v['status']=='ok')
        pixels=np.asarray(image).copy()
        for uv,color in zip(sector_pixels(result['annotation'],(256,256),radius),colors):
            pixels[uv[:,1],uv[:,0]]=(.55*pixels[uv[:,1],uv[:,0]]+.45*np.array(color)).astype('uint8')
        panel=Image.fromarray(pixels);draw=ImageDraw.Draw(panel)
        for ray in result['annotation']['rays']:
            draw.line([tuple(p) for p in ray],fill='lime',width=1)
        x,y=result['annotation']['vertex'];px,py=result['projected_vertex']
        draw.ellipse((x-4,y-4,x+4,y+4),outline='lime',width=2)
        draw.line([(x,y),(px,py)],fill='red',width=2)
        draw.ellipse((px-4,py-4,px+4,py+4),outline='red',width=2)
        tile=Image.new('RGB',(256,294),'white');tile.paste(panel)
        label=ImageDraw.Draw(tile)
        label.text((3,258),f"{row['source']} {row['id']}",fill='black')
        label.text((3,274),f"first vertex: {result['distance_px']:.2f} px",fill='black')
        tile.save(folder/f"{row['id']}.png");tiles.append(tile)
    sheet=Image.new('RGB',(4*256,((len(tiles)+3)//4)*294),'white')
    for i,tile in enumerate(tiles):sheet.paste(tile,((i%4)*256,(i//4)*294))
    sheet.save(output/'review_contact_sheet.png')


def text_metric(metric):
    if metric['auroc'] is None:return '未定义'
    ci=metric.get('ci95')
    return f"{metric['auroc']:.3f}"+(f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ' [区间未定义]')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primary',type=Path,default=Path('results/intersection_reproj'))
    p.add_argument('--root',type=Path,default=Path('../dataset'))
    p.add_argument('--output',type=Path,default=Path('results/vertex_reproj'))
    args=p.parse_args();out=args.output
    selection=json.loads((out/'selection.json').read_text());radius=selection['selected_radius']
    junction=selection['selected_junction']
    previous=json.loads((out/'previous_run.json').read_text()) if (out/'previous_run.json').exists() else None
    validation=audit(args.primary,out,radius)
    rows=read_rows(out/'test'/f'radius_{radius}'/'scores.jsonl')
    primary=read_rows(args.primary/'test'/'scores.jsonl')
    baseline=json.loads((args.primary/'protocol_evaluation'/'metrics.json').read_text())
    metric=json.loads((out/'test'/f'radius_{radius}'/'metrics.json').read_text())
    paired=paired_comparison(primary,rows)
    write_json(out/'paired_comparison.json',paired)
    export_score_csv(rows,out/'test_scores.csv')
    overlays(rows,args.root,out,radius)
    lines=['# 三平面顶点重投影实验', '',
           '本实验使用与双平面交线实验相同的 MS COCOAI 室内数据、图像字节、caption 分组、划分及冻结深度和相机内参。处理全部 8,652 条图像记录，分别报告可评分数量。', '',
           '## Test 结果', '',
           '| 方法 | 可评分图像 | Pooled AUROC [95% CI] |',
           '|---|---:|---|',
           f"| 双平面交线：原完整可评分集 | {baseline['scored_images']}/1326 | {text_metric(baseline['pooled'])} |",
           f"| 三平面顶点：自身可评分集 | {metric['scored_images']}/1326 | {text_metric(metric['pooled'])} |",
           f"| 双平面交线：共同可评分集 | {paired['images']}/1326 | {text_metric(paired['pooled']['edge'])} |",
           f"| 三平面顶点：共同可评分集 | {paired['images']}/1326 | {text_metric(paired['pooled']['vertex'])} |",'',
           f"三平面 test 中可评分实拍为 {metric['per_generator']['sd21']['real_images']}/221 张。自身可评分集与原双平面完整可评分集不同，不能将两行 AUROC 的差直接解释为方法提升。",'',
           '| 生成器 | 三平面生成图数 | 三平面 AUROC [95% CI] | 原双平面 AUROC |',
           '|---|---:|---|---:|']
    for source in SOURCES[1:]:
        m=metric['per_generator'][source]
        lines.append(f"| {source} | {m['generated_images']}/221 | {text_metric(m)} | {baseline['per_generator'][source]['auroc']:.3f} |")
    delta=paired['pooled']['delta'];ci=delta['ci95']
    lines+=['',f"共同可评分集上的 pooled AUROC 差（三平面−双平面）为 **{delta['difference']:+.3f}**，配对 caption-group bootstrap 95% CI 为 **[{ci[0]:+.3f}, {ci[1]:+.3f}]**。",
            '',('差值区间包含零，未观察到统计上明确的提升。' if ci[0]<=0<=ci[1] else
                '差值区间不包含零，但样本数、结构筛选和已暴露 test 限制仍然适用。'),'',
            '## 三平面实现', '',
            f"1. RGB 图像经 OpenCV LSD 检测线段，保留长度至少 {junction['min_length']:g} 像素的前 80 条；寻找三个端点在 {junction['endpoint_tolerance']:g} 像素范围内汇聚的 Y 型结构。三条直线到候选顶点的最大垂距仍为 3 像素，三个角扇区仍为 35°–170°。新增单向射线检查：线段沿射线反方向最多越过顶点 3 像素，避免把短线段中部的交叉当成角点。每图最多保留 12 个候选，按 RGB 线长排序及 16 像素空间抑制，不读取标签、深度或重投影误差。",
            '2. 候选周围划分三个互不重叠的扇形内部区域，排除中心 8 像素和距三条边界直线 5 像素以内的像素。分别反投影并拟合三个不同表面。',
            '3. 复用原始 RANSAC：256 次、每面最多 2,000 点、至少 80 点、60% 内点、距离阈值 0.015×中位深度。保留最小 8° 平面夹角和 0.10 相对深度跳变检查；三平面法向矩阵条件数不超过 1e5，交点必须在相机前方。',
           '4. 求解三个平面方程得到三维点，投影后与 RGB 候选顶点计算欧氏距离，除以图像对角线。图像分数为所有合格顶点误差的中位数，分数方向固定为越高越倾向生成。', '',
            '本轮主要修改候选召回率；表面取样半径固定为上一轮选定的 32 px，平面拟合、深度连续性与交点稳定性阈值均保持原值。较短线段也可能导致取样区域沿边界方向外推超过实测线段，仍需检查候选对应的物理表面。', '',
            '候选是自动检测的 Y 型结构，未经逐个语义标注核实；可能仍包含纹理、轮廓或遮挡。数值可评分比例不等于真实三平面顶点的检出率。该实验评估自动三面候选流水线，不等于在真实物理顶点标注上验证。', '',
            '本轮选型完成后，以 seed 180 固定抽取 12 张可评分 val 图像作定性检查。可视化中存在跨越人物轮廓、曲面或遮挡边界的候选，说明几何质量检查仍不足以保证三个真实相邻平面。未根据这些例图改动选定配置，也未把该小样本检查作为语义准确率估计。见 val_review_contact_sheet.png 和 val_review_notes.json。', '',
            '## Val 选型与覆盖率', '',
            '| 最短线段 / 端点容差 | 有候选图像 | 可评分图像 | 可评分实拍 | 每来源最少可评分数 | Val pooled AUROC |',
            '|---|---:|---:|---:|---:|---:|']
    for name,c in selection['comparisons'].items():
        m=c['metrics'];j=c['junction']
        lines.append(f"| {j['min_length']:g} / {j['endpoint_tolerance']:g} px | {c['images_with_candidates']}/1254 | {m['scored_images']}/1254 | {m['per_generator']['sd21']['real_images']}/209 | {c['min_scored_per_source']} | {text_metric(m['pooled'])} |")
    lines+=['',f"采用 **{selection['selected_variant']}**，取样半径 **{radius} px**。四种候选配置均使用新增的单向射线检查，因此 32/8 px 配置也不完全等同于旧实现。",'',
            '在本轮几何评分前固定选型规则：优先最大化验证集中六个来源的最小可评分数量，其次最大化总可评分数量；若仍相同，优先较小端点容差，再优先较长线段。各来源图像数相等。AUROC 仅报告，不参与选型；未使用本轮 test 结果选型。该规则不同于上一轮按半径与 AUROC 选型的规则，本轮目标是增加覆盖率。', '',
            '| 划分 | 全部图像 | 三平面可评分 | 覆盖率 |', '|---|---:|---:|---:|']
    for split in ['train','val','test']:
        v=validation[split];lines.append(f"| {split} | {v['images']} | {v['scored']} | {v['scored']/v['images']:.2%} |")
    if previous:
        old_val=previous['coverage']['val']['image_statuses']
        old_test=previous['coverage']['test']['image_statuses']
        lines+=['','## 覆盖率诊断与改动依据','',
                f"上一轮 val 有 {old_val['no_RGB_Y_junction']}/1254 张没有 RGB 候选，test 有 {old_test['no_RGB_Y_junction']}/1326 张没有候选。主要瓶颈发生在平面拟合之前，因此本轮优先提高短边与端点断裂情况下的候选召回率。32 px 的最短线段限制相当于 256 px 图像宽度的 12.5%，16 px 则为 6.25%。",'',
                '上一轮将取样半径从 32 px 增至 48 px 后，val 可评分数从 78 降至 56，且没有新增可评分图像；因此本轮固定 32 px，未通过扩大取样区域或移除深度跳变检查来增加分数。', '',
                '## 与上一轮三平面结果的覆盖率比较','',
                '| 划分 | 上一轮可评分 | 本轮可评分 | 上一轮实拍 | 本轮实拍 |',
                '|---|---:|---:|---:|---:|']
        changes={}
        for split in ['train','val','test']:
            old=previous['coverage'][split]
            current=json.loads((out/split/f'radius_{radius}'/'coverage.json').read_text())
            changes[split]={'previous_scored':old['image_statuses']['ok'],
                            'current_scored':current['image_statuses']['ok'],
                            'previous_sources':old['sources'],'current_sources':current['sources']}
            lines.append(f"| {split} | {old['image_statuses']['ok']} | {current['image_statuses']['ok']} | {old['sources']['real']['scored']} | {current['sources']['real']['scored']} |")
        write_json(out/'coverage_change.json',changes)
        lines+=['',f"上一轮 test pooled AUROC 为 {text_metric(previous['test_metrics']['pooled'])}。两轮可评分图像集合不同，AUROC 变化不能单独说明检测能力提高；本报告另外提供与双平面方法在相同图像上的比较。",'']
    lines+=['','## 当前覆盖率瓶颈','',
            '| 划分 | 无 RGB 候选 | 有候选但全部拒绝 | 最终可评分 |',
            '|---|---:|---:|---:|']
    for split in ['train','val','test']:
        c=json.loads((out/split/f'radius_{radius}'/'coverage.json').read_text())['image_statuses']
        lines.append(f"| {split} | {c.get('no_RGB_Y_junction',0)} | {c.get('quality_rejected',0)} | {c.get('ok',0)} |")
    lines+=['', '## 评估与解释边界', '',
            '- 沿用原有 per-generator、五生成器等权 pooled、1,000 次 caption-group bootstrap、seed 180；共同样本差值使用同一组抽样同时计算两种方法。',
            '- 无有效顶点的记录保留空分数，不用双平面分数填补。由此未满足共享协议的严格“每图一个数值”要求；AUROC 只描述可评分子集。',
            '- 原双平面、早期稀疏原型及上一轮三表面 test 结果均已被查看。全部结果属于探索性实验，不是新独立 test 的确认性结论。',
            '- 早期原型从旧线段两侧枚举平面组合，未保证三个不同相邻表面，已弃用。保留深度跳变过滤时 test 仅 6 张可评分；取消过滤时仅 14 张，且没有 Midjourney 可评分样本，pooled 均未定义。两个旧原型的结果目录已删除，早期尝试的说明保留在本报告中。',
            '- 曾在旧原型上扫描 RGB 汇聚/线段容差 12–96 像素的 test 覆盖率，未将宽容差版本作为最终三表面方案，也未报告这些扫描为独立性能验证。最终方案保持深度跳变检查，并重新拟合三个扇区表面。',
            '- 各来源覆盖率不同，结构筛选会改变参与 AUROC 计算的图像分布。bootstrap 中缺失某类的重采样无法计算该次 AUROC，机器可读结果记录有效次数。区间不能消除候选筛选偏差。',
            '- 深度模型和相机估计误差、数据来源的原始分辨率差异以及自动顶点筛选都可能影响结果；本轮未实施额外 resize control，以保持与基线输入一致。', '',
            '## 复现和产物', '',
            '```bash',
            'OPENBLAS_NUM_THREADS=1 python -m plane_reproj.vertex_faces --stage val --workers 6',
            'OPENBLAS_NUM_THREADS=1 python -m plane_reproj.vertex_faces --stage remaining --workers 6',
            'OPENBLAS_NUM_THREADS=1 python -m plane_reproj.report_vertex_faces',
            '```', '',
            '- protocol.json、selection.json：冻结参数、val 选择和时间。',
            '- val_comparison/：四种候选检测配置的验证集候选、逐图分数及共享协议指标。',
            '- train/val/test 下的 candidates.jsonl：RGB 候选及哈希。',
            '- 各 radius 目录：逐图 scores.jsonl、覆盖率、CSV；val/test 含共享协议指标。',
            '- test_scores.csv：完整 1,326 行，未定义分数留空。',
            '- paired_comparison.json：同图比较与配对 bootstrap 差值。',
            '- validation.json：身份、图像哈希、分数聚合与代码哈希检查。',
            '- previous_run.json、coverage_change.json：上一轮结果摘要及新旧覆盖率比较；旧逐图产物已被本轮结果覆盖。',
            '- val_review_contact_sheet.png、val_review_notes.json：本轮固定 val 样本的原图/候选对照及定性检查记录。',
            '- review_contact_sheet.png：seed 180 从可评分 test 中固定抽取最多 12 张，显示首个通过顶点；绿色为 RGB 候选，红色为预测顶点，彩色为表面取样区域。不用于选型。','']
    (out/'REPORT_ZH.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    entries=[baseline['pooled'],metric['pooled'],paired['pooled']['edge'],paired['pooled']['vertex']]
    labels=['Edge\nall scored','Vertex\nall scored','Edge\ncommon','Vertex\ncommon']
    for i,m in enumerate(entries):
        axes[0].bar(i,m['auroc'],color=['#64748b','#ed7d31','#64748b','#ed7d31'][i])
        if m['ci95']:
            axes[0].errorbar(i,m['auroc'],yerr=np.array([[m['auroc']-m['ci95'][0]],[m['ci95'][1]-m['auroc']]]),fmt='none',color='black',capsize=4)
    axes[0].axhline(.5,ls='--',color='gray');axes[0].set(xticks=range(4),xticklabels=labels,ylim=(0,1),ylabel='Pooled AUROC',title='Exploratory test comparison')
    counts=[sum(r['source']==s and r['score'] is not None for r in rows) for s in SOURCES]
    axes[1].bar(range(6),np.array(counts)/221,color='#ed7d31')
    for i,n in enumerate(counts):axes[1].text(i,n/221+.015,str(n),ha='center')
    axes[1].set(xticks=range(6),xticklabels=SOURCES,ylim=(0,1),ylabel='Fraction scored',title='Vertex coverage (221 images/source)')
    axes[1].tick_params(axis='x',rotation=35)
    fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    print(json.dumps({'vertex':metric['pooled'],'baseline':baseline['pooled'],'paired':paired['pooled']},indent=2))


if __name__=='__main__':
    main()
