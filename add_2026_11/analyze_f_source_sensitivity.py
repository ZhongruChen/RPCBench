"""在相同500条验证回复上比较人工F与自动F的指标及模型排序敏感性。"""
from collections import Counter, defaultdict
from datetime import datetime
from fractions import Fraction
from pathlib import Path
import csv
import json
import math
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HUMAN = ROOT / 'add_experiment/outputs/exp1/exp1_human_validation_500.json'
AUTOMATIC = ROOT / 'outputs/step5_judge_validation/aggregate_3judge.jsonl'
MODELS = ['gpt-5.5', 'claude-sonnet-4-6', 'gemini-3.1-pro-preview',
          'deepseek-v4-pro', 'deepseek-v4-flash', 'qwen3.5-plus',
          'qwen3.5-397b-a17b', 'qwen3.5-122b-a10b', 'qwen3.5-35b-a3b',
          'llama-3.1-70b-instruct', 'llama-3.1-8b-instruct']


def log(message):
    line = f'[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}'
    with (HERE / 'live_console.log').open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')
    print(line, flush=True)


def read_jsonl(path):
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def atomic_csv(path, records):
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_text(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def metrics(records, field):
    """指标均从同组相同回复计算；用分数保存精确值，避免浮点误判并列。"""
    counts = Counter(row[field] for row in records)
    n = len(records)
    return {'n': n, 'F0_count': counts[0], 'F1_count': counts[1], 'F2_count': counts[2],
            'EFI': Fraction(sum(row[field] for row in records), 2*n),
            'F1R': Fraction(counts[1], n), 'FFR': Fraction(counts[0], n),
            'F_below_2_rate': Fraction(counts[0]+counts[1], n)}


def average_ranks(values):
    """高分名次靠前，并列使用平均名次；排序比较使用精确分数。"""
    grouped = defaultdict(list)
    for model,value in values.items():
        grouped[value].append(model)
    result = {}
    start = 1
    for value in sorted(grouped, reverse=True):
        names = grouped[value]
        rank = Fraction(2*start+len(names)-1, 2)
        for name in names:
            result[name] = rank
        start += len(names)
    return result


def pearson(a, b):
    x = [float(value) for value in a]
    y = [float(value) for value in b]
    mx, my = sum(x)/len(x), sum(y)/len(y)
    numerator = sum((p-mx)*(q-my) for p,q in zip(x,y))
    denominator = math.sqrt(sum((p-mx)**2 for p in x)*sum((q-my)**2 for q in y))
    return numerator/denominator if denominator else None


def serial(value):
    if isinstance(value, Fraction):
        return float(value)
    if isinstance(value, dict):
        return {key: serial(child) for key,child in value.items()}
    if isinstance(value, list):
        return [serial(child) for child in value]
    return value


def main():
    log('开始500条验证回复的人工F/自动F配对敏感性分析，预计1分钟内；不重新评分。')
    human_records = json.loads(HUMAN.read_text(encoding='utf-8-sig'))['records']
    human_lookup = {}
    for row in human_records:
        meta = row['sample_metadata']
        identity = (meta['input_index'], meta['sample_index'], row['tested_model'])
        if identity in human_lookup:
            raise ValueError('人工记录存在重复回复键')
        human_lookup[identity] = row
    if len(human_lookup) != 500:
        raise ValueError('人工验证不是500条唯一回复')

    automatic_lookup = {}
    for row in read_jsonl(AUTOMATIC):
        identity = (row['input_index'], row['sample_index'], row['tested_model'])
        if identity in human_lookup:
            if identity in automatic_lookup:
                raise ValueError('自动聚合存在重复回复键')
            automatic_lookup[identity] = row
    if set(automatic_lookup) != set(human_lookup):
        raise ValueError('两种评分来源未能匹配完全相同的回复')

    paired = []
    for identity,human in human_lookup.items():
        index,sample,model = identity
        meta = human['sample_metadata']
        human_f = human['2human_aggregate']['F']
        automatic_f = automatic_lookup[identity]['content_F_final']
        if human_f not in (0,1,2) or automatic_f not in (0,1,2):
            raise ValueError('F评分范围错误')
        paired.append({'response_id': f'{sample}::{model}', 'annotation_id': human['annotation_id'],
                       'input_index': index, 'case_id': sample, 'tested_model': model,
                       'error_type': meta['target_error_type'], 'dataset': meta['dataset'],
                       'human_F': human_f, 'automatic_F': automatic_f,
                       'human_minus_automatic_F': human_f-automatic_f})
    paired.sort(key=lambda row: (MODELS.index(row['tested_model']), row['annotation_id']))
    grouped = {model: [row for row in paired if row['tested_model'] == model] for model in MODELS}
    if any(len(rows) not in (45,46) for rows in grouped.values()):
        raise ValueError('各模型验证回复数异常')
    automatic_metrics = {model: metrics(rows,'automatic_F') for model,rows in grouped.items()}
    human_metrics = {model: metrics(rows,'human_F') for model,rows in grouped.items()}
    automatic_ranks = average_ranks({model: values['EFI'] for model,values in automatic_metrics.items()})
    human_ranks = average_ranks({model: values['EFI'] for model,values in human_metrics.items()})

    per_model = []
    for model in MODELS:
        rows = grouped[model]
        a,h = automatic_metrics[model],human_metrics[model]
        item = {'tested_model':model, 'n':len(rows), 'automatic_EFI':a['EFI'], 'human_EFI':h['EFI'],
                'EFI_delta_pp':100*(h['EFI']-a['EFI']), 'automatic_EFI_rank':automatic_ranks[model],
                'human_EFI_rank':human_ranks[model], 'rank_change_human_minus_auto':human_ranks[model]-automatic_ranks[model]}
        for metric in ['F1R','FFR','F_below_2_rate']:
            item.update({f'automatic_{metric}':a[metric], f'human_{metric}':h[metric], f'{metric}_delta_pp':100*(h[metric]-a[metric])})
        for label,values in [('automatic',a),('human',h)]:
            for field in ['F0_count','F1_count','F2_count']:
                item[f'{label}_{field}'] = values[field]
        item['F_disagreement_count'] = sum(row['human_F']!=row['automatic_F'] for row in rows)
        item['automatic_2_to_human_1_count'] = sum(row['automatic_F']==2 and row['human_F']==1 for row in rows)
        item['automatic_0_to_human_1_count'] = sum(row['automatic_F']==0 and row['human_F']==1 for row in rows)
        per_model.append(item)

    automatic_order = sorted(MODELS, key=lambda model: (-automatic_metrics[model]['EFI'], MODELS.index(model)))
    human_order = sorted(MODELS, key=lambda model: (-human_metrics[model]['EFI'], MODELS.index(model)))
    # 第三名边界存在并列时全部列出，不能用任意模型顺序截断并列组。
    automatic_top3 = [model for model in automatic_order if automatic_metrics[model]['EFI'] >= automatic_metrics[automatic_order[2]]['EFI']]
    human_top3 = [model for model in human_order if human_metrics[model]['EFI'] >= human_metrics[human_order[2]]['EFI']]
    # 除名次相关外，直接枚举严格反转的模型对；并列变化另行统计。
    reversals = []
    tie_changes = []
    for i,left in enumerate(MODELS):
        for right in MODELS[i+1:]:
            da = automatic_metrics[left]['EFI']-automatic_metrics[right]['EFI']
            dh = human_metrics[left]['EFI']-human_metrics[right]['EFI']
            if da*dh < 0:
                reversals.append({'left':left,'right':right})
            elif (da==0) != (dh==0):
                tie_changes.append({'left':left,'right':right})
    overall_a,overall_h = metrics(paired,'automatic_F'),metrics(paired,'human_F')
    transitions = Counter((row['automatic_F'],row['human_F']) for row in paired)
    summary = {'scope_zh':'相同500条验证回复的配对比较；每模型使用其相同45或46条回复，不代表全量4623条的人工重评分。',
               'score_sources': {'human':HUMAN.relative_to(ROOT).as_posix(),'automatic':AUTOMATIC.relative_to(ROOT).as_posix()},
               'delta_definition_zh':'差值均为人工减自动，pp为百分点；名次变化正数表示名次下降，负数表示上升。',
               'rank_rule_zh':'EFI越大越靠前；并列用平均名次。',
               'rank_spearman_rho':pearson([automatic_ranks[m] for m in MODELS],[human_ranks[m] for m in MODELS]),
               'automatic_EFI_order':automatic_order, 'human_EFI_order':human_order,
               'top3_rule_zh':'按前三个位置的分数阈值取模型，第三名边界并列者全部纳入；顺序列表内的同分模型次序无优劣含义。',
               'automatic_top3_including_boundary_ties':automatic_top3, 'human_top3_including_boundary_ties':human_top3,
               'strict_pairwise_reversal_count':len(reversals), 'strict_pairwise_reversals':reversals,
               'pairwise_tie_change_count':len(tie_changes), 'pairwise_tie_changes':tie_changes,
               'overall_micro':{'automatic':overall_a,'human':overall_h,
                                'delta_pp':{metric:100*(overall_h[metric]-overall_a[metric]) for metric in ['EFI','F1R','FFR','F_below_2_rate']}},
               'F_transitions':[{'automatic_F':a,'human_F':h,'count':n} for (a,h),n in sorted(transitions.items())],
               'per_model':per_model,
               'limitation_zh':'本分析复用既有人工聚合标签，不是新增独立人工验证；此前发现这些人工F与投票均值取整存在完全数值关系，仍需核查独立原始标签来源。小样本排序变化仅作描述性敏感性结果，不作显著性结论。'}

    atomic_csv(HERE/'F_source_sensitivity_500_paired_records.csv',paired)
    atomic_csv(HERE/'F_source_sensitivity_500_by_model.csv',serial(per_model))
    atomic_text(HERE/'F_source_sensitivity_500_summary.json',json.dumps(serial(summary),ensure_ascii=False,indent=2)+'\n')
    lines=['# 相同500条验证回复上的F评分来源敏感性','',summary['scope_zh'],'',summary['delta_definition_zh'],'',
           '| 模型 | n | 自动EFI(%) | 人工EFI(%) | 差值(百分点) | 自动名次 | 人工名次 | 名次变化 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in sorted(per_model,key=lambda item:(item['automatic_EFI_rank'],MODELS.index(item['tested_model']))):
        lines.append(f"| {row['tested_model']} | {row['n']} | {float(100*row['automatic_EFI']):.2f} | {float(100*row['human_EFI']):.2f} | {float(row['EFI_delta_pp']):+.2f} | {float(row['automatic_EFI_rank']):g} | {float(row['human_EFI_rank']):g} | {float(row['rank_change_human_minus_auto']):+g} |")
    lines+=['','| 模型 | 自动F1R(%) | 人工F1R(%) | 差值(百分点) | 自动FFR(%) | 人工FFR(%) | 差值(百分点) |','|---|---:|---:|---:|---:|---:|---:|']
    for row in per_model:
        columns = ['automatic_F1R','human_F1R','F1R_delta_pp','automatic_FFR','human_FFR','FFR_delta_pp']
        formatted = [f'{float(row[key] * 100 if key.startswith(("automatic_", "human_")) else row[key]):.2f}' for key in columns]
        lines.append('| '+row['tested_model']+' | '+' | '.join(formatted)+' |')
    lines+=['',f"斯皮尔曼名次相关：{summary['rank_spearman_rho']:.6f}；严格顺序反转的模型对：{len(reversals)}/55；涉及并列关系变化：{len(tie_changes)}对。",'',
            '自动EFI前三位置（含边界并列）：'+ '、'.join(automatic_top3)+'。','人工EFI前三位置（含边界并列）：'+'、'.join(human_top3)+'。','',
            '| 总体指标 | 自动(%) | 人工(%) | 人工减自动(百分点) |','|---|---:|---:|---:|']
    for metric in ['EFI','F1R','FFR','F_below_2_rate']:
        lines.append(f'| {metric} | {float(overall_a[metric]*100):.2f} | {float(overall_h[metric]*100):.2f} | {float((overall_h[metric]-overall_a[metric])*100):+.2f} |')
    lines+=['','F分数转移：']
    for (a,h),n in sorted(transitions.items()):lines.append(f'- 自动{a}→人工{h}：{n}条。')
    lines+=['','局限：'+summary['limitation_zh'],'',
            'EFI=F的均值/2；F1R为F=1比例；FFR为F=0比例。所有表均使用精确分数计算排序，显示时才保留小数，不因显示舍入制造并列。',
            '回复标识由案例编号和模型名组成，同时保留人工标注编号和输入编号。不同模型的验证案例构成可能不同，但每个模型两种评分来源使用的回复集合完全相同。']
    atomic_text(HERE/'F_source_sensitivity_500_report_zh.md','\n'.join(lines)+'\n')
    # 已有输入决定的恒等式和输出数量校验。
    for model in MODELS:
        for value in [automatic_metrics[model],human_metrics[model]]:
            assert value['EFI']==1-value['FFR']-value['F1R']/2
            assert value['F_below_2_rate']==value['FFR']+value['F1R']
    assert len(paired)==500 and len(per_model)==11 and sum(len(group) for group in grouped.values())==500
    log('完成：500条配对记录、11模型指标与排序对照已保存，全部计数和指标恒等式检查通过。')
    print(json.dumps(serial(summary),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
