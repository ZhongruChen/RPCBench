"""准备推理档位配对实验：分层抽样、冻结输入与提示词、生成请求计划。

此脚本仅使用标准库，只读原匿名仓库，不请求模型接口。
源文件按行处理；先完成全部验证，再发布抽样目录；不会删除旧实验结果。
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from worker_layout import assigned_config, config_ids

ROOT = Path(__file__).resolve().parent
ERROR_ORDER = ['U1', 'U2', 'I1', 'I2', 'I3', 'I4', 'X1', 'X2', 'B1', 'B2']
DATASET_ORDER = ['movielens_1m', 'mind_small_train', 'yelp_local3', 'amazon_sports', 'goodreads_dual_domain']
TZ = ZoneInfo('Asia/Shanghai')


def log(message: str) -> None:
    """进度立即追加到本步骤日志，便于观察和中断后追溯。"""
    line = f'[{datetime.now(TZ):%Y-%m-%d %H:%M:%S %z}] {message}'
    with (ROOT / 'live_console.log').open('a', encoding='utf-8') as stream:
        stream.write(line + '\n')
    print(line, flush=True)


def read_jsonl(path: Path):
    """逐行读取，不一次加载大型消息文件。"""
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path: Path, rows) -> None:
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def allocate_quotas(counts: Counter, sample_size: int) -> dict:
    """按原始比例分配，覆盖全部非空交叉格，结构性空格仍为零。

    先取比例配额的整数部分，每个非空格至少一条；剩余名额按当前
    理论配额与实际配额之差从大到小分配。相同余数按固定类型/领域顺序处理。
    用整数余量比较，避免浮点舍入改变抽样配额。
    """
    total = sum(counts.values())
    cells = [(error, dataset) for error in ERROR_ORDER for dataset in DATASET_ORDER if counts[(error, dataset)]]
    if sample_size < len(cells) or sample_size > total:
        raise ValueError('抽样规模不足以覆盖非空层，或超过总样本数。')
    quotas = {cell: max(1, sample_size * counts[cell] // total) for cell in cells}
    if sum(quotas.values()) > sample_size:
        raise ValueError('最小覆盖配额超过样本规模，请采用其他设计。')
    while sum(quotas.values()) < sample_size:
        eligible = [cell for cell in cells if quotas[cell] < counts[cell]]
        best = max(eligible, key=lambda cell: sample_size * counts[cell] - quotas[cell] * total)
        quotas[best] += 1
    return quotas


def main() -> None:
    config_path = ROOT / 'experiment_config.json'
    config = json.loads(config_path.read_text(encoding='utf-8'))
    source = Path(config['source_repository'])
    destination = (ROOT / config['sampling_output_directory']).resolve()
    if not destination.is_relative_to(ROOT.resolve()):
        raise ValueError('抽样输出必须位于本步骤文件夹内。')
    if destination.exists():
        raise FileExistsError('抽样目录已存在。保留既有抽样，不覆盖；新一轮请使用新的输出目录。')
    log('开始从4623条原始错误请求分层抽样；预计1分钟内完成本地准备，不调用模型。')

    # 每层只保留编号和来源位置，完整样本在确定选中对象后才读取。
    source_files = [source / 'benchmark_data/full' / error / 'merged_true_samples_full.jsonl' for error in ERROR_ORDER]
    populations = defaultdict(list)
    ids = set()
    units = set()
    for path in source_files:
        for row in read_jsonl(path):
            sample_id = row['sample_index']
            if sample_id in ids or row['unit_id'] in units:
                raise ValueError(f'原始样本编号或单位重复：{sample_id}')
            ids.add(sample_id)
            units.add(row['unit_id'])
            cell = (row['target_error_profile']['error_type'], row['dataset'])
            if cell[0] != path.parent.name or cell[1] not in DATASET_ORDER:
                raise ValueError(f'原始分类字段异常：{sample_id}')
            populations[cell].append(sample_id)
    if len(ids) != 4623:
        raise ValueError(f'期望4623条，实际{len(ids)}。')
    counts = Counter({cell: len(values) for cell, values in populations.items()})
    quotas = allocate_quotas(counts, config['sample_size'])
    selected_ids = set()
    for cell, quota in quotas.items():
        # 单独派生各层随机种子，使层间处理顺序不会改变其他层的抽样。
        seed_text = f'{config["sampling_seed"]}|{cell[0]}|{cell[1]}'
        seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest(), 'big')
        selected_ids.update(random.Random(seed).sample(sorted(populations[cell]), quota))
    if len(selected_ids) != config['sample_size']:
        raise ValueError('选中样本量不符。')
    log(f'已覆盖{len(quotas)}个非空层并选中{len(selected_ids)}条，开始关联原始模型消息。')

    audit_path = source / 'outputs/step1_recllm_inputs/recllm_audit_map.jsonl'
    prompts_path = source / 'outputs/step1_recllm_inputs/recllm_prompts.jsonl'
    audits = {row['sample_index']: row for row in read_jsonl(audit_path) if row['sample_index'] in selected_ids}
    if set(audits) != selected_ids:
        raise ValueError('选中样本未全部关联到原始追溯表。')
    index_to_id = {row['input_index']: sample_id for sample_id, row in audits.items()}
    if len(index_to_id) != len(selected_ids):
        raise ValueError('原始输入编号重复。')
    prompts = {}
    for row in read_jsonl(prompts_path):
        if row['input_index'] in index_to_id:
            if row['input_index'] in prompts:
                raise ValueError('模型消息编号重复。')
            prompts[row['input_index']] = row
    if set(prompts) != set(index_to_id):
        raise ValueError('选中模型消息缺失。')
    selected = {}
    for path in source_files:
        for row in read_jsonl(path):
            if row['sample_index'] in selected_ids:
                selected[row['sample_index']] = row
    ordered_ids = sorted(selected_ids, key=lambda sample_id: audits[sample_id]['input_index'])
    chosen = []
    input_rows = []
    requests = []
    for selection_index, sample_id in enumerate(ordered_ids, 1):
        row, audit = selected[sample_id], audits[sample_id]
        prompt = prompts[audit['input_index']]
        query = row['generated_queries']['corrupted_query']
        if query != audit['corrupted_query'] or row['dataset'] != audit['dataset']:
            raise ValueError(f'原始样本与追溯信息不一致：{sample_id}')
        if [message['role'] for message in prompt['messages']] != ['system', 'user']:
            raise ValueError(f'模型消息结构异常：{sample_id}')
        if not prompt['messages'][1]['content'].startswith('User request:\n' + query + '\n\nVisible context:\n'):
            raise ValueError(f'模型消息没有使用原始错误请求：{sample_id}')
        message_hash = hashlib.sha256(json.dumps(prompt['messages'], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        chosen.append({'selection_index': selection_index, 'input_index': audit['input_index'], 'sample_index': sample_id,
                       'dataset': row['dataset'], 'error_type': row['target_error_profile']['error_type'],
                       'messages_sha256': message_hash})
        input_rows.append({**chosen[-1], 'messages': prompt['messages']})
        for effort in config['reasoning_efforts']:
            # 配置编号与档位一一对应，便于四组独立接口并发运行。
            requests.append({'request_id': f'{sample_id}__{effort}__r1', **chosen[-1], 'reasoning_effort': effort,
                             'api_config_id': assigned_config({**chosen[-1], 'reasoning_effort': effort}, config),
                             'repetition': 1, 'messages': prompt['messages'],
                             'max_completion_tokens': config['max_completion_tokens']})
    random.Random(config['request_order_seed']).shuffle(requests)
    for request_index, row in enumerate(requests, 1):
        row['request_index'] = request_index
    if len(requests) != 1600 or len({row['request_id'] for row in requests}) != 1600:
        raise ValueError('请求计划不是1600个不重复组合。')
    for sample_id in selected_ids:
        paired = [row for row in requests if row['sample_index'] == sample_id]
        if {row['reasoning_effort'] for row in paired} != set(config['reasoning_efforts']) or len({row['messages_sha256'] for row in paired}) != 1:
            raise ValueError(f'四档输入不完全一致：{sample_id}')

    # 先在同一父目录写完并检验，再整体发布；已有结果绝不提前删除。
    staging = ROOT / ('.sampling_preparing_' + datetime.now(TZ).strftime('%Y%m%d_%H%M%S_%f'))
    if not staging.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('临时目录必须位于本步骤文件夹内。')
    staging.mkdir()
    templates = staging / 'templates'
    templates.mkdir()
    template_sources = [source / 'prompts/recommender_prompt.md', source / 'prompts/judge_prompt.txt']
    for path in template_sources:
        (templates / path.name).write_bytes(path.read_bytes())
    write_jsonl(staging / 'selected_samples_400.jsonl', (selected[sample_id] for sample_id in ordered_ids))
    write_jsonl(staging / 'selected_audit_map_400.jsonl', (audits[sample_id] for sample_id in ordered_ids))
    write_jsonl(staging / 'model_inputs_400.jsonl', input_rows)
    write_jsonl(staging / 'planned_requests_1600.jsonl', requests)
    worker_directory = staging / 'worker_plans'
    worker_directory.mkdir()
    for identifier in config_ids(config):
        write_jsonl(worker_directory / f'{identifier}.jsonl', (row for row in requests if row['api_config_id'] == identifier))
    write_csv(staging / 'selected_ids_400.csv', chosen)
    cell_rows = [{'error_type': error, 'dataset': dataset, 'population_n': counts[(error, dataset)],
                  'theoretical_quota': config['sample_size'] * counts[(error, dataset)] / len(ids),
                  'sample_n': quotas.get((error, dataset), 0)} for error in ERROR_ORDER for dataset in DATASET_ORDER]
    write_csv(staging / 'stratum_counts.csv', cell_rows)
    type_rows = [{'error_type': error, 'population_n': sum(counts[(error, dataset)] for dataset in DATASET_ORDER),
                  **{dataset: quotas.get((error, dataset), 0) for dataset in DATASET_ORDER},
                  'sample_n': sum(quotas.get((error, dataset), 0) for dataset in DATASET_ORDER)} for error in ERROR_ORDER]
    write_csv(staging / 'error_type_dataset_counts.csv', type_rows)
    dataset_rows = [{'dataset': dataset, 'population_n': sum(counts[(error, dataset)] for error in ERROR_ORDER),
                     'sample_n': sum(quotas.get((error, dataset), 0) for error in ERROR_ORDER)} for dataset in DATASET_ORDER]
    write_csv(staging / 'dataset_counts.csv', dataset_rows)
    table = ['| 错误类型 | MovieLens | MIND | Yelp | Amazon | Goodreads | 抽样合计 | 原始合计 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in type_rows:
        table.append('| ' + row['error_type'] + ' | ' + ' | '.join(str(row[dataset]) for dataset in DATASET_ORDER)
                     + f' | {row["sample_n"]} | {row["population_n"]} |')
    table.append('| 合计 | ' + ' | '.join(str(row['sample_n']) for row in dataset_rows) + ' | 400 | 4623 |')
    (staging / 'sampling_summary.md').write_text(
        '# 400条错误请求分层抽样统计\n\n种子：20261117。按错误类型与数据集的43个非空交叉层比例抽样，非空层至少1条；其余名额按最大余数分配。\n\n'
        + '\n'.join(table) + '\n\n每条在低、中、高、超高四档各生成一次，共1600条；当前仅生成计划，尚未调用接口。\n', encoding='utf-8')
    sources = source_files + [audit_path, prompts_path] + template_sources
    source_checksums = [{'path': path.as_posix(), 'bytes': path.stat().st_size, 'sha256': checksum(path)} for path in sources]
    write_json(staging / 'source_checksums.json', source_checksums)
    validation = {'source_samples': len(ids), 'source_units_unique': len(units), 'nonempty_strata': len(quotas),
                  'selected_samples': len(chosen), 'matched_original_inputs': len(prompts),
                  'planned_requests': len(requests), 'requests_per_effort': dict(Counter(row['reasoning_effort'] for row in requests)),
                  'all_four_conditions_share_identical_messages': True, 'api_calls_made': 0,
                  'output_row_counts': {name: sum(1 for _ in read_jsonl(staging / name)) for name in
                      ['selected_samples_400.jsonl', 'selected_audit_map_400.jsonl', 'model_inputs_400.jsonl', 'planned_requests_1600.jsonl']}}
    write_json(staging / 'validation_report.json', validation)
    write_json(staging / 'sampling_manifest.json', {'created_at': datetime.now(TZ).isoformat(), 'config': config,
               'experiment_config_sha256': checksum(config_path), 'selected_sample_ids': ordered_ids,
               'quota_method_detail': 'q=max(1,floor(400*N_cell/4623)); allocate remaining seats to largest integer residual 400*N_cell-q*4623; ties follow fixed error/dataset order',
               'within_stratum_seed': 'SHA256(sampling_seed|error_type|dataset), converted to integer',
               'request_order': 'all sample-effort pairs shuffled with request_order_seed',
               'selection_scope': 'new 400-sample subset from the full corrupted benchmark; not the original Appendix C.2 subset',
               'validation': validation})
    inventory = [{'path': path.relative_to(staging).as_posix(), 'bytes': path.stat().st_size, 'sha256': checksum(path)}
                 for path in sorted(staging.rglob('*')) if path.is_file()]
    write_json(staging / 'artifact_checksums.json', inventory)
    staging.replace(destination)
    log('全部校验通过：400题、43个非空层、1600个独立请求计划、四档输入一致；接口调用0次。')
    print('\n'.join(table))


if __name__ == '__main__':
    main()
