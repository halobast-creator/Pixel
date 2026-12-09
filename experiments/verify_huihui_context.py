"""Check a running local Huihui chat server with a near-full Japanese document and two questions."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter
from urllib.request import Request, build_opener, ProxyHandler


CONTEXT = 131072


def document(seed):
    rng = random.Random(seed)
    keys = [f'{prefix}-{rng.randrange(100000, 1000000)}' for prefix in ('FUJI', 'SORA')]
    header = f'原簿の登録番号は {keys[0]}、控えの登録番号は {keys[1]} です。\n以下に各地の倉庫の確認記録を記す。\n'
    towns = ['西町', '南浜', '北野', '東山', '中川', '上野', '川原', '港町']
    items = ['封筒', '台紙', '用紙', '手袋', '木箱', '布袋', '下敷き', '記録簿']
    lines = [f'{i:05d}番 {rng.choice(towns)}の倉庫で{rng.choice(items)}を{rng.randrange(1, 250)}点確認。\n'
             for i in range(1, 13001)]
    return header, lines, keys


def verify(port, seed, budget):
    origin = f'http://127.0.0.1:{port}'
    http = build_opener(ProxyHandler({}))

    def api(endpoint, body=None):
        req = Request(origin + endpoint, data=None if body is None else json.dumps(body, ensure_ascii=False).encode(),
                      headers={'Content-Type': 'application/json'})
        with http.open(req, timeout=3600) as res:
            return json.load(res)

    slots = api('/slots')
    if len(slots) != 1 or slots[0]['n_ctx'] != CONTEXT:
        raise ValueError(f'Requires one {CONTEXT}-token slot')
    slot = slots[0]['n_ctx']
    header, records, keys = document(seed)
    questions = ['原簿の登録番号だけを半角で答えてください。', '控えの登録番号だけを半角で答えてください。']

    def messages(count, question):
        return [{'role': 'user', 'content': header + ''.join(records[:count]) + '\n' + question}]

    def chat_tokens(msg):
        template = api('/apply-template', {'messages': msg, 'add_generation_prompt': True,
                                           'chat_template_kwargs': {'enable_thinking': False}})
        return api('/tokenize', {'content': template['prompt'], 'add_special': True,
                                 'parse_special': True})['tokens']

    low, high = 0, len(records)
    while low < high:
        mid = (low + high + 1) // 2
        if len(chat_tokens(messages(mid, questions[0]))) <= budget:
            low = mid
        else:
            high = mid - 1
    report = {'slot_tokens': slot, 'document_seed': seed, 'document_records': low,
              'document_sha256': hashlib.sha256((header + ''.join(records[:low])).encode()).hexdigest(), 'runs': []}
    for idx, question in enumerate(questions):
        msg = messages(low, question)
        started = perf_counter()
        result = api('/v1/chat/completions', {'model': 'huihui-gemma-4-e4b', 'messages': msg,
                     'max_tokens': 32, 'temperature': 0, 'seed': 42, 'cache_prompt': True, 'stream': False,
                     'chat_template_kwargs': {'enable_thinking': False}, 'timings_per_token': True})
        elapsed = perf_counter() - started
        usage, timing = result['usage'], result['timings']
        text = result['choices'][0]['message']['content']
        total = usage['prompt_tokens']
        cached, computed = timing['cache_n'], timing['prompt_n']
        count = usage['completion_tokens']
        row = {'question': question, 'expected': keys[idx], 'answer': text, 'exact': text.strip() == keys[idx],
               'prompt_tokens': total, 'computed': computed, 'cached': cached, 'generated': count,
               'wall_seconds': elapsed, 'timings': timing, 'finish_reason': result['choices'][0]['finish_reason']}
        report['runs'].append(row)
        if not (budget - 100 <= total <= budget + 32 and total + count <= slot and computed + cached == total
                and count > 0 and (computed >= total - 16 if idx == 0 else cached >= total - 128)):
            raise ValueError(f'Unexpected context accounting; start with a fresh server or use a new seed: {row}')
    if budget >= CONTEXT - 512:
        # Pad the document to a precise token boundary while preserving the actual chat question.
        question = '倉庫の点検記録を引き継ぐ人に、具体的な作業手順を日本語で詳しく説明してください。'
        base = chat_tokens(messages(low, question))
        extended = chat_tokens(messages(low + 32, question))
        split = next(i for i, (a, b) in enumerate(zip(base, extended)) if a != b)
        output_budget = 32
        pad = CONTEXT - output_budget - len(base)
        if not 0 <= pad <= len(extended) - len(base):
            raise ValueError('Insufficient padding for the context boundary')
        report['boundary'] = []
        for reserved in (1, 0):
            ids = extended[:split + pad - reserved] + base[split:]
            started = perf_counter()
            reply = api('/completion', {'prompt': ids, 'n_predict': output_budget, 'temperature': 0, 'seed': 42,
                                        'cache_prompt': True, 'id_slot': 0, 'stream': False})
            timing = reply['timings']
            row = {'input_tokens': len(ids), 'tokens_evaluated': reply['tokens_evaluated'],
                   'output_tokens': reply['tokens_predicted'], 'answer': reply['content'],
                   'truncated': reply['truncated'], 'stop_type': reply['stop_type'],
                   'wall_seconds': perf_counter() - started, 'timings': timing}
            report['boundary'].append(row)
            # llmash can flag reaching the context cap even when all requested IDs were processed.
            if (len(ids) + row['output_tokens'] != CONTEXT - reserved or (reserved and row['truncated'])
                    or row['tokens_evaluated'] != len(ids) or timing['cache_n'] + timing['prompt_n'] != len(ids)):
                raise ValueError(f'Incomplete near-limit generation: {row}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default=8080, type=int)
    parser.add_argument('--seed', default=71639, type=int)
    parser.add_argument('--prompt-tokens', default=130944, type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 512 <= args.prompt_tokens <= CONTEXT - 64:
        parser.error('Invalid port or prompt length')
    if args.output and args.output.exists():
        parser.error('Choose a new output file')
    report = verify(args.port, args.seed, args.prompt_tokens)
    data = json.dumps(report, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as out:
            out.write(data)
    print(data)
    if not all(r['exact'] for r in report['runs']):
        raise SystemExit('One or more generated answers differed from the key in the document.')


if __name__ == '__main__':
    main()
