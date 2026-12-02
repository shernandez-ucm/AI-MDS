import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mdsutils import answer_span


def answer_logprob(tok, text, ids, lps):
    """Log-probabilidad media de los tokens que cubren la respuesta final (recorriendo desde el final)."""
    sp = answer_span(text)
    if sp is None or not lps:
        return None
    a, b = sp
    end, sel = len(text), []
    for j in range(len(ids) - 1, -1, -1):
        start = end - len(tok.decode([ids[j]]))
        if start < b and end > a:
            sel.append(lps[j])
        if start <= a:
            break
        end = start
    return sum(sel) / len(sel) if sel else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--lora', default='')
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--n', type=int, default=1)
    p.add_argument('--temperature', type=float, default=0.0)
    p.add_argument('--max_tokens', type=int, default=1024)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max_model_len', type=int, default=4096)
    p.add_argument('--gpu_mem', type=float, default=0.90)
    p.add_argument('--logprobs', action='store_true')
    args = p.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    rows = [json.loads(line) for line in open(args.input)]
    extra = dict(enable_lora=True, max_lora_rank=64) if args.lora else {}
    llm = LLM(model=args.model, seed=args.seed, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, **extra)
    tok = llm.get_tokenizer()
    sp = SamplingParams(n=args.n, temperature=args.temperature,
                        top_p=0.95 if args.temperature > 0 else 1.0,
                        max_tokens=args.max_tokens, seed=args.seed,
                        logprobs=1 if args.logprobs else None)
    lora = LoRARequest('adapter', 1, args.lora) if args.lora else None

    t0 = time.time()
    outs = llm.chat([r['messages'] for r in rows], sp, lora_request=lora, use_tqdm=True)
    seconds = time.time() - t0

    n_tok = 0
    with open(args.output + '.tmp', 'w') as f:
        for r, o in zip(rows, outs):
            samples = []
            for c in o.outputs:
                ids = list(c.token_ids)
                n_tok += len(ids)
                lp_ans = None
                if args.logprobs and c.logprobs:
                    try:
                        lps = [d[t].logprob for d, t in zip(c.logprobs, ids)]
                        lp_ans = answer_logprob(tok, c.text, ids, lps)
                    except (KeyError, TypeError):
                        lp_ans = None
                samples.append({'text': c.text, 'n_tokens': len(ids),
                                'finish': c.finish_reason, 'lp_ans': lp_ans})
            f.write(json.dumps({'id': r['id'], 'samples': samples}) + '\n')
    os.replace(args.output + '.tmp', args.output)
    with open(args.output + '.meta.json', 'w') as f:
        json.dump({'seconds': seconds, 'gen_tokens': n_tok, 'n_prompts': len(rows), 'n': args.n,
                   'model': args.model, 'lora': args.lora}, f)


if __name__ == '__main__':
    main()
