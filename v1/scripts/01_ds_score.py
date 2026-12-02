import math
import os

_BAD_LOSSES = []
import json
import torch
import argparse
from tqdm import tqdm

import torch.nn as nn
log_softmax = nn.LogSoftmax(dim=-1)
nll_loss = nn.NLLLoss(reduction='none')

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

PROMPT_DICT = {
    "prompt_input": (
        "Below is an instruction that describes a task, paired with an input that provides further context. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:"
    ),
    "prompt_no_input": (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:"
    ),
}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument("--prompt", type=str, default='wiz', help='wiz, alpaca')
    parser.add_argument("--mod", type=str, default='pre', help='pre, cherry')
    # Llama-3.1 is natively bf16. Forcing fp16 makes log_softmax overflow on long
    # sequences and produces NaN scores.
    parser.add_argument("--dtype", type=str, default='bf16', choices=['bf16', 'fp16', 'fp32'])
    parser.add_argument("--attn", type=str, default='auto',
                        choices=['auto', 'flash_attention_2', 'sdpa', 'eager'])
    args = parser.parse_args()
    return args

# Used to get the ppl and emb for the whole input
def get_perplexity_and_embedding_whole_text(tokenizer, model, text, max_length):

    input_ids = tokenizer.encode(text, return_tensors="pt", truncation=True, max_length=max_length).to(device)

    with torch.no_grad(): 
        outputs = model(input_ids, labels=input_ids.contiguous())
    loss = outputs.loss
    perplexity = torch.exp(loss)

    hidden_states = outputs.hidden_states
    embeddings = hidden_states[-1]
    sentence_embedding = embeddings.mean(dim=1)

    return perplexity.to('cpu'), sentence_embedding.to('cpu')

def get_perplexity_and_embedding_part_text(tokenizer, model, text, target_span, max_length):

    input_ids = tokenizer.encode(text, return_tensors="pt", truncation=True, max_length=max_length).to(device)

    start_index = text.rfind(target_span)
    start_token = len(tokenizer.encode(text[:start_index]))
    end_token = input_ids.shape[1]

    labels = input_ids.clone()
    labels[0, :start_token] = -100

    with torch.no_grad():
        outputs = model(input_ids, labels=labels)

    loss = outputs.loss
    perplexity = torch.exp(loss)

    losses = []
    logits = outputs.logits
    for i in range(1, end_token):
        log_prob_dist = log_softmax(logits[0, i-1])
        true_token = input_ids[0, i]
        token_loss = nll_loss(log_prob_dist.unsqueeze(0), true_token.unsqueeze(0))
        losses.append(token_loss.item())
    if losses and not all(math.isfinite(v) for v in losses):
        _BAD_LOSSES.append(len(losses))

    # The mean loss over the answer span is computed once here and written out.
    # If a downstream step re-tokenised and re-sliced to average it later, any drift
    # in prompt, length or ordering would slice an empty array and np.mean([]) = NaN.
    span = losses[start_token - 1:end_token - 1]
    span_mean = float(sum(span) / len(span)) if span else None
    return perplexity.to('cpu'), span_mean, losses


def main():

    args = parse_args()
    print(args)

    from transformers import LlamaForCausalLM, AutoTokenizer

    _DTYPE = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[args.dtype]
    # transformers 4.4x renamed use_flash_attention_2 to attn_implementation and v5
    # dropped the old argument. Try fa2, then sdpa, then eager so both versions run.
    if args.attn != 'auto':
        _attn_list = [args.attn]
    else:
        # A successful import is not enough: transformers calls
        # importlib.metadata.version("flash_attn"), which raises PackageNotFoundError
        # when the metadata is missing. Check that up front.
        _fa2 = False
        try:
            import importlib.metadata as _md
            _md.version('flash_attn')
            import flash_attn  # noqa: F401
            _fa2 = True
        except Exception:
            pass
        _attn_list = (['flash_attention_2'] if _fa2 else []) + ['sdpa', 'eager']
    model = None
    for _attn in _attn_list:
        try:
            model = LlamaForCausalLM.from_pretrained(
                args.model_name_or_path,
                attn_implementation=_attn,
                dtype=_DTYPE,
                output_hidden_states=True,
            )
            print(f"attn_implementation = {_attn}")
            break
        except (ImportError, ValueError, TypeError, RuntimeError, KeyError) as _e:
            print(f"  {_attn} unavailable ({type(_e).__name__}: {_e}), trying the next one")
    if model is None:
        model = LlamaForCausalLM.from_pretrained(
            args.model_name_or_path, torch_dtype=_DTYPE, output_hidden_states=True)
    model.to('cuda')
    if args.dtype == 'fp16':
        model.half()   # only when fp16 is explicitly requested; bf16/fp32 keep their precision

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        cache_dir='../cache',
        use_fast=True
    )
    model.eval()

    if args.save_path[-3:] != '.pt':
        args.save_path += '.pt'
    if os.path.exists(args.save_path):
        print('save_path exists!')
        raise Exception

    with open(args.data_path, "r") as f:
        data = json.load(f)

    start_idx = args.start_idx
    end_idx = args.end_idx if args.end_idx != -1 else len(data)
    sampled_data = data[start_idx:end_idx]

    import time
    strat_time = time.time()
    new_data = []
    for i in tqdm(range(len(sampled_data))):

        data_i = sampled_data[i]
        instruct_i = data_i['instruction']
        output_i = data_i['output']

        direct_answer_text = '### Response:' + output_i
        if args.prompt == 'wiz':
            whole_text = instruct_i+'\n\n### Response:'+output_i
            input_i = data_i['input'] if 'input' in data_i.keys() else ''
            if input_i != '':
                whole_text = instruct_i+'\nInput:'+input_i+'\n\n### Response:'+output_i

        elif args.prompt == 'alpaca':
            input_i = data_i['input'] if 'input' in data_i.keys() else ''
            if input_i == '':
                temp_dict = {'instruction':instruct_i}
                promt_to_use = PROMPT_DICT["prompt_no_input"].format_map(temp_dict)
                whole_text = promt_to_use + output_i
                instruct_i = promt_to_use
            else:
                temp_dict = {'instruction':instruct_i,'input':input_i}
                promt_to_use = PROMPT_DICT["prompt_input"].format_map(temp_dict)
                whole_text = promt_to_use + output_i
                instruct_i = promt_to_use

        temp_data_i = {}
        if args.mod == 'pre':
            ppl_ins_alone, emb_ins_alone = get_perplexity_and_embedding_whole_text(tokenizer, model, instruct_i, args.max_length)
            temp_data_i['ppl'] = [ppl_ins_alone,0,0]
            temp_data_i['sent_emb'] = [emb_ins_alone,0,0]

        elif args.mod == 'cherry':
            instruct_i_input_ids = tokenizer.encode(instruct_i, return_tensors="pt", truncation=True, max_length=args.max_length).to(device)
            instruct_i_len = instruct_i_input_ids.shape[1] 
        
            ppl_out_alone, mean_alone, loss_list_alone = get_perplexity_and_embedding_part_text(tokenizer, model, direct_answer_text, output_i, args.max_length-instruct_i_len+4)
            ppl_out_condition, mean_condition, loss_list_condition = get_perplexity_and_embedding_part_text(tokenizer, model, whole_text, output_i, args.max_length)

            temp_data_i['ppl'] = [0,ppl_out_alone,ppl_out_condition]
            temp_data_i['score'] = [None, mean_alone, mean_condition]   # DS score; None = unavailable
            temp_data_i['token_loss'] = [[],loss_list_alone,loss_list_condition]

        new_data.append(temp_data_i)
        pass

    print('New data len:', len(new_data))
    torch.save(new_data,args.save_path)
    if _BAD_LOSSES:
        print(f"!! warning: {len(_BAD_LOSSES)}/{len(sampled_data)} samples produced a non-finite token loss")
        print("!! they cannot be ranked; 02_select_subset.py drops them and reports the count")

    print('Time Used:',(time.time()-strat_time)/60,'(min)')

if __name__ == "__main__":
    main()