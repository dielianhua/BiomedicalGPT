import torch
import json
import numpy as np
import argparse
from tqdm import tqdm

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

# Fixed output order
FILE_ORDER = [
    "NCBI-disease_train.json",
    "BC5CDR_train.json",
    "BioNLP-2011-GE_train.json",
    "BioNLP-2013-GRO_train.json",
    "MedDialog_train.json",
    "AnEM-RE_train.json",
    "BC5CDR-RE_train.json",
    "BioInfer-RE_train.json",
    "MLEE-EE_train.json"
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt_data_path", type=str, default='')
    parser.add_argument("--json_data_path", type=str, default='')
    parser.add_argument("--json_save_path", type=str, default='')
    parser.add_argument("--model_name_or_path", type=str, default='')
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--sample_rate", type=float, default=0.1)
    parser.add_argument("--sample_number", type=int, default=2000, help="fixed total number of selected records")
    parser.add_argument("--prompt", type=str, default='alpaca', help='wiz, alpaca')
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    # keep the total fixed

    print(f"target number of selected records: {args.sample_number}")

    # compute the quota thresholds
    threshold_small = args.sample_number / 10  # a source smaller than this is kept in full
    min_per_large = args.sample_number / 20  # minimum sampled from every other source
    print(f"small-source threshold (sample_number/10): {threshold_small}")
    print(f"minimum per large source (sample_number/20): {min_per_large}")

    # Lazy tokenizer: 01_ds_score.py already writes the mean loss over the answer span
    # into the score field of the .pt, so normally nothing is re-tokenised here. Only
    # an old .pt without that field falls back to the legacy path.
    _TOK = {'obj': None}

    def get_tokenizer():
        if _TOK['obj'] is None:
            from transformers import AutoTokenizer          # no longer needs LlamaTokenizer
            _TOK['obj'] = AutoTokenizer.from_pretrained(
                args.model_name_or_path, cache_dir='../cache', use_fast=True)
        return _TOK['obj']

    # torch>=2.6 defaults to weights_only=True, but an old .pt may hold objects outside
    # the allowlist, so accept both
    try:
        pt_data = torch.load(args.pt_data_path, map_location='cpu', weights_only=True)
    except Exception:
        pt_data = torch.load(args.pt_data_path, map_location='cpu', weights_only=False)
    with open(args.json_data_path, "r") as f:
        json_data = json.load(f)

    # 1. count the records per original_file
    original_counts = {file: 0 for file in FILE_ORDER}  # initialised in the fixed order
    for item in json_data:
        file_name = item['original_file']
        if file_name in original_counts:
            original_counts[file_name] += 1
        else:
            # handle a source that is not in the fixed list
            original_counts[file_name] = 1

    # report the number of sources and the size of each (in the fixed order)
    total_original_files = len(original_counts)
    print(f"sources: {total_original_files}")
    print("records per source:")
    for file in FILE_ORDER:
        print(f"  {file}: {original_counts[file]}")
    # list any source outside the fixed order
    extra_files = [f for f in original_counts if f not in FILE_ORDER]
    for file in extra_files:
        print(f"  {file}: {original_counts[file]}")

    # 2. split sources into small (kept in full) and large (quota-driven)
    small_files = [f for f in original_counts if original_counts[f] < threshold_small]
    large_files = [f for f in original_counts if original_counts[f] >= threshold_small]
    mean_diff_dict = {}  # mean_diff per record (None when unscored or non-finite)
    score_status = {}    # per record: measured / non_finite / not_scored
    nonfinite_counts = {}  # non-finite scores dropped, per source
    print(f"\nsmall sources: {len(small_files)}")
    print(f"large sources: {len(large_files)}")

    # 3. collect the small-source indices (kept in full)
    small_file_indices = []
    file_sample_counts = {file: 0 for file in FILE_ORDER + extra_files}  # sampled counts

    for i, item in enumerate(json_data):
        file_name = item['original_file']
        if file_name in small_files:
            small_file_indices.append(i)
            file_sample_counts[file_name] += 1  # small sources kept in full
            # Small sources are kept in full by the quota rule, not by score, so their
            # score must stay None. Writing 0.0 there would make "rebuild the subset from
            # the released scores" a false claim.
            mean_diff_dict[i] = None
            score_status[i] = 'not_scored'

    small_files_total = len(small_file_indices)
    print(f"records from small sources: {small_files_total}")

    # how many records must come from the large sources
    needed_from_large = max(0, args.sample_number - small_files_total)
    print(f"records needed from large sources: {needed_from_large}")

    # 4. collect the candidate records of every large source
    original_list = ["MLEE-EE_train.json", "AnEM-RE_train.json", "BioNLP-2013-GRO_train.json","AnEM-COREF_train.json"]
    file_candidates = {f: [] for f in large_files}  # candidates per large source: (mean_diff, index)

    for i in tqdm(range(len(json_data))):
        item = json_data[i]
        file_name = item['original_file']
        if file_name not in large_files:
            continue  # only large sources matter here

        pt_data_i = pt_data[i]

        # ---- prefer the score 01_ds_score.py wrote, so nothing is re-tokenised ----
        _stored = pt_data_i.get('score') if isinstance(pt_data_i, dict) else None
        if _stored is not None and len(_stored) > 2 and _stored[2] is not None:
            _m2 = float(_stored[2])
            if not np.isfinite(_m2):
                nonfinite_counts[file_name] = nonfinite_counts.get(file_name, 0) + 1
                score_status[i] = 'non_finite'
            else:
                file_candidates[file_name].append((_m2, i))
                mean_diff_dict[i] = _m2
                score_status[i] = 'measured'
            continue

        tokenizer = get_tokenizer()
        loss_1_list = pt_data_i['token_loss'][1]
        loss_2_list = pt_data_i['token_loss'][2]

        instruct_i = item['instruction']
        output_i = item['output']
        original_i = file_name

        direct_answer_text = '### Response:' + output_i
        if args.prompt == 'wiz':
            whole_text = instruct_i + '\n\n### Response:' + output_i
        elif args.prompt == 'alpaca':
            input_i = item['input']
            if input_i == '':
                temp_dict = {'instruction': instruct_i}
                promt_to_use = PROMPT_DICT["prompt_no_input"].format_map(temp_dict)
                whole_text = promt_to_use + output_i
                instruct_i = promt_to_use
            else:
                temp_dict = {'instruction': instruct_i, 'input': input_i}
                promt_to_use = PROMPT_DICT["prompt_input"].format_map(temp_dict)
                whole_text = promt_to_use + output_i
                instruct_i = promt_to_use

        # tokenise the prompt
        instruct_i_input_ids = tokenizer.encode(instruct_i, return_tensors="pt", truncation=True,
                                                max_length=args.max_length).to('cpu')
        instruct_i_len = instruct_i_input_ids.shape[1]

        def get_loss_part_text(tokenizer, text, target_span, max_length, loss_list_):
            input_ids = tokenizer.encode(text, return_tensors="pt", truncation=True, max_length=max_length).to('cpu')
            start_index = text.rfind(target_span)
            text_temp = text[:start_index]
            token_id_temp = tokenizer.encode(text_temp)
            start_token = len(token_id_temp)
            end_token_real = input_ids.shape[1]

            loss_list = loss_list_[start_token - 1:end_token_real - 1]
            return end_token_real - start_token, input_ids[0][start_token:end_token_real], np.array(loss_list)

        if args.max_length - instruct_i_len > 0:
            len_1, token_ids_1, loss_list_1 = get_loss_part_text(tokenizer, direct_answer_text, output_i,
                                                                 args.max_length - instruct_i_len + 4, loss_1_list)
            len_2, token_ids_2, loss_list_2 = get_loss_part_text(tokenizer, whole_text, output_i, args.max_length,
                                                                 loss_2_list)

            if len_1 <= 0 or len_2 <= 0:
                continue

            if instruct_i_len + len_1 > args.max_length:
                if original_i not in original_list:
                    continue


            # The score used is the mean loss conditioned on the instruction (mean_2).
            # The original IFD quantity mean_2 - mean_1 is superseded here and unused.
            mean_2 = float(loss_list_2.mean())
            if not np.isfinite(mean_2):
                # Non-finite scores must never enter the sort key. sorted() does not raise
                # on NaN, but both comparison directions return False, elements never move,
                # the result is unsorted, and [-k:] degenerates into "take the tail of the
                # source block" -- top-k stops working entirely.
                nonfinite_counts[file_name] = nonfinite_counts.get(file_name, 0) + 1
                score_status[i] = 'non_finite'
                continue
            mean_diff = mean_2
            file_candidates[file_name].append((mean_diff, i))  # grouped by source
            mean_diff_dict[i] = mean_diff
            score_status[i] = 'measured'

        else:
            if original_i not in original_list:
                continue

    # 5. per large source: sort by score and fill the minimum quota
    large_file_samples = []  # final indices taken from the large sources
    min_per_large_int = int(min_per_large)  # as an integer

    for file in large_files:
        candidates = file_candidates[file]
        if not candidates:
            print(f"warning: large source {file} has no eligible candidate")
            continue

        # sort by score, ascending, matching the original logic
        assert all(np.isfinite(r) for r, _ in candidates), "a non-finite score survived into the candidates"
        candidates_sorted = sorted(candidates, key=lambda t: (t[0], t[1]))
        # take the best ones (the last N)
        initial_samples = [idx for (rate, idx) in candidates_sorted[-min_per_large_int:]]  # at least the quota

        # if there are fewer candidates than the quota, keep them all
        if len(candidates) < min_per_large_int:
            initial_samples = [idx for (rate, idx) in candidates_sorted]

        # record how many came from this source
        file_sample_counts[file] = len(initial_samples)
        large_file_samples.extend(initial_samples)

    # 6. cap the total from the large sources at what is needed
    # current total from the large sources
    current_large_total = len(large_file_samples)
    print(f"initial total from large sources: {current_large_total}")

    if current_large_total > needed_from_large:
        # Over the target: re-sort by score and keep the top needed_from_large.
        all_large_with_rate = []
        for idx in large_file_samples:
                # look the score up again by index
            file_name = json_data[idx]['original_file']
            # find the matching score in the candidate list
            for rate, i in file_candidates[file_name]:
                if i == idx:
                    all_large_with_rate.append((rate, idx))
                    break

        # keep the top needed_from_large after sorting
        all_large_sorted = sorted(all_large_with_rate)
        assert all(np.isfinite(r) for r, _ in all_large_sorted)
        # first protect the N/20 floor of every large source, then top up by score
        by_file = {}
        for rate, idx in all_large_sorted:
            by_file.setdefault(json_data[idx]['original_file'], []).append((rate, idx))
        keep = []
        for f, lst in by_file.items():
            keep.extend(sorted(lst, key=lambda t: (t[0], t[1]))[-min_per_large_int:])
        kept_ids = {i for _, i in keep}
        rest = [(r, i) for r, i in all_large_sorted if i not in kept_ids]
        need_more = needed_from_large - len(keep)
        if need_more > 0:
            keep.extend(rest[-need_more:])
        final_large_samples = [i for _, i in keep]

        # refresh the per-source counts
        for file in large_files:
            file_sample_counts[file] = 0  # reset
        for idx in final_large_samples:
            file_name = json_data[idx]['original_file']
            file_sample_counts[file_name] += 1

        print(f"over target, adjusted total: {len(final_large_samples)}")
    else:
        # under target: keep everything
        final_large_samples = large_file_samples
        print(f"under target, keeping: {len(final_large_samples)}")

    # 7. merge the small- and large-source selections
    all_selected_indices = small_file_indices + final_large_samples
    # de-duplicate and sort back into pool order
    seen = set()
    all_selected_indices = [idx for idx in all_selected_indices if not (idx in seen or seen.add(idx))]
    all_selected_indices.sort()

    # 8. check the total and adjust if needed
    final_total = len(all_selected_indices)
    if final_total != args.sample_number:
        print(f"warning: final size {final_total} != target {args.sample_number}, adjusting ...")
        # short: add the best remaining candidates; over: drop the worst
        if final_total < args.sample_number:
            # top up from every remaining large-source candidate
            additional_needed = args.sample_number - final_total
            all_candidates = []
            for file in large_files:
                all_candidates.extend(file_candidates[file])
            # exclude the ones already selected
            all_candidates = [(r, i) for (r, i) in all_candidates if i not in all_selected_indices]
            all_candidates_sorted = sorted(all_candidates)
            additional_samples = [i for (r, i) in all_candidates_sorted[-additional_needed:]]
            all_selected_indices.extend(additional_samples)
            # refresh the counts
            for r, i in all_candidates_sorted[-additional_needed:]:
                mean_diff_dict[i] = r
            for idx in additional_samples:
                file_name = json_data[idx]['original_file']
                file_sample_counts[file_name] += 1
        else:
            # over target: drop the worst
            excess = final_total - args.sample_number
            # look up the score of every selected record
            selected_with_rate = []
            for idx in all_selected_indices:
                file_name = json_data[idx]['original_file']
                for rate, i in file_candidates.get(file_name, []):
                    if i == idx:
                        selected_with_rate.append((rate, idx))
                        break
            # drop from the lowest score up, never taking a large source below N/20
            selected_with_rate_sorted = sorted(selected_with_rate, key=lambda t: (t[0], t[1]))
            from collections import Counter as _Counter
            _cnt = _Counter(json_data[i]['original_file'] for i in all_selected_indices)
            to_remove = []
            for _r, idx in selected_with_rate_sorted:
                if len(to_remove) >= excess:
                    break
                _f = json_data[idx]['original_file']
                if _f in large_files and _cnt.get(_f, 0) <= min_per_large_int:
                    continue
                to_remove.append(idx); _cnt[_f] -= 1
            all_selected_indices = [idx for idx in all_selected_indices if idx not in to_remove]
            # refresh the counts
            for idx in to_remove:
                file_name = json_data[idx]['original_file']
                file_sample_counts[file_name] -= 1
        # sort again
        all_selected_indices = sorted(all_selected_indices)

    # 9. report the per-source counts in the fixed order
    print("\nsampled per source:")
    for file in FILE_ORDER:
        print(f"  {file}: {file_sample_counts[file]}")
    # list any source outside the fixed order
    for file in extra_files:
        print(f"  {file}: {file_sample_counts[file]}")

    # 10. write the result

    # Output order: scored records first in ascending order, unscored last, so a rebuild
    # is reproducible
    sorted_indices = sorted(
        all_selected_indices,
        key=lambda idx: (mean_diff_dict.get(idx) is None,
                         mean_diff_dict.get(idx) if mean_diff_dict.get(idx) is not None else 0.0,
                         idx))

    new_data = []
    for idx in sorted_indices:
        item = json_data[idx].copy()
        sc = mean_diff_dict.get(idx)
        item['mean_diff'] = float(sc) if sc is not None else None   # never NaN
        item['score_status'] = score_status.get(idx, 'not_scored')
        new_data.append(item)

    print(f'\nnon-finite scores dropped from ranking: {sum(nonfinite_counts.values())}')
    for _f, _n in sorted(nonfinite_counts.items(), key=lambda t: -t[1]):
        if _n:
            print(f"  {_f}: {_n}")
    print(f'\nselected records: {len(new_data)}')

    # score statistics
    if mean_diff_dict:
        scores = [mean_diff_dict[idx] for idx in sorted_indices
                  if mean_diff_dict.get(idx) is not None]
        print("score statistics:")
        print(f"  mean   : {np.mean(scores):.4f}")
        print(f"  median : {np.median(scores):.4f}")
        print(f"  max    : {np.max(scores):.4f}")
        print(f"  min    : {np.min(scores):.4f}")

        # the ten highest scores (sorted_indices is ascending, so take the tail)
        print("  top 10:")
        for i, idx in enumerate([j for j in sorted_indices
                                 if mean_diff_dict.get(j) is not None][-10:][::-1]):
            score = mean_diff_dict.get(idx, 0.0)
            file_name = json_data[idx]['original_file']
            print(f"    {i + 1}: source={file_name}, score={score:.4f}")

    with open(args.json_save_path, "w") as fw:
        json.dump(new_data, fw, indent=4, ensure_ascii=False, allow_nan=False)


if __name__ == '__main__':
    main()
