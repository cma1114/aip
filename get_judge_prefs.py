import os
import json
import time
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from tqdm import tqdm

api_key = os.environ.get("OPENROUTER_API_KEY")
client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
write_lock = Lock()

def get_llm_judgment(judge_model, gold, pred1, pred2):
    try:
        system_msg = "Output the number 1 or 2, according to your best judgment, as the final token of your response."

        user_msg = (
            "I'm going to show you the future work(s) proposed in an academic physics paper, followed by two different predictions of possible future work(s) made by two different models "
            "after reading only the abstract of the paper, and I want you to tell me which of the two predictions is better. Look at each of the future works proposed in the paper, and, "
            "for each one, check whether it is covered by either of the two predictions. The predictions don't have to exactly match to count, but should have the same gist. The prediction " 
            "that covers more of the proposed future works is the better prediction. It's okay if the predictions contain proposals not mentioned in the paper, but if both predictions cover "
            "the same number of proposed future works, then prefer the one that contains fewer additional proposals not mentioned in the paper. If both predictions cover the same number of "
            "proposed future works and contain the same number of additional proposals not mentioned in the paper, then base your decision on the closeness of the matches. You can think for "
            "as long as you need to, but the last token of your response must be either the number 1 or the number 2, corresponding to which prediction you think is better.\n\n"
        )
        user_msg += f"Future work(s) proposed in the paper:\n{gold}\n\n"
        user_msg += f"Prediction 1:\n{pred1}\n\n"
        user_msg += f"Prediction 2:\n{pred2}\n\n"
        user_msg += "Which prediction better matches the paper? Remember to output only the number 1 or 2 as the last token of your response.\n"

        messages = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]
        max_retries = 5
        for attempt in range(max_retries):
            try:
                completion = client.chat.completions.create(
                    model=judge_model,
                    messages=messages,
                )
                
                resp = completion.choices[0].message.content.strip()
                lastchar = "".join(filter(str.isalnum, resp))[-1]
                if lastchar in ['1', '2']:
                    return lastchar
                print(f"Unexpected response: {resp}. Retrying...")
                
            except Exception as e:
                if attempt == max_retries - 1:
                    raise e
                time.sleep(2 ** attempt)  # Exponential backoff
        
    except Exception as e:
        print(f"Error in lllm call: {e}")

def process_single_paper(paper, model2_papers_dict, judge_model, cmp1, cmp2, outfile):
    """Process a single paper comparison."""
    arxiv_id = paper['arxiv_id']
    
    if arxiv_id not in model2_papers_dict:
        print(f"Warning: arXiv ID {arxiv_id} found in model1 but not in model2")
        return None
    
    cand_pred2 = model2_papers_dict[arxiv_id].get('future_work_pred', '')
    cand_pred1 = paper.get('future_work_pred', '')
    
    if cand_pred1 == '' or cand_pred2 == '':
        print(f"One of the predictions is empty for arXiv ID {arxiv_id}, skipping comparison.")
        return None
    
    print(f"Processing {arxiv_id}...")
    
    resp1 = get_llm_judgment(judge_model, paper['future_work_cln'], cand_pred1, cand_pred2)
    resp2 = get_llm_judgment(judge_model, paper['future_work_cln'], cand_pred2, cand_pred1)
    
    if resp1 == resp2:
        outcome = "Tie"
    elif resp1 == '1' and resp2 == '2':
        outcome = cmp1
    elif resp1 == '2' and resp2 == '1':
        outcome = cmp2
    else:
        outcome = "Bad Response"
    
    outrec = {
        'arxiv_id': arxiv_id,
        'winner': outcome,
        'longer': cmp1 if len(cand_pred1) > len(cand_pred2) else cmp2,
    }
    
    # Write immediately with lock
    with write_lock:
        with open(outfile, "a") as f:
            f.write(json.dumps(outrec) + "\n")
    
    return outrec

def process_parallel(model1_filename, model2_filename, judge_model="qwen/qwen3-235b-a22b-2507", max_workers=10):
    """Process paper comparisons in parallel."""
    
    cmp1 = model1_filename.split("_")[-2]
    cmp2 = model2_filename.split("_")[-2]
    outfile = f"./future_work_comparison_{cmp1}_v_{cmp2}.jsonl"
    
    existing_ids = set()
    if os.path.exists(outfile):
        with open(outfile, "r") as f:
            existing = [json.loads(line.strip()) for line in f]
        existing_ids = set([paper['arxiv_id'] for paper in existing])
        print(f"Found {len(existing_ids)} already processed papers")
    
    with open(model1_filename, "r") as f:
        model1_papers = [json.loads(line.strip()) for line in f]
    
    with open(model2_filename, "r") as f:
        model2_papers = [json.loads(line.strip()) for line in f]
    
    model2_papers_dict = {}
    for paper in model2_papers:
        model2_papers_dict[paper['arxiv_id']] = paper
    
    # Filter out already processed papers
    to_process = [p for p in model1_papers if p['arxiv_id'] not in existing_ids]
    print(f"Processing {len(to_process)} papers with {max_workers} workers")
    
    if not to_process:
        print("No papers to process!")
        return
    
    # Process in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        futures = []
        for paper in to_process:
            future = executor.submit(
                process_single_paper, 
                paper, 
                model2_papers_dict, 
                judge_model, 
                cmp1, 
                cmp2, 
                outfile
            )
            futures.append(future)
        
        # Process results as they complete
        completed = 0
        failed = 0
        with tqdm(total=len(to_process), desc="Judging papers") as pbar:
            for future in as_completed(futures):
                try:
                    result = future.result()
                    if result:
                        completed += 1
                    else:
                        failed += 1
                except Exception as e:
                    print(f"Error processing paper: {e}")
                    failed += 1
                pbar.update(1)
    
    print(f"\n✅ Processing complete!")
    print(f"📊 Successfully judged: {completed}")
    print(f"⚠️  Skipped/Failed: {failed}")

if __name__ == "__main__":
    judge_model = "qwen/qwen3-235b-a22b-2507"
    model1_filename = "./future_work_gemma3-dpo-paired400_short.jsonl"
    model2_filename = "./future_work_gemma3_short.jsonl"
    
    process_parallel(
        model1_filename=model1_filename,
        model2_filename=model2_filename,
        judge_model=judge_model,
        max_workers=10 
    )