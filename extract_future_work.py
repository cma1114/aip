import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import concurrent.futures
from threading import Lock
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()
from tqdm import tqdm  
import warnings
warnings.filterwarnings('ignore')

class JSONLProcessor:
    def __init__(self, input_file, output_file, model_name="qwen/qwen3-235b-a22b-2507", 
                 max_workers=10, batch_size=50):
        self.input_file = input_file
        self.output_file = output_file
        self.model_name = model_name
        self.max_workers = max_workers
        self.batch_size = batch_size
        self.write_lock = Lock()
        self.processed_count = 0
        self.skipped_count = 0
        self.error_count = 0
        
        # Get API key
        self.api_key = os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable not set!")
        
        # Setup client
        self.client = OpenAI(
            api_key=self.api_key,
            base_url="https://openrouter.ai/api/v1"
        )
        
        # Setup prompt
        self.setup_text = (
            "I want you to help me extract ideas for future experiments from text excerpts "
            "from the Discussion section of physics papers. I'm going to show you an excerpt, "
            "and I want you to first, determine whether there are future experiments/work/research "
            "directions proposed in the text, and if so, what they are. If there are none, simply "
            "output the word \"None\". If there are one or more, output each one by one, separated "
            "by newlines, with no other text. Excerpt: "
        )
    
    def load_data(self):
        """Load data from input file and identify already processed records."""
        print(f"Loading data from {self.input_file}...")
        
        with open(self.input_file, 'r') as f:
            all_data = [json.loads(line.strip()) for line in f]
        
        # Load already processed records if output file exists
        processed_ids = set()
        if os.path.exists(self.output_file):
            print(f"Output file exists. Loading processed records...")
            with open(self.output_file, 'r') as f:
                for line in f:
                    record = json.loads(line.strip())
                    if 'future_work_cln' in record:
                        # Create unique identifier
                        record_id = record.get('arxiv_id')
                        processed_ids.add(record_id)
        
        # Filter out already processed records
        to_process = []
        already_processed = []
        
        for i, record in enumerate(all_data):
            record_id = record.get('arxiv_id')
            if record_id in processed_ids or 'future_work_cln' in record:
                already_processed.append(record)
                self.skipped_count += 1
            elif 'future_work' in record and record['future_work']:
                record['_index'] = i  # Store original index
                record['_id'] = record_id  # Store ID for tracking
                to_process.append(record)
            else:
                already_processed.append(record)
                self.skipped_count += 1
        
        print(f"Total records: {len(all_data)}")
        print(f"Already processed: {len(already_processed)}")
        print(f"To process: {len(to_process)}")
        
        return to_process, already_processed
    
    def process_single_record(self, record):
        """Process a single record with the LLM."""
        try:
            user_msg = self.setup_text + record['future_work'] + "\n"
            messages = [{"role": "user", "content": user_msg}]
            print(f"Processing record {record.get('arxiv_id', 'unknown')}...")            
            # Retry logic for API calls
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    completion = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                    )
                    
                    resp = completion.choices[0].message.content.strip()
                    
                    # Only add the field if response is not "None"
                    if resp.lower() != "none":
                        record['future_work_cln'] = resp
                    
                    return record
                    
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise e
                    time.sleep(2 ** attempt)  # Exponential backoff
            
        except Exception as e:
            print(f"Error processing record {record.get('_id', 'unknown')}: {e}")
            self.error_count += 1
            return record
    
    def write_batch(self, records):
        """Write a batch of records to the output file."""
        with self.write_lock:
            with open(self.output_file, 'a') as f:
                for record in records:
                    # Remove temporary fields before writing
                    record_copy = record.copy()
                    record_copy.pop('_index', None)
                    record_copy.pop('_id', None)
                    f.write(json.dumps(record_copy) + '\n')
    
    def process_parallel(self, save_every_n_seconds=30):
        """Process records in parallel with batch writing."""
        to_process, already_processed = self.load_data()
        
        if not to_process:
            print("No records to process!")
            if already_processed and not os.path.exists(self.output_file):
                self.write_batch(already_processed)
            return self
        
        # Write already processed records if starting fresh
        if already_processed and not os.path.exists(self.output_file):
            print(f"Writing {len(already_processed)} already processed records...")
            self.write_batch(already_processed)
        
        # Local batch buffer - only accessed by main thread
        batch_buffer = []
        
        # Process remaining records in parallel with controlled submission
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit initial batch of tasks (only max_workers at a time)
            futures = {}
            record_iter = iter(to_process)
            
            # Submit first batch
            for _ in range(min(self.max_workers, len(to_process))):
                record = next(record_iter, None)
                if record:
                    future = executor.submit(self.process_single_record, record)
                    futures[future] = record
            
            # Process completed tasks and submit new ones
            with tqdm(total=len(to_process), desc="Processing records") as pbar:
                while futures:
                    # Wait for any task to complete
                    done, pending = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
                    
                    for future in done:
                        try:
                            result = future.result()
                            batch_buffer.append(result)  # Only main thread touches this
                            self.processed_count += 1
                            
                            # Write batch if buffer is full
                            if len(batch_buffer) >= self.batch_size:
                                self.write_batch(batch_buffer)
                                batch_buffer = []
                            
                            pbar.update(1)
                            
                            # Submit next record if any remain
                            next_record = next(record_iter, None)
                            if next_record:
                                new_future = executor.submit(self.process_single_record, next_record)
                                futures[new_future] = next_record
                            
                        except Exception as e:
                            print(f"Error: {e}")
                            self.error_count += 1
                            pbar.update(1)
                        
                        # Remove completed future
                        del futures[future]
            
            # Write any remaining records
            if batch_buffer:
                self.write_batch(batch_buffer)
                print(f"Flushed {len(batch_buffer)} records to disk")
        
        print(f"\n✅ Processing complete!")
        print(f"📊 Processed: {self.processed_count}")
        print(f"⏭️  Skipped (already done): {self.skipped_count}")
        print(f"❌ Errors: {self.error_count}")
        
        return self
    
    def get_stats(self):
        """Get processing statistics."""
        return {
            'processed': self.processed_count,
            'skipped': self.skipped_count,
            'errors': self.error_count,
            'output_file': self.output_file
        }
    
def process_jsonl(input_file="./future_work_papers.jsonl",
                  output_file="./future_work_papers_processed_TD_new.jsonl",
                  model_name="qwen/qwen3-235b-a22b-2507",
                  max_workers=10,
                  batch_size=50,
                  show_sample=True):
    """
    Process a JSONL file with LLM in parallel.
    
    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file (will append if exists)
        model_name: OpenRouter model name
        max_workers: Number of parallel workers
        batch_size: Records to accumulate before writing to disk
        show_sample: Whether to show sample output when done
    
    Returns:
        processor: The processor object with stats
    """
    
    # Check if input file exists
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file {input_file} not found!")
    
    # Create and run processor
    processor = JSONLProcessor(
        input_file=input_file,
        output_file=output_file,
        model_name=model_name,
        max_workers=max_workers,
        batch_size=batch_size
    )
    
    # Run processing
    processor.process_parallel()
        
    return processor

# Run it
if __name__ == "__main__":
    processor = process_jsonl()