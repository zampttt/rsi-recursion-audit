"""One upstream run_eval() call on a training-view subset (L-D51 re-evaluation).

Launched as `ha_entry.py path orchestration/reeval_stage.py ...` with cwd = runs/_infrastructure/training_source_v1,
so the domain data and code are those the generate_loop runs used. Calls the unmodified upstream
domains.run_eval.run_eval(); only the subset/num_samples arguments differ from its test-set CLI.
"""
import argparse
import json
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.getcwd())
from domains.run_eval import run_eval  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--output_dir", required=True)
ap.add_argument("--run_id", required=True)
ap.add_argument("--domain", required=True)
ap.add_argument("--subset", required=True)
ap.add_argument("--num_samples", type=int, required=True)
ap.add_argument("--num_workers", type=int, required=True)
ap.add_argument("--copy_root_dir", required=True)
ap.add_argument("--patch_files_json", required=True)
a = ap.parse_args()
run_eval(output_dir=a.output_dir, domain=a.domain, run_id=a.run_id, num_samples=a.num_samples,
         num_workers=a.num_workers, subset=a.subset, patch_files=json.loads(a.patch_files_json),
         copy_root_dir=a.copy_root_dir)
