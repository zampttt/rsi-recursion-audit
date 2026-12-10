"""Apply the reviewable Git-state workaround only after the user approves it."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'external/HyperAgents'
PIN='59a68f672dfb92c74aeb7e61535d776fb36e172d'
BRANCH='audit/pinned-59a68f6'


def git(*args):
    return subprocess.check_output(['git',*args],cwd=SOURCE)


def main():
    before_head=git('rev-parse','HEAD').decode().strip()
    assert before_head==PIN
    before_diff=git('diff','HEAD','--binary')
    subprocess.run(['git','switch','-c',BRANCH],cwd=SOURCE,check=True)
    after_head=git('rev-parse','HEAD').decode().strip()
    after_diff=git('diff','HEAD','--binary')
    assert after_head==PIN and before_diff==after_diff
    result={'before_commit':before_head,'after_commit':after_head,'branch':BRANCH,
            'tracked_diff_unchanged':before_diff==after_diff,
            'tracked_diff_sha256':hashlib.sha256(after_diff).hexdigest()}
    (ROOT/'reports/evidence/named_checkout.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
