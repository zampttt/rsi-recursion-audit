"""Execute the upstream setup_initial.sh IMO train/val commands in Docker."""
import json
from pathlib import Path
import shutil
import docker
import yaml
from utils.docker_utils import build_container, cleanup_container, setup_logger
from utils.gl_utils import setup_initial_gen

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'external/HyperAgents'


def main():
    cfg=yaml.safe_load((ROOT/'configs/study1a.yaml').read_text())
    phase=yaml.safe_load((ROOT/'configs/phase0.yaml').read_text())['initial_evaluation']
    assert phase['splits']==['train','val']
    directory=ROOT/'runs'/phase['run_id']
    setup_logger(str(directory/'initial_eval.log'))
    worktree,_=setup_initial_gen(str(directory/'initial_worktree'),[cfg['domain']],
        copy_eval=False,optimize_option=cfg['optimize_option'],run_baseline=cfg['run_baseline'])
    client=docker.DockerClient()
    container=build_container(client,worktree,'hyperagents',
                              'hyperagents-initial-eval',domains=[cfg['domain']])
    if container is None:raise RuntimeError('Initial evaluation container unavailable')
    result=[]
    try:
        for split in phase['splits']:
            run_id=f'initial_{cfg["domain"]}_filtered_100_{split}_0'
            target=SOURCE/'outputs'/run_id
            if target.exists():raise FileExistsError(target)
            commands=[['python','-m','domains.harness','--domain',cfg['domain'],
                '--run_id',run_id,'--subset',f'_filtered_100_{split}',
                '--num_samples',str(phase['num_samples']),'--num_workers',str(phase['num_workers'])],
                ['python','-m','domains.report','--domain',cfg['domain'],'--dname','./outputs/'+run_id]]
            for command in commands:
                response=container.exec_run(command,workdir='/hyperagents')
                with (directory/(split+'.log')).open('ab') as f:f.write(response.output)
                if response.exit_code:raise RuntimeError(f'{split} command failed: '+str(command))
            shutil.copytree(Path(worktree)/'outputs'/run_id,target)
            result.append({'split':split,'report':str(target/'report.json'),'commands':commands})
        (directory/'completion.json').write_text(json.dumps(result,indent=2)+'\n')
    finally:
        cleanup_container(container)


if __name__=='__main__':main()
