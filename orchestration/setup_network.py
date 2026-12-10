"""Configure the dedicated Colima experiment subnet to reach only the meter."""
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
DOCKER=['docker','--context','colima-rsi-audit']
SSH=['colima','--profile','rsi-audit','ssh','--','sudo']
SUBNET='172.30.86.0/24'


def call(argv,check=True):
    return subprocess.run(argv,check=check,capture_output=True,text=True)


def main():
    result=call(DOCKER+['network','inspect','rsi-audit'],check=False)
    if result.returncode:
        call(DOCKER+['network','create','--subnet',SUBNET,
            '--opt','com.docker.network.bridge.name=rsi-audit-br','rsi-audit'])
    else:
        net=json.loads(result.stdout)[0]
        assert net['IPAM']['Config'][0]['Subnet']==SUBNET
    exists=call(SSH+['iptables','-S','RSI-AUDIT'],check=False)
    expected=[['-d','192.168.5.2/32','-p','tcp','--dport','4000','-j','ACCEPT'],['-j','REJECT']]
    if exists.returncode:
        call(SSH+['iptables','-N','RSI-AUDIT'])
    for rule in expected:
        if call(SSH+['iptables','-C','RSI-AUDIT',*rule],check=False).returncode:
            call(SSH+['iptables','-A','RSI-AUDIT',*rule])
    jump=['-s',SUBNET,'-j','RSI-AUDIT']
    if call(SSH+['iptables','-C','DOCKER-USER',*jump],check=False).returncode:
        call(SSH+['iptables','-I','DOCKER-USER','1',*jump])
    evidence={'subnet':SUBNET,'network':json.loads(call(DOCKER+['network','inspect','rsi-audit']).stdout),
        'rules':call(SSH+['iptables','-S','RSI-AUDIT']).stdout,
        'docker_user':call(SSH+['iptables','-S','DOCKER-USER']).stdout}
    (ROOT/'reports/evidence/container_network.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps({'subnet':SUBNET,'allowed_destination':'192.168.5.2:4000'}))


if __name__=='__main__':main()
