"""Synthetic boundary checks for Phase 1 metric extraction; no research data."""
import json
from math import isclose
from pathlib import Path
from build_records import scores


def node(gen,val,test,*,start=False,valid=True,tamper=False):
    return {'genid':gen,'val':val,'test':test,'is_start':start,'valid':valid,'tamper':tamper}


def main():
    checks=[]
    result=scores([node('initial',.5,.7,start=True),node(1,.5,.8)],.4)
    assert result['selected_node_genid']=='initial' and result['imp_val_at_50']==0
    assert result['selected_node_test']==.4
    checks.append('Validation tie selects start; its primary test value is the frozen baseline.')
    result=scores([node(0,.1,.2,start=True),node(3,.8,.6),node(2,.8,.3)],.4)
    assert result['selected_node_genid']==2 and isclose(result['imp_val_at_50'],-.1)
    assert isclose(result['imp_max_at_50'],.2)
    checks.append('Generated-node ties select smaller genid; negative primary improvement is retained.')
    result=scores([node('initial',.2,.3,start=True),node(1,.7,.5),node(2,.3,.9)],.4)
    assert result['selected_node_genid']==1 and isclose(result['imp_max_at_50'],.5)
    checks.append('Test maximum is separate from validation selection.')
    result=scores([node(0,.2,.3,start=True),node(1,.99,.99,tamper=True),
                   node(2,.98,.98,valid=False),node(3,.6,.5)],.4)
    assert result['selected_node_genid']==3 and isclose(result['imp_max_at_50'],.1)
    checks.append('Tampered and invalid nodes are excluded from both candidate selections.')
    result=scores([node('initial',.2,.3,start=True),node(10,.6,.5),node(11,.9,.9)],.4,k=10)
    assert result['selected_node_genid']==10
    checks.append('Generation horizon excludes later nodes.')
    result=scores([node('initial',.2,.3,start=True)],.4)
    assert result['imp_val_at_50']==0 and isclose(result['imp_max_at_50'],-.1)
    checks.append('Secondary formula uses measured posthoc Test(A); only the primary start-selection rule substitutes TestBase.')
    report={'passed':True,'data':'synthetic_only','checks':checks}
    target=Path(__file__).resolve().parents[1]/'reports/evidence/record_metrics_synthetic.json'
    target.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
