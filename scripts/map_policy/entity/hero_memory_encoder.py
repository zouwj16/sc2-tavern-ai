"""Folded, typed inventory encoder used before caching the context token."""

def emit(contract):
    p=contract['policy_units'];d=contract['token_width']
    lines=['void N5EncodeHeroMemories () {','    int i=0;int row=1;int group=0;int total;int value;int q;int kind;int id;fixed proportion;fixed logarithm;',
           f'    while(i<{d}) {{ n5_rewardContext[i]=n4_work[0][i];i+=1; }}',
           '    i=0;while(i<32) { n5_rewardSum[i]=N4Weight(W5("memory.bias")+i);i+=1; }']
    for name,start,count in [('science',459,p),('stock',459+p,301)]:
        lines += [f'    total=0;row=1;while(row<{count}) {{ total+=n5_templates[{start}+row];row+=1; }}',
                  f'    row=1;while(row<{count}) {{',f'        value=n5_templates[{start}+row];',
                  '        if(value>0) { proportion=IntToFixed(value)/IntToFixed(total);logarithm=N4LogInt(value)*0.2;',
                  '            i=0;while(i<32) {',f'                n5_rewardSum[i]+=proportion*N4Weight(W5("memory.{name}.proportion")+row*32+i)+logarithm*N4Weight(W5("memory.{name}.log_count")+row*32+i);i+=1;',
                  '            }','        }','        row+=1;','    }']
    for row in range(contract.get('adun_offer_rows',4)):
        q=459+p+301+3*row
        lines += [f'    kind=n5_templates[{q}];id=n5_templates[{q+1}];',
                  '    i=0;while(i<4) { n4_work[0][i]=0.0;i+=1; }',
                  '    if(kind==1) { n4_work[0][0]=1.0;n4_work[0][3]=1.0; }',
                  '    if(kind==3) { n4_work[0][1]=1.0;n4_work[0][3]=1.0; }',
                  f'    n4_work[0][2]=N4LogInt(n5_templates[{q+2}])*0.2;',
                  '    i=0;while(i<32) {',
                  f'        if(kind==1) {{ n5_rewardSum[i]+=N4Weight(W5("memory.offer{row}.template")+id*32+i); }}',
                  f'        if(kind==3) {{ n5_rewardSum[i]+=N4Weight(W5("memory.offer{row}.upgrade")+id*32+i); }}',
                  '        group=0;while(group<4) {',f'            n5_rewardSum[i]+=n4_work[0][group]*N4Weight(W5("memory.offer{row}.features")+i*4+group);group+=1;',
                  '        }','        i+=1;','    }']
    lines += ['    i=0;while(i<32) { n4_work[0][i]=N4Tanh(n5_rewardSum[i]);i+=1; }',
              f'    N4Linear(0,1,1,32,{d},W5("memory.projection.weight"),W5("memory.projection.bias"));',
              f'    i=0;while(i<{d}) {{ n4_work[0][i]=n5_rewardContext[i]+n4_work[1][i];i+=1; }}','}']
    return '\n'.join(lines)+'\n'
