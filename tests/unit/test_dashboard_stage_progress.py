import json

from sc2shop.rl.dashboard import Data
from sc2shop.rl.dashboard_history import HistoryStore
from sc2shop.rl.dashboard_transport import ChartTransport
from tests.unit.test_dashboard_history import run,write
from tests.unit.test_dashboard_transport import unpack


def test_stage_origin_is_shared_by_charts_sidebar_live_and_evaluations(tmp_path):
    parent=run(tmp_path,'old',[99,100])
    child=run(tmp_path,'new',[101,102],resume=str(parent/'latest.pt'))
    launch=dict(separate_curve=True,fresh_initialization=False,initial_update=100,
                initial_steps=1600,source_checkpoint=str(parent/'latest.pt'))
    write(child/'launch.json',launch)
    evaluations=[dict(update=u,steps=u*16,suite='full',status='complete',
                      statistics=dict(mean=42,n=1)) for u in [100,101]]
    (child/'evaluations.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in evaluations))
    original=(child/'metrics.jsonl').read_bytes()
    store=HistoryStore(tmp_path)
    sidebar=next(x for x in store.runs() if x['name']=='new')
    assert (sidebar['steps'],sidebar['update'],sidebar['total_steps'])==(32,2,1632)
    payload=store.compare(['new'],chart=True);t=payload['trajectories'][0]
    assert t['members']==['new']
    assert [(x['steps'],x['update']) for x in t['metrics']]==[(16,1),(32,2)]
    assert [(x['steps'],x['update']) for x in t['evaluations']]==[(0,0),(16,1)]
    assert t['status']['steps']==32 and t['history_coverage']['full']['first_step']==0
    live=Data(tmp_path).live(['new'])['runs'][0]['status']
    assert live['steps']==32 and live['update']==2
    transport=ChartTransport();encoded=transport.encode(payload,{})['trajectories'][0]
    assert unpack(encoded['evaluations'])[0]['steps']==0
    # A new process session keeps the stage's original zero point.
    write(child/'status.json',dict(phase='sampling',steps=1648,update=103,session_started=999))
    assert Data(tmp_path).live(['new'])['runs'][0]['status']['steps']==48
    assert (child/'metrics.jsonl').read_bytes()==original
    assert json.loads((child/'launch.json').read_text())==launch


def test_changing_origin_invalidates_incremental_chart_records(tmp_path):
    path=run(tmp_path,'new',[101,102]);store=HistoryStore(tmp_path);transport=ChartTransport()
    write(path/'launch.json',dict(separate_curve=True,initial_steps=1600,initial_update=100))
    first=transport.encode(store.compare(['new'],chart=True),{})['trajectories'][0]
    write(path/'launch.json',dict(separate_curve=True,initial_steps=1584,initial_update=99))
    second=transport.encode(store.compare(['new'],chart=True),{'new':first['cursor']})['trajectories'][0]
    assert [x['steps'] for x in unpack(second['metrics'])]==[32,48]
