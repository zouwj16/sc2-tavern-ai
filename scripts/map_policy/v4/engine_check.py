"""Own one isolated SC2 client and collect fresh embedded-model diagnostics."""
import argparse
import json
import os
import re
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET


def bank_sections(path):
    root = ET.fromstring(path.read_bytes())
    return {s.get('name'): {k.get('name'): next(iter(k[0].attrib.values())) for k in s} for s in root}


def all_computers_model_controlled(data,computers,first_seat=2):
    return all(int(data.get('model_actions',{}).get(str(seat),'0'))>0
               and data.get('blocked',{}).get(str(seat))=='0'
               and data.get('original_ai_turns',{}).get(str(seat))=='0'
               for seat in range(first_seat,first_seat+computers))


def original_ai_recovered(data,computers,first_seat,reason):
    return bool(reason) and data.get('status',{}).get('stage')=='2' and all(
        reason in data.get('fallback',{}).get(str(seat),'')
        and data.get('blocked',{}).get(str(seat))=='1'
        and int(data.get('original_ai_turns',{}).get(str(seat),'0'))>0
        and int(data.get('model_actions',{}).get(str(seat),'0'))==0
        for seat in range(first_seat,first_seat+computers))


def timing_summary(values,frames):
    ordered=sorted(values)
    return dict(count=len(ordered),median=ordered[len(ordered)//2],
                p95=ordered[min(len(ordered)-1,int(len(ordered)*.95))],maximum=max(ordered),
                simulation_frames_per_sample=frames)


def main():
    import websocket
    from s2clientprotocol import sc2api_pb2 as sc
    from s2clientprotocol import common_pb2 as common
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--map', type=Path, required=True)
    p.add_argument('--game', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port', type=int, default=18769)
    p.add_argument('--bank-name',default='SC2NNV4')
    p.add_argument('--seconds', type=int, default=600)
    p.add_argument('--initialization-timeout',type=int,default=0,help='Fail if no fresh diagnostic bank appears within this many seconds after joining')
    p.add_argument('--live', action='store_true')
    p.add_argument('--strict-model',action='store_true',help='Require every computer seat to act through the model without a permanent fallback')
    p.add_argument('--ready-only', action='store_true', help='Check the final normal map boots and loads all embedded weights')
    p.add_argument('--first-model-actions',action='store_true',help='Stop after every computer has made a neural action with no native shopping or fallback')
    p.add_argument('--expect-fallback',help='Separate fault map: stop after the expected error releases each computer and native shopping actually resumes')
    p.add_argument('--computers', type=int, default=1)
    p.add_argument('--observer-seat',action='store_true',help='Eight computers in slots 1..8, native map OB participant in slot 9; use an observer-selfplay map')
    p.add_argument('--seed', type=int, default=20261018)
    p.add_argument('--window-guard',type=Path,help='Prebuilt test-only UI guard; otherwise compile the bundled source')
    p.add_argument('--step-frames',type=int,default=16)
    p.add_argument('--profile-steps',action='store_true',help='Measure only the owned client CPU and API-step wall time')
    p.add_argument('--timing-bank-name',help='Read profiling labels from a separate small Bank')
    p.add_argument('--fixture-step-only',action='store_true',help='Numerical fixtures: omit unused raw observations from timing windows')
    p.add_argument('--cpu-affinity',type=lambda x:int(x,0),help='Optional logical CPU bitmask for the owned test process only')
    p.add_argument('--layout-only',action='store_true',help='Read the native eight-player shopping/combat header without screenshots')
    p.add_argument('--lobby-native',choices=['manual','unsupported'],help='Verify native shopping and zero model actions for an excluded lobby case')
    p.add_argument('--require-ai-badge',action='store_true',help='Layout-only: verify the native combat frame image was replaced while its 80px control existed')
    p.add_argument('--native-only',action='store_true',help='Verify first native shopping actions, no neural actions and no added badges')
    p.add_argument('--badge-fallback',action='store_true',help='Verify release after applied AI frame and neural action, then native AI and exact native frame restoration')
    p.add_argument('--departure-takeover',action='store_true',help='Verify one native human departure callback, neural action/frame, and native recovery')
    args = p.parse_args()
    if args.expect_fallback and any((args.live,args.strict_model,args.ready_only,args.observer_seat,
                                    args.layout_only,args.lobby_native,args.native_only,args.badge_fallback,args.departure_takeover)):
        p.error('expected fallback is a separate fault-recovery completion mode')
    if not args.map.is_file():p.error('test map does not exist: '+str(args.map))
    if args.departure_takeover and (args.computers!=7 or args.live or args.strict_model or args.ready_only
                                   or args.layout_only or args.lobby_native or args.native_only or args.badge_fallback or args.observer_seat):
        p.error('departure takeover is a separate seven-computer selfplay completion mode')
    if args.observer_seat:
        if args.computers != 8 or (args.live and not args.strict_model):
            p.error('observer-seat requires eight computers; full-game checks also require strict model coverage')
        if args.ready_only or args.layout_only or args.lobby_native or args.native_only or args.badge_fallback:
            p.error('observer-seat is a separate full-game completion mode')
    elif not 1 <= args.computers <= 7:
        p.error('computers must be 1..7, or eight with observer-seat')
    first_seat = 1 if args.observer_seat else 2
    if not 1<=args.step_frames<=16:
        p.error('step frames must be 1..16')
    if args.layout_only and (args.live or args.strict_model or args.ready_only or args.computers!=7):
        p.error('layout-only needs seven computers and no other completion mode')
    if args.lobby_native and (args.live or args.strict_model or args.ready_only or args.layout_only or args.native_only or args.badge_fallback):
        p.error('lobby-native is an independent completion check')
    if args.require_ai_badge and not args.layout_only:
        p.error('badge completion requires layout-only')
    if args.native_only and (args.live or args.strict_model or args.ready_only or args.layout_only):
        p.error('native-only is a separate completion mode')
    if args.badge_fallback and (args.live or args.strict_model or args.ready_only or args.layout_only or args.native_only):
        p.error('badge fallback is a separate completion mode')
    if not re.fullmatch(r'[A-Za-z0-9]{1,48}',args.bank_name):
        p.error('bank name must be alphanumeric; SC2 removes punctuation from bank filenames')
    if args.live and args.ready_only:
        p.error('Choose either a full game or a boot-only check')
    if args.first_model_actions and any((args.live,args.strict_model,args.ready_only,args.expect_fallback,
            args.layout_only,args.lobby_native,args.native_only,args.badge_fallback,args.departure_takeover)):
        p.error('First model actions is a separate completion mode')
    if args.strict_model and not args.live:
        p.error('Strict model coverage requires a full-game check')
    if args.timing_bank_name and (not re.fullmatch(r'[A-Za-z0-9]{1,48}',args.timing_bank_name) or args.timing_bank_name==args.bank_name):
        p.error('Timing Bank needs a distinct alphanumeric name')
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(map=str(args.map.resolve()), passed=False, events=[], computers=args.computers, seed=args.seed,
                  check='departure-takeover' if args.departure_takeover else 'lobby-native-'+args.lobby_native if args.lobby_native else 'badge-fallback' if args.badge_fallback else 'native-only' if args.native_only else 'header-layout' if args.layout_only else 'boot-only' if args.ready_only else 'full-game' if args.live else 'fixtures')
    report['computer_seats'] = list(range(first_seat,first_seat+args.computers))
    if args.first_model_actions:report['check']='first-model-actions'
    if args.fixture_step_only and report['check']!='fixtures':p.error('Step-only is restricted to numerical fixtures')
    report['fixture_step_only']=args.fixture_step_only
    if args.expect_fallback:
        report['check']='fallback-recovery'
        report['expected_fallback']=args.expect_fallback
    report['native_observer_seat'] = 9 if args.observer_seat else None
    started = time.time()
    bank = Path.home() / ('Documents/StarCraft II/Banks/'+args.bank_name+'.SC2Bank')
    report['diagnostic_bank']=args.bank_name
    timing_bank=bank.with_name(args.timing_bank_name+'.SC2Bank') if args.timing_bank_name else None
    report['timing_bank']=args.timing_bank_name
    socket = None
    process = None
    bank_lease = None
    timing_bank_lease = None
    step_times = []
    profile=[]
    active_label=''
    log = (args.output / 'client.log').open('wb')
    try:
        from bank_lease import BankLease
        bank_lease = BankLease(bank).acquire()
        if timing_bank is not None:timing_bank_lease=BankLease(timing_bank).acquire()
        # Do not attach to, quit or terminate any pre-existing SC2 instance.
        from windows_client import GuardedProcess, listener_owners
        if listener_owners(args.port):
            raise RuntimeError('Test port is already in use')
        executable = args.game / 'Versions/Base98370/SC2_x64.exe'
        guard=args.window_guard
        if guard is None:
            guard=args.output/'window-guard.dll'
            compiled=subprocess.run(['C:/mingw64/bin/gcc.exe','-shared','-O2','-Wall','-Wno-unused-parameter','-Wno-cast-function-type',
                                     str(Path(__file__).with_name('window_guard.c')),'-o',str(guard.resolve()),'-luser32','-static-libgcc'],
                                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            if compiled.returncode: raise RuntimeError('Cannot build quiet test launcher: '+compiled.stdout.decode('utf8',errors='replace'))
        process = GuardedProcess([str(executable), '-listen', '127.0.0.1', '-port', str(args.port),
                                    '-dataDir', str(args.game), '-displayMode', '0',
                                    '-windowwidth', '1024', '-windowheight', '768'],
                                   cwd=args.game / 'Support64',port=args.port,guard=guard,cpu_affinity=args.cpu_affinity)
        report['owned_pid'] = process.pid
        report['cpu_affinity'] = args.cpu_affinity
        report['test_ui_guard_sha256'] = process.guard_sha256
        report['user_desktop_activated'] = False
        deadline = time.monotonic() + 55
        while socket is None:
            if process.poll() is not None:
                raise RuntimeError('Test client exited before connection')
            try:
                owners=listener_owners(args.port)
                if owners and owners!={process.pid}:raise RuntimeError('API listener is not owned by this test')
                if not owners:raise OSError('Owned API listener is not ready')
                candidate=websocket.create_connection(f'ws://127.0.0.1:{args.port}/sc2api', timeout=10)
                if listener_owners(args.port)!={process.pid}:
                    candidate.close()
                    raise RuntimeError('API listener ownership changed during connection')
                socket=candidate
            except (OSError, websocket.WebSocketException):
                if time.monotonic() > deadline:
                    raise
                time.sleep(.5)
        socket.settimeout(120)
        def call(request):
            socket.send(request.SerializeToString(), opcode=websocket.ABNF.OPCODE_BINARY)
            response = sc.Response()
            response.ParseFromString(socket.recv())
            if response.error:
                raise RuntimeError(str(response.error))
            return response
        call(sc.Request(ping=sc.RequestPing()))
        report['api_stage']='creating_game'
        (args.output/'progress.json').write_text(json.dumps(report,indent=2),'utf8')
        create = sc.RequestCreateGame(realtime=False, random_seed=args.seed)
        create.local_map.map_path = str(args.map.resolve())
        if not args.observer_seat:
            create.player_setup.add(type=sc.Participant)
        for _ in range(args.computers):
            create.player_setup.add(type=sc.Computer, race=common.Terran, difficulty=sc.Easy)
        if args.observer_seat:
            create.player_setup.add(type=sc.Participant)
        response = call(sc.Request(create_game=create))
        report['create'] = str(response)
        report['api_stage']='joining_game'
        (args.output/'progress.json').write_text(json.dumps(report,indent=2),'utf8')
        if response.create_game.HasField('error'):
            raise RuntimeError('Map creation failed: ' + str(response))
        join = sc.RequestJoinGame(race=common.Terran)
        # Native OB slot 9 has no army. Avoid raw observations for that seat;
        # the engine's step reply and the observer-owned bank supply diagnostics.
        join.options.raw = not (args.observer_seat or args.fixture_step_only)
        response = call(sc.Request(join_game=join))
        report['join'] = str(response)
        (args.output / 'progress.json').write_text(json.dumps(report,indent=2),'utf8')
        if response.join_game.HasField('error'):
            raise RuntimeError('Map join failed: ' + str(response))
        if args.observer_seat and response.join_game.player_id != 9:
            raise RuntimeError('Expected the separate native map OB seat 9')
        previous = None
        joined_at=time.monotonic()
        while time.time() - started < args.seconds:
            if args.initialization_timeout and time.monotonic()-joined_at>args.initialization_timeout and not (bank.exists() and bank.stat().st_mtime>=started):
                raise RuntimeError('Map joined but model initialization produced no fresh diagnostic bank')
            before_cpu=process.cpu_seconds() if args.profile_steps else 0.0
            before_step = time.monotonic()
            step = call(sc.Request(step=sc.RequestStep(count=args.step_frames)))
            if args.observer_seat or args.fixture_step_only:
                game_loop = step.step.simulation_loop
            else:
                observation = call(sc.Request(observation=sc.RequestObservation()))
                game_loop = observation.observation.observation.game_loop
            elapsed=time.monotonic()-before_step
            step_times.append(elapsed)
            if args.profile_steps:
                profile.append(dict(label=active_label,wall_seconds=elapsed,
                                    cpu_seconds=process.cpu_seconds()-before_cpu,
                                    game_loop=game_loop))
            if process.poll() is not None:
                raise RuntimeError('Test client exited')
            if timing_bank is not None and timing_bank.exists() and timing_bank.stat().st_mtime>=started:
                try:active_label=bank_sections(timing_bank).get('profile',{}).get('label','')
                except ET.ParseError:pass
            if bank.exists() and bank.stat().st_mtime >= started:
                try:
                    data = bank_sections(bank)
                except ET.ParseError:
                    continue
                status = data.get('status', {})
                if args.expect_fallback and original_ai_recovered(data,args.computers,first_seat,args.expect_fallback):
                    report['passed']=True
                    report['bank']=data
                    (args.output/'SC2NNV4.SC2Bank').write_bytes(bank.read_bytes())
                    break
                if args.departure_takeover and data.get('departure_test',{}).get('stage')=='3':
                    result=data['departure_test']
                    report['passed']=(status.get('stage')=='2' and all(result.get(k)=='1' for k in
                        ('battle_pending','frame_applied','frame_hidden_after_release','native_resumed','quota_retained'))
                        and int(result.get('neural_actions','0'))>0
                        and data.get('blocked',{}).get('1')=='1'
                        and data.get('lobby',{}).get('departure_owner')=='1'
                        and data.get('header_restored',{}).get('1')=='1')
                    report['bank']=data
                    (args.output/'SC2NNV4.SC2Bank').write_bytes(bank.read_bytes())
                    break
                if args.lobby_native and all(int(data.get('original_ai_turns',{}).get(str(seat),'0'))>0 for seat in range(2,args.computers+2)):
                    expected='0' if args.lobby_native=='manual' else '1'
                    report['passed']=(status.get('stage')=='2' and not status.get('error')
                        and data.get('lobby',{}).get('automatic')==expected
                        and all(int(value)==0 for value in data.get('model_actions',{}).values())
                        and all(data.get('lobby',{}).get('offered_'+str(seat))=='0' for seat in range(2,args.computers+2)))
                    report['bank']=data
                    (args.output/'SC2NNV4.SC2Bank').write_bytes(bank.read_bytes())
                    break
                if timing_bank is None:active_label=data.get('profile',{}).get('label','')
                if args.badge_fallback and all(data.get('badge_before_release',{}).get(str(seat))=='1' and int(data.get('original_ai_turns',{}).get(str(seat),'0'))>0 for seat in range(2,args.computers+2)):
                    report['passed']=status.get('stage')=='2' and all(int(data.get('model_actions',{}).get(str(seat),'0'))>0
                        and data.get('badge_0_'+str(seat),{}).get('visible')=='0'
                        and int(data.get('badge_0_'+str(seat),{}).get('width','0'))>0
                        and data.get('header_restored',{}).get(str(seat))=='1'
                        and data.get('badge_0_'+str(seat),{}).get('image') in ('ui_avatar_frame.tga','ui_avatar_frame_red.tga','Frame_Blue.tga')
                        and data.get('badge_0_'+str(seat),{}).get('mask','')==data.get('badge_0_'+str(seat),{}).get('original_mask','')
                        for seat in range(2,args.computers+2))
                    report['bank']=data
                    (args.output/'SC2NNV4.SC2Bank').write_bytes(bank.read_bytes())
                    break
                if args.native_only and all(int(data.get('original_ai_turns',{}).get(str(seat),'0'))>0 for seat in range(2,args.computers+2)):
                    report['passed']=status.get('stage')=='2' and all(int(value)==0 for value in data.get('model_actions',{}).values()) and all(data.get('header_probe',{}).get('badges_'+str(kind))=='0' for kind in range(2))
                    report['bank']=data
                    (args.output/'SC2NNV4.SC2Bank').write_bytes(bank.read_bytes())
                    break
                if args.layout_only and data.get('header_probe',{}).get('shopping')=='1' and data.get('header_probe',{}).get('combat')=='1' and (not args.require_ai_badge or int(data.get('header_probe',{}).get('combat_applied','0'))>=1):
                    report['passed']=status.get('stage')=='2' and not status.get('error')
                    report['bank']=data
                    (args.output/'SC2NNV4.SC2Bank').write_bytes(bank.read_bytes())
                    break
                if args.live:
                    status = dict(status, **data.get('match', {}))
                if args.strict_model or args.first_model_actions:
                    blocked=[str(seat) for seat in range(first_seat,first_seat+args.computers) if data.get('blocked',{}).get(str(seat))=='1']
                    if blocked:
                        report['bank']=data
                        raise RuntimeError('Computer controller fell back: '+str({seat:data.get('fallback',{}).get(seat) for seat in blocked}))
                if args.first_model_actions and status.get('stage')=='2' and all_computers_model_controlled(data,args.computers,first_seat):
                    report['passed']=True;report['bank']=data
                    (args.output/'SC2NNV4.SC2Bank').write_bytes(bank.read_bytes())
                    break
                current = (status.get('stage'), status.get('completed'), status.get('error'), status.get('round'), status.get('phase'))
                if current != previous:
                    print(json.dumps(status), flush=True)
                    report['events'].append(dict(wall_seconds=time.time()-started, **status))
                    (args.output / 'progress.json').write_text(json.dumps(report, indent=2), 'utf8')
                    previous = current
                if status.get('stage') in ('6', '-1') or (args.ready_only and status.get('stage') == '2'):
                    report['passed'] = status.get('stage') in ('2', '6') and not status.get('error')
                    report['bank'] = data
                    (args.output / 'SC2NNV4.SC2Bank').write_bytes(bank.read_bytes())
                    break
                if args.live and status.get('finished') == '1':
                    report['passed'] = any(int(v) > 0 for v in data.get('rank', {}).values())
                    if args.strict_model:
                        report['passed'] = report['passed'] and all_computers_model_controlled(data,args.computers,first_seat)
                    report['bank'] = data
                    (args.output / 'SC2NNV4.SC2Bank').write_bytes(bank.read_bytes())
                    break
        if not report['passed']:
            raise RuntimeError('Embedded model did not complete successfully')
    except Exception as error:
        report['error'] = str(error)
        if bank_lease is not None and bank_lease.handle is not None and bank.exists() and bank.stat().st_mtime >= started:
            try:
                report['bank'] = bank_sections(bank)
                (args.output / 'SC2NNV4.SC2Bank').write_bytes(bank.read_bytes())
                if (args.live and 'Game has already ended' in str(error)
                        and report['bank'].get('match', {}).get('finished') == '1'
                        and any(int(v) == 1 for v in report['bank'].get('rank', {}).values())
                        and (not args.strict_model or all_computers_model_controlled(report['bank'],args.computers,first_seat))):
                    report['passed'] = True
                    report['terminal_api_message'] = report.pop('error')
            except (OSError, ET.ParseError):
                pass
    finally:
        if socket is not None:
            try:
                socket.settimeout(5)
                socket.send(sc.Request(quit=sc.RequestQuit()).SerializeToString(), opcode=websocket.ABNF.OPCODE_BINARY)
                socket.recv()
            except Exception:
                pass
            socket.close()
        if process is not None:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=10)
            process.close()
        if bank_lease is not None:
            bank_lease.close()
        if timing_bank_lease is not None:
            timing_bank_lease.close()
        log.close()
        report['wall_seconds'] = time.time()-started
        if step_times:
            report['step_wall_seconds']=timing_summary(step_times,args.step_frames)
        if profile:
            report['step_cpu_seconds']=timing_summary([v['cpu_seconds'] for v in profile],args.step_frames)
            (args.output/'step-profile.json').write_text(json.dumps(profile,indent=2),'utf8')
            grouped={}
            for row in profile:
                if row['label'].startswith(('case','warm')):
                    values=grouped.setdefault(row['label'],dict(label=row['label'],wall_seconds=0.,cpu_seconds=0.,steps=0,maximum_step_wall_seconds=0.))
                    for field in ('wall_seconds','cpu_seconds'):values[field]+=row[field]
                    values['steps']+=1;values['maximum_step_wall_seconds']=max(values['maximum_step_wall_seconds'],row['wall_seconds'])
            report['forward_profile']=list(grouped.values())
        (args.output / 'engine.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), 'utf8')
    print(json.dumps({k: v for k, v in report.items() if k not in ('events', 'bank','forward_profile')}, ensure_ascii=False), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
