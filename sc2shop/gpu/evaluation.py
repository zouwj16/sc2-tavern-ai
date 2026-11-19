"""Full batched CUDA evaluation, using the shared public measurement contract.

Transitions and policy inference stay on device. Only round-end states cross to
the reporting scorer; no observation conversion or CPU game stepping is needed.
"""
from sc2shop.rounds import TRAINING_ROUNDS
import ctypes as C
from contextlib import nullcontext
import time
import numpy as np


def device_options(profile):
    from .hero_scope import hero_mask
    live = profile['live_rules_effective']
    # Complex trained-policy worlds are substantially faster without sorting.
    return dict(unit_values=live.get('reward_values'), reward_parameters=live.get('reward_parameters'),
                buff_coefficients=live.get('buff_coefficients'),
                round_score_weights=(live.get('round_score_weights') or profile['round_score_weights']),
                scale=profile['scale'], turn_limit=profile['turn_action_limit'], freeze_end=profile['freeze_end_turn'],
                shaping=profile.get('shaping',True),
                unit_encoding=profile.get('gpu_observation_encoding','descriptors'), group_actions=False,
                policy_descriptors=profile.get('policy_descriptors'), hero_mask=hero_mask(profile),
                card_race_multipliers=live.get('card_race_multipliers'),card_multipliers=live.get('card_multipliers'))


class FullEvaluator:
    def __init__(self, device, build, profile):
        import torch
        from .diagnostics import Inspector
        from .runtime import StaticTables, TrainingRules
        from sc2shop.rl.live_environment import LiveTrainingEnv
        self.device = device
        self.episode_rounds = device.episode_rounds
        self.inspector = Inspector(device, build)
        self.native = LiveTrainingEnv(live_rules_effective=profile['live_rules_effective'],
            power_scoring_v7=True, power_auras_v8=True, early_tavern_bonuses=(0, 0, 0),
            freeze_end_turn=profile['freeze_end_turn'], turn_action_limit=profile['turn_action_limit'],
            round_score_weights=profile['round_score_weights'], weights=profile.get('weights'),
            scale=profile['scale'])
        self.native.reset(0)
        # CUDA currently uses the resolved scoring tables for both reward and
        # public evaluation. Match those tables, including live coefficients.
        n = self.native
        n.public_unit_values = n.power_unit_values
        n.live_public_reward_parameters = n.live_reward_parameters
        n.live_public_buff_coefficients = n.live_buff_coefficients
        n.live_public_flat_buff_coefficients = n.live_flat_buff_coefficients
        n.live_public_crowd_kinds = n.live_crowd_kinds
        self.snapshots = torch.empty_like(device.state)
        self.ended = torch.empty(device.batch, dtype=torch.int32, device=device.state.device)
        device.library.evaluate_step_batch.argtypes = [C.c_void_p, C.POINTER(StaticTables),
            C.POINTER(TrainingRules)] + [C.c_void_p]*4 + [C.c_int] + [C.c_void_p]*3
        device.library.evaluate_metrics_step_batch.argtypes = device.library.evaluate_step_batch.argtypes
        from sc2shop.native.race_power import unit_races
        races = unit_races()
        values = device.tables['reward_values']
        masks = torch.zeros((6, len(values)), device=values.device)
        for name, index in device.metadata.units.items():
            race = races[name]
            for r, label in enumerate(('protoss', 'zerg', 'terran', 'neutral'), 1):
                masks[r,index] = race == label
            masks[5,index] = race not in ('protoss', 'zerg', 'terran')
        self.race_values = masks * values
        self.reports = torch.empty((device.batch,self.episode_rounds,56), device=values.device)

    def run_device(self, cases, predict):
        """Keep all round/card/race measurement on device; transfer once."""
        import torch
        self.audit = dict(rounds=0, max_relative_score_error=0., score_failures=[])
        d = self.device
        recorder=getattr(self,'fault_recorder',None)
        operation=lambda name:recorder.operation(name,evaluation_step=tick) if recorder else nullcontext()
        tick=0
        d.reset(*(torch.as_tensor(x, device=d.state.device, dtype=dtype)
                  for x, dtype in zip(cases, (torch.int64, torch.int32, torch.int32))))
        started=time.perf_counter();tick=0
        while True:
            if recorder and tick%16==0:
                context=self.fault_checkpoint
                recorder.begin(context['updates'],evaluation_request_id=context['evaluation_request_id'],evaluation_step=tick)
                with operation('evaluation.boundary'):
                    recorder.capture(dict(context,worlds=d.state,evaluation_reports=self.reports))
                if recorder.mode=='boundary':
                    captured_actions=torch.empty((16,d.batch),dtype=torch.int64,device=d.state.device)
            with operation('evaluation.env.observe'):observation=d.observe()
            with operation('evaluation.policy.predict'):actions=predict(observation)[0].argmax(-1)
            if recorder:
                with operation('evaluation.action.capture'):
                    recorder.record_action(actions,tick%16,16)
                    if recorder.mode=='boundary':captured_actions[tick%16].copy_(actions)
            with operation('evaluation.env.advance'):
                d.library.evaluate_metrics_step_batch(d.state.data_ptr(),C.byref(d.arguments),C.byref(d.rules),
                    actions.data_ptr(),d.rewards.data_ptr(),d.dones.data_ptr(),d.metrics.data_ptr(),d.batch,
                    self.reports.data_ptr(),self.race_values.data_ptr(),d.stream())
            tick+=1
            if tick%16==0:
                with operation('evaluation.completion'):
                    done=bool(d.dones.all())
                    if recorder:
                        recorder.confirm('evaluation.block')
                        if recorder.mode=='boundary':recorder.record_rollout(captured_actions)
                if done:break
        d.check_vocabulary()
        actual_rounds=d.state.view(torch.int32)[:,self.inspector.layout['World']['round']//4]
        if not bool((actual_rounds==self.episode_rounds).all()):
            raise RuntimeError('Evaluation worlds did not finish at the requested terminal round')
        rows=self.reports.cpu().numpy();finished=time.perf_counter()
        episodes=self.decode(cases,rows,unit_compositions=self.final_unit_compositions())
        return episodes,dict(device=finished-started,reporting=time.perf_counter()-finished,total=time.perf_counter()-started)

    def final_unit_counts(self):
        """One small GPU gather at evaluation completion; no world download."""
        import torch
        layout=self.inspector.layout;world=layout['World'];card=layout['Card']
        values=self.device.state.view(torch.int32)
        offsets=world['board']+torch.arange(1,8,device=values.device)*card['size']
        present=values[:,(offsets+card['present'])//4]!=0
        counts=(values[:,(offsets+card['unit_count'])//4]*present).sum(1)
        heroes=values[:,world['hero']//4]
        counts+=values[:,world['temporary_count']//4]*((heroes==39)|(heroes==56))
        return counts.cpu().numpy()

    def final_unit_compositions(self):
        """Batch histogram on GPU; transfer counts, never full world buffers."""
        import torch
        layout=self.inspector.layout;world=layout['World'];card=layout['Card']
        state=self.device.state;ints=state.view(torch.int32);shorts=state.view(torch.int16)
        offsets=world['board']+torch.arange(1,8,device=state.device)*card['size']
        counts=ints[:,(offsets+card['unit_count'])//4]
        active=ints[:,(offsets+card['present'])//4]!=0
        positions=torch.arange(200,device=state.device)
        units=shorts[:,(offsets[:,None]+card['units'])//2+positions].long()
        mask=active[:,:,None] & (positions<counts[:,:,None])
        heroes=ints[:,world['hero']//4]
        temporary_positions=torch.arange(2000,device=state.device)
        temporary=shorts[:,world['temporary_units']//2+temporary_positions].long()
        temporary_mask=(temporary_positions<ints[:,world['temporary_count']//4,None]) & ((heroes==39)|(heroes==56))[:,None]
        ids=torch.cat((units.flatten(1),temporary),1)
        valid=torch.cat((mask.flatten(1),temporary_mask),1)
        histogram=torch.zeros((state.shape[0],max(self.inspector.units)+1),dtype=torch.int32,device=state.device)
        # Stale inactive entries may contain arbitrary bits; mask before indexing.
        histogram.scatter_add_(1,ids.masked_fill(~valid,0),valid.to(torch.int32))
        rows=histogram.cpu().numpy()
        return [{self.inspector.units[int(u)]:int(row[u]) for u in row.nonzero()[0]} for row in rows]

    def decode(self,cases,rows,unit_counts=None,unit_compositions=None):
        from sc2shop.native.heroes import NAMES
        from sc2shop.rl.evaluation_metrics import RoundMeasurements
        from sc2shop.rl.card_power_shares import PROTOCOL,RACE_PROTOCOL,RACE_ORDER
        from collections import defaultdict
        episodes=[]
        for i,rounds in enumerate(rows):
            item=RoundMeasurements(self.native, rounds=len(rounds));item.close()
            if unit_counts is not None:item.final_unit_count=int(unit_counts[i])
            if unit_compositions is not None:
                item.final_unit_composition=unit_compositions[i]
                item.final_unit_count=sum(unit_compositions[i].values())
            item.final={r+1:float(v[0]) for r,v in enumerate(rounds)}
            item.base={r+1:float(v[1]) for r,v in enumerate(rounds)}
            item.levels={r+1:int(v[2]) for r,v in enumerate(rounds)}
            item.race_power={r+1:v[3:6].astype(float).tolist() if v[7] else None for r,v in enumerate(rounds)}
            item.neutral_power={r+1:float(v[6]) if v[7] else None for r,v in enumerate(rounds)}
            final=rounds[-1];parts=defaultdict(float);races=np.zeros(4)
            for slot in range(8):
                if not final[48+slot]:continue
                template,display,behavior=map(int,(final[16+slot],final[24+slot],final[32+slot]))
                if template==-4:name='临时援军'
                elif template==-10:name='观察样本'
                elif template==-2:name='机械工厂'
                elif template==-1:name=self.native.rules.generated['egg']['name']
                elif behavior==4:name=self.native.rules.generated['queen']['name']
                else:name=('被感染的' if behavior==5 else '')+self.native.rules.templates[display].name
                value=float(final[8+slot]);parts[name]+=value;races[RACE_ORDER.index(int(final[40+slot]))]+=value
            total=sum(parts.values())
            item.final_cards=dict(protocol=PROTOCOL,total=float(final[0]),powers=dict(parts),
                shares={k:v/total for k,v in parts.items()} if total else None,
                race_protocol=RACE_PROTOCOL,race_shares=(races/races.sum()).tolist() if races.sum() else None)
            episodes.append(dict(seed=cases[0][i],hero=NAMES[cases[1][i]-1],
                packs=[p for p in range(1,13) if cases[2][i]&(1<<p)],entry_bonus=0.,tavern_bonus=0.,
                freeze_commitments=dict(created=0,fulfilled=0,unavailable=0),**item.episode()))
        return episodes

    def run(self, cases, predict, inspect=None, audit=False):
        if inspect is None and not audit:return self.run_device(cases,predict)
        import torch
        from sc2shop.native.heroes import NAMES
        from sc2shop.rl.evaluation_metrics import RoundMeasurements
        d = self.device
        d.reset(*(torch.as_tensor(x, device=d.state.device, dtype=dtype)
                  for x, dtype in zip(cases, (torch.int64, torch.int32, torch.int32))))
        measurements = []
        for _ in range(d.batch):
            item = RoundMeasurements(self.native, rounds=self.episode_rounds)
            item.close()
            measurements.append(item)
        times = dict(inference=0., environment=0., reporting=0.)
        self.audit = dict(rounds=0, max_relative_score_error=0., score_failures=[])
        started = time.perf_counter()
        while True:
            start = time.perf_counter()
            observation = d.observe()
            if inspect is not None:inspect(observation)
            logits = predict(observation)[0]
            actions = logits.argmax(-1)
            torch.cuda.synchronize()
            times['inference'] += time.perf_counter()-start
            start = time.perf_counter()
            d.library.evaluate_step_batch(d.state.data_ptr(), C.byref(d.arguments), C.byref(d.rules),
                actions.data_ptr(), d.rewards.data_ptr(), d.dones.data_ptr(), d.metrics.data_ptr(),
                d.batch, self.snapshots.data_ptr(), self.ended.data_ptr(), d.stream())
            ended = self.ended.cpu().numpy()
            done = d.dones.cpu().numpy()
            indices = np.flatnonzero(ended)
            rows = self.snapshots[indices].cpu().numpy()
            times['environment'] += time.perf_counter()-start
            start = time.perf_counter()
            for index, row in zip(indices, rows):
                self.inspector.load(row, self.native)
                measurements[index].record_round()
                # Preserve the actual device score, not a re-rounded CPU score.
                round_number = int(ended[index])
                offset = self.inspector.layout['World']['round_scores'] + (round_number % TRAINING_ROUNDS)*4
                actual = float(np.frombuffer(row, np.float32, 1, offset)[0])
                if audit:
                    expected = measurements[index].final[round_number]
                    relative = abs(actual-expected)/max(1., abs(expected))
                    self.audit['rounds'] += 1
                    self.audit['max_relative_score_error'] = max(self.audit['max_relative_score_error'], relative)
                    if abs(actual-expected) > max(.1, abs(expected)*2e-5):
                        self.audit['score_failures'].append(dict(world=int(index), round=round_number,
                            expected=expected, actual=actual))
                measurements[index].final[round_number] = actual
            times['reporting'] += time.perf_counter()-start
            if done.all():break
        episodes = [dict(seed=cases[0][i], hero=NAMES[cases[1][i]-1],
            packs=[p for p in range(1,13) if cases[2][i] & (1 << p)],
            entry_bonus=0., tavern_bonus=0., freeze_commitments=dict(created=0, fulfilled=0, unavailable=0),
            **item.episode()) for i, item in enumerate(measurements)]
        times['total'] = time.perf_counter()-started
        d.check_vocabulary()
        return episodes, times
