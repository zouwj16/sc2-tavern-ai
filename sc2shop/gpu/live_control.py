"""Low-frequency publication reads; no control work in the sampling loop."""
import copy
import json
import time
from pathlib import Path

from sc2shop.native.live_rules import empty_plan, normalize, effective, next_change_seconds
from sc2shop.native.rules import load_rules
from sc2shop.rl.training_control import PlanReader
from sc2shop.rl.monitoring import atomic_json, append_json

SUPPORTED=('lr','entropy','clip','target_kl','value_coef','max_grad_norm','gae_lambda','deadline',
           'evaluation_seconds','checkpoint_seconds','log_seconds','reference_kl_coef','reference_kl_decay_seconds')


def supported_plan(plan):
    """Hero sampling is configured at launch; reward tables support the normalized plan."""
    for layer in (plan['permanent'],*plan['temporary']):
        if layer.get('hero_probabilities'):raise ValueError('Configure hero_probabilities at launch')


def initial_plan(profile):
    if profile.get('initial_live_rules'):return copy.deepcopy(profile['initial_live_rules'])
    live=profile['live_rules_effective'];plan=empty_plan()
    plan['permanent'].update(card_pool_copies=live.get('pool_copies',{}),unit_values=live.get('reward_values',{}),
        reward_parameters=live.get('reward_parameters',{}),buff_coefficients=live.get('buff_coefficients',{}),
        round_score_weights=profile['round_score_weights'])
    for key in ('card_race_multipliers','card_multipliers'):
        if live.get(key):plan['permanent'][key]=dict(live[key])
    if 'banned_card_sales' in live:plan['permanent']['banned_card_sales']=list(live['banned_card_sales'])
    return plan


class LiveControl:
    def __init__(self,run,profile,trainer,saved=None,training_seconds=0.):
        self.run=Path(run);self.profile=profile;self.trainer=trainer;self.rules=load_rules()
        profile.setdefault('reference_kl_decay_seconds',0.)
        self.supported=SUPPORTED if profile.get('reference_kl_coef',0) else tuple(k for k in SUPPORTED if not k.startswith('reference_kl_'))
        saved=saved or {};self.base=copy.deepcopy(saved.get('base',profile))
        self.plan=normalize(saved.get('rules_plan',initial_plan(profile)),self.rules)
        self.control=PlanReader(run,saved.get('control_plan'))
        self.rule_path=self.run/'live_rules.json';self.stamp=None;self.next_poll=0.;self.next_change=None;self.next_change_seconds=None
        self.applied=None;self.error=None
        self.profile['live_rules_file']='live_rules.json'
        if not self.rule_path.exists():atomic_json(self.rule_path,self.plan)
        self.apply_parameters()
        self.sync(force=True,training_seconds=training_seconds)

    def apply_parameters(self):
        values=self.control.plan['parameters']
        if set(values)-set(self.supported):raise ValueError('Unsupported CUDA controls: '+str(set(values)-set(self.supported)))
        from sc2shop.rl.reference_policy import validate
        validate(dict(self.profile, **values))
        import jax.numpy as jnp
        self.profile.update({k:v for k,v in values.items() if k!='deadline'})
        # An explicit scalar override replaces its schedule, including on resume.
        for key in ('lr','entropy'):
            if key in values:self.profile[key+'_final']=values[key]
        p=self.profile;t=self.trainer
        p.setdefault('value_coef',.5);p.setdefault('max_grad_norm',.5)
        p.setdefault('target_kl',.03)
        t.learner.target_kl=jnp.asarray(p['target_kl'],dtype=jnp.float32)
        t.clip=p['clip'];t.entropy=p['entropy'];t.value_coef=p.get('value_coef',.5);t.lam=p['gae_lambda']
        t.learner.set_hyper(lr=p['lr'],clip=p['clip'],entropy=p['entropy'],value_coef=t.value_coef,max_grad_norm=p['max_grad_norm'],
                            **({'reference_kl_coef':p['reference_kl_coef']} if t.learner.reference_enabled else {}))

    def sync(self,force=False,training_seconds=0.):
        now=time.monotonic();update=self.trainer.updates
        due=(self.next_change is not None and update>=self.next_change) or (
            self.next_change_seconds is not None and training_seconds>=self.next_change_seconds)
        if not force and now<self.next_poll and not due:return
        changed=False
        if force or now>=self.next_poll:
            self.next_poll=now+5
            if self.control.refresh():
                self.apply_parameters();changed=True
                atomic_json(self.run/'training_control_status.json',dict(revision=self.control.plan['revision'],
                    supported=self.supported,applied_at=time.time(),parameters={k:self.profile.get(k) for k in self.supported if k!='deadline'},
                    deadline=self.control.plan['parameters'].get('deadline'),update=update,error=self.control.error))
                append_json(self.run/'training_control_events.jsonl',dict(update=update,time=time.time(),plan=self.control.plan))
            stat=self.rule_path.stat();stamp=(stat.st_mtime_ns,stat.st_size,stat.st_ino)
            if stamp!=self.stamp:
                self.stamp=stamp
                try:
                    plan=normalize(json.loads(self.rule_path.read_text('utf8')),self.rules);supported_plan(plan)
                    if plan['revision']<self.plan['revision'] or (plan['revision']==self.plan['revision'] and plan!=self.plan):
                        raise ValueError('Live rule revision must increase')
                    self.plan=plan;self.error=None
                except (ValueError,TypeError) as error:self.error=str(error)
                changed=True
        document,self.next_change=effective(self.plan,update,self.rules,training_seconds)
        self.next_change_seconds=next_change_seconds(self.plan,training_seconds)
        if document!=self.applied:
            previous=copy.deepcopy(self.profile)
            self.profile['live_rules_effective']=document
            self.profile['round_score_weights']=document['round_score_weights'] or self.base['round_score_weights']
            self.trainer.env.apply_rules(self.profile,previous)
            self.applied=document;changed=True
            append_json(self.run/'live_rules_events.jsonl',dict(kind='applied',time=time.time(),update=update,training_seconds=training_seconds,document=document))
        if changed or force:
            from .rule_metadata import snapshot
            atomic_json(self.run/'config.json',dict(self.profile,backend='cuda-jax-ppo',training_kind='ppo'))
            atomic_json(self.run/'gpu_rule_metadata.json',snapshot(self.profile,self.rules))
            atomic_json(self.run/'live_rules_status.json',dict(backend='cuda',plan_revision=self.plan['revision'],
                applied_banned_card_sales=list(self.trainer.env.banned_card_sales),
                desired=self.applied,update=update,error=self.error,next_schedule_update=self.next_change,
                next_schedule_seconds=self.next_change_seconds,
                semantics='reward and sale bans: PPO boundary, all training worlds; pool: next episode, existing pools unchanged'))
            atomic_json(self.run/'training_control_status.json',dict(revision=self.control.plan['revision'],supported=self.supported,applied_at=time.time(),
                parameters={k:self.profile.get(k) for k in self.supported if k!='deadline'},update=update,error=self.control.error))

    def state(self):
        return dict(base=self.base,rules_plan=self.plan,control_plan=self.control.plan)
