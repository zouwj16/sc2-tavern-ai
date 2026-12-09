"""Device-resident synchronous rollout and PPO, independent of distillation."""
import torch
from torch import nn
from contextlib import nullcontext


class Policy(nn.Module):
    def __init__(self, features, unit_count, width=128, compact_units=False):
        super().__init__()
        self.compact_units=compact_units
        self.template = nn.Embedding(301, 8, padding_idx=0)
        self.unit = nn.Embedding(unit_count, 8, padding_idx=0)
        self.body = nn.Sequential(nn.Linear(features+31*8+7*(32 if compact_units else 40), width), nn.Tanh(),
                                  nn.Linear(width, width), nn.Tanh())
        self.actor = nn.Linear(width, 65)
        self.critic = nn.Linear(width, 1)
        nn.init.orthogonal_(self.actor.weight, .01)
        nn.init.zeros_(self.actor.bias)
        # Start performance probes with productive ordinary actions. This is
        # initialization, not a teacher or a claim about learned strength.
        with torch.no_grad():
            self.actor.bias[4:12] = .04
            self.actor.bias[27:34] = .03
            self.actor.bias[2] = .02
            self.actor.bias[1] = .01
            self.actor.bias[3] = -.01

    def forward(self, features, templates, units, mask):
        b = features.shape[0]
        units=units.int()
        if self.compact_units:
            x=torch.cat((features,self.template(templates).flatten(1),self.unit(units).flatten(1)),1)
            hidden=self.body(x)
            return self.actor(hidden).float().masked_fill(~mask,-1e9),self.critic(hidden).float().squeeze(-1)
        offsets=torch.arange(0,b*1400,200,device=units.device,dtype=units.dtype)
        mean=nn.functional.embedding_bag(units.reshape(-1),self.unit.weight,offsets,
                                        mode='mean',padding_idx=0).reshape(b,7,8)
        # Preserve leading unit order as well as the complete type mixture.
        ordered = self.unit(units.reshape(b,7,200)[:,:,:4]).flatten(2)
        x = torch.cat((features, self.template(templates).flatten(1),
                       torch.cat((mean, ordered), 2).flatten(1)), 1)
        hidden = self.body(x)
        return self.actor(hidden).float().masked_fill(~mask, -1e9), self.critic(hidden).float().squeeze(-1)


def advantages(rewards, dones, values, bootstrap, gamma=1., lam=.95):
    result = torch.empty_like(rewards)
    carry = torch.zeros_like(bootstrap)
    for i in range(rewards.shape[0]-1, -1, -1):
        alive = (~dones[i]).float()
        carry = rewards[i]+gamma*bootstrap*alive-values[i]+gamma*lam*alive*carry
        result[i] = carry
        bootstrap = values[i]
    return result, result+values


class Trainer:
    def __init__(self, env, *, rollout=128, width=128, lr=2e-5, epochs=4,
                 minibatch=1024, gamma=1., lam=.95, entropy=.02, clip=.2, value_coef=.5,
                 compile_model=False, graph_learning=False, network='mlp', token_width=64, hero_count=None,ffn_width=None,local_head_width=None):
        self.env, self.horizon, self.epochs, self.minibatch = env, rollout, epochs, minibatch
        self.gamma, self.lam, self.entropy, self.clip = gamma, lam, entropy, clip
        self.value_coef=value_coef
        from .structured_policy import make_policy
        self.model = (make_policy(env.feature_count,len(env.metadata.units)+1,width,network,token_width,hero_count,ffn_width=ffn_width,local_head_width=local_head_width)
                      if env.unit_encoding!='ids' else Policy(env.feature_count,len(env.metadata.units)+1,width)).to(env.state.device)
        self.forward = torch.compile(self.model, mode='default' if graph_learning else 'reduce-overhead') if compile_model else self.model
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, eps=1e-5, fused=True, capturable=graph_learning)
        self.graph_learning = graph_learning
        self.learning_graph = None
        self.obs = env.allocate_observation((rollout,))
        shape = (rollout, env.batch)
        self.actions = torch.empty(shape, dtype=torch.int64, device=env.state.device)
        self.values = torch.empty(shape, device=env.state.device)
        self.log_probs = torch.empty(shape, device=env.state.device)
        self.rewards = torch.empty(shape, device=env.state.device)
        self.dones = torch.empty(shape, dtype=torch.bool, device=env.state.device)
        self.updates = self.steps = 0
        total=rollout*env.batch
        self.learn_advantage=torch.empty(total, device=env.state.device)
        self.learn_returns=torch.empty_like(self.learn_advantage)
        self.learn_index=torch.empty(minibatch, dtype=torch.int64, device=env.state.device)

    def loss_step(self, obs, actions, old, advantage, returns, index):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if hasattr(self.model.critic, 'bins'):
                from .structured_policy import two_hot_probs
                logits, value, value_logits = self.forward(*(x[index] for x in obs), return_value_logits=True)
                target_probs = two_hot_probs(returns[index], self.model.critic.bins)
                value_loss = -(target_probs * value_logits.log_softmax(-1)).sum(-1).mean()
            else:
                logits, value = self.forward(*(x[index] for x in obs))
                value_loss = .5*(value-returns[index]).square().mean()
            lp = logits.log_softmax(-1)
            selected = lp.gather(1, actions[index, None]).squeeze(1)
            ratio = (selected-old[index]).exp()
            policy = -torch.minimum(ratio*advantage[index], ratio.clamp(1-self.clip, 1+self.clip)*advantage[index]).mean()
            entropy = -(lp.exp()*lp).sum(-1).mean()
            loss = policy+self.value_coef*value_loss-self.entropy*entropy
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), .5)
        self.optimizer.step()
        return loss.detach()

    @torch.no_grad()
    def collect(self, *, argmax=False, profile=None):
        if self.env.scenario_reset is not None:self.env.scenario_reset.refresh()
        recorder=getattr(self,'fault_recorder',None)
        operation=lambda name,step:recorder.operation(name,rollout_step=step) if recorder else nullcontext()
        for i in range(self.horizon):
            if profile is not None:
                events=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
                events[0].record()
            observation = tuple(x[i] for x in self.obs)
            with operation('env.observe',i):self.env.observe(observation)
            if profile is not None: events[1].record()
            with operation('policy.predict',i), torch.autocast('cuda', dtype=torch.bfloat16):
                logits, value = self.forward(*observation)
            if profile is not None: events[2].record()
            with operation('action.sample',i):
                log_probs = logits.log_softmax(-1)
                action = logits.argmax(-1) if argmax else torch.multinomial(log_probs.exp(), 1).squeeze(-1)
                self.actions[i].copy_(action)
                self.values[i].copy_(value)
                self.log_probs[i].copy_(log_probs.gather(1, action[:, None]).squeeze(1))
            if recorder:
                with operation('action.capture',i):recorder.record_action(action,i,self.horizon)
            if profile is not None: events[3].record()
            # No observation is needed until the next policy decision.
            with operation('env.advance',i):self.env.advance(action,self.rewards[i],self.dones[i])
            if profile is not None:
                events[4].record()
                profile.append(events)
        with operation('env.observe.bootstrap',self.horizon):observation=self.env.observe()
        with operation('policy.bootstrap',self.horizon), torch.autocast('cuda', dtype=torch.bfloat16):
            bootstrap_logits, bootstrap = self.forward(*observation)
        self.bootstrap_obs = observation
        self.bootstrap_logits = bootstrap_logits
        self.bootstrap_value = bootstrap
        with operation('rollout.advantages',self.horizon):
            return advantages(self.rewards, self.dones, self.values, bootstrap, self.gamma, self.lam)

    def learn(self, advantage, returns):
        total = self.horizon*self.env.batch
        obs = tuple(x.flatten(0, 1) for x in self.obs)
        actions, old = self.actions.flatten(), self.log_probs.flatten()
        advantage = advantage.flatten()
        advantage = (advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-8)
        returns = returns.flatten()
        self.learn_advantage.copy_(advantage)
        self.learn_returns.copy_(returns)
        loss = torch.zeros((), device=self.env.state.device)
        for _ in range(self.epochs):
            order = torch.randperm(total, device=self.env.state.device)
            for start in range(0, total, self.minibatch):
                index = order[start:start+self.minibatch]
                if self.graph_learning and index.numel()==self.minibatch:
                    self.learn_index.copy_(index)
                    if self.learning_graph is None:
                        # Warm-up is a real first optimizer step; subsequent
                        # capture/replays each account for one minibatch.
                        if start==0:
                            loss=self.loss_step(obs,actions,old,self.learn_advantage,self.learn_returns,self.learn_index)
                            continue
                        self.learning_graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(self.learning_graph):
                            self.graph_loss=self.loss_step(obs,actions,old,self.learn_advantage,self.learn_returns,self.learn_index)
                    self.learning_graph.replay()
                    loss=self.graph_loss
                else:
                    loss=self.loss_step(obs,actions,old,advantage,returns,index)
        self.updates += 1
        self.steps += total
        return loss.detach()

    def checkpoint(self, *, device_worlds=False):
        result = dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                    worlds=self.env.state if device_worlds else self.env.state.cpu(), updates=self.updates, steps=self.steps,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(self.env.state.device))
        if self.env.scenario_reset is not None:
            result['scenario_reset']=dict(sha256=self.env.scenario_reset.sha256,stats=self.env.scenario_reset.stats.clone(),
                indices=self.env.scenario_reset.indices.clone())
        return result

    def restore(self, checkpoint):
        self.learning_graph = None
        self.model.load_state_dict(checkpoint['model'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.env.state.copy_(checkpoint['worlds'])
        self.updates, self.steps = checkpoint['updates'], checkpoint['steps']
        torch.set_rng_state(checkpoint['torch_rng'].cpu())
        torch.cuda.set_rng_state(checkpoint['cuda_rng'].cpu(), self.env.state.device)
        if self.env.scenario_reset is not None:
            saved=checkpoint.get('scenario_reset')
            if saved is None or saved['sha256']!=self.env.scenario_reset.sha256:
                raise ValueError('Continuation must retain the same scenario bank')
            self.env.scenario_reset.stats.copy_(saved['stats'])
            self.env.scenario_reset.refresh(saved['indices'])
        elif checkpoint.get('scenario_reset'):
            raise ValueError('Cannot silently drop the reset curriculum on resume')
