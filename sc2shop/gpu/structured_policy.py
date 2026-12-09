"""Shared entity encoders and typed local action readouts for CUDA observations."""
import torch
from torch import nn


def gpu_actions():
    """The 65 CUDA actions in action-id order: ten menu choices and one choice button."""
    from sc2shop.native.state import actions
    from .diagnostics import action_id
    result = [None]*65
    for a in actions():
        if not (a.kind == 'choose' and a.index > 10 or a.kind == 'choice_button' and a.index):
            result[action_id(a)] = a
    return result


def action_kinds():
    """Action kind name per CUDA action id."""
    return [a.kind for a in gpu_actions()]


def action_layout():
    kinds, rows = action_kinds(), [0]*65
    for i, a in enumerate(gpu_actions()):
        if a.kind in ('buy', 'reserve'): rows[i] = a.index
        elif a.kind in ('play', 'sell_reserve'): rows[i] = 8+a.index
        elif a.kind in ('sell', 'upgrade_card', 'position'): rows[i] = 14+a.index
        elif a.kind == 'choose': rows[i] = 21+a.index
    names = list(dict.fromkeys(kinds))
    return [names.index(k) for k in kinds], rows


def choice_actions():
    # Action ids of choose 1..10, ordered by option row (rows 22..31).
    kinds, rows = action_layout()
    return [rows.index(r) for r in range(22, 32)]


def relation_layout():
    zones=[0]+[1]*8+[2]*6+[3]*7+[4]*10
    return [[25+j-i+6 if 15<=i<22 and 15<=j<22 else zones[i]*5+zones[j]
             for j in range(32)] for i in range(32)]


DIST_VALUE_BINS = 51
DIST_VALUE_LOW = -5.0
DIST_VALUE_HIGH = 5.0


def symlog_bins(bins=DIST_VALUE_BINS, low=DIST_VALUE_LOW, high=DIST_VALUE_HIGH):
    """Return strictly increasing support points equally spaced in symlog space."""
    z = torch.linspace(low, high, bins, dtype=torch.float32)
    return torch.sign(z) * torch.expm1(z.abs())


def two_hot_probs(values, bins):
    """Exact value-space two-hot projection onto sorted support ``bins``."""
    clipped = values.float().clamp(bins[0], bins[-1])
    upper = torch.searchsorted(bins, clipped, right=True).clamp(1, bins.shape[0] - 1)
    lower = upper - 1
    low_val = bins[lower]
    high_val = bins[upper]
    weight_upper = (clipped - low_val) / (high_val - low_val).clamp_min(1e-8)
    weight_lower = 1.0 - weight_upper
    probs = torch.zeros(values.shape[0], bins.shape[0], device=values.device, dtype=torch.float32)
    probs.scatter_add_(1, lower[:, None], weight_lower[:, None])
    probs.scatter_add_(1, upper[:, None], weight_upper[:, None])
    return probs


class DistributionalCritic(nn.Module):
    """51-bin symlog-spaced distributional value head with zero-initialized output logits."""
    def __init__(self, d, bins=DIST_VALUE_BINS, low=DIST_VALUE_LOW, high=DIST_VALUE_HIGH):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(approximate='tanh'),
            nn.Linear(d, bins),
        )
        nn.init.zeros_(self.net[3].weight)
        nn.init.zeros_(self.net[3].bias)
        self.register_buffer('bins', symlog_bins(bins, low, high))

    def logits(self, context):
        return self.net(context).float()

    def forward(self, context):
        return (self.logits(context).softmax(-1) * self.bins).sum(-1)


class ResidualCritic(nn.Module):
    """Function-preserving deep critic: original linear value head plus zero-initialized MLP residual."""
    def __init__(self, features, d):
        super().__init__()
        self.base = nn.Linear(d, 1)
        self.residual = nn.Sequential(nn.Linear(features+d, 256), nn.Tanh(),
            nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1))
        nn.init.zeros_(self.residual[4].weight)
        nn.init.zeros_(self.residual[4].bias)

    def forward(self, features, context):
        return (self.base(context) + self.residual(torch.cat((features, context.detach()), -1))).squeeze(-1)


class RelationLayer(nn.Module):
    def __init__(self, width, related=False):
        super().__init__()
        self.norm1=nn.LayerNorm(width)
        self.norm2=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,width*3)
        self.proj=nn.Linear(width,width)
        self.ff1=nn.Linear(width,width*2)
        self.ff2=nn.Linear(width*2,width)
        if related:
            self.relation_bias=nn.Parameter(torch.zeros(4,38))
            self.same_template_bias=nn.Parameter(torch.zeros(4))

    def forward(self,x,present,same_template=None,film=None):
        b,n,d=x.shape
        # film: per-sample (scale1, shift1, scale2, shift2) applied after each pre-norm.
        h=self.norm1(x)
        if film is not None:h=h*(1+film[:,0,None])+film[:,1,None]
        q,k,v=self.qkv(h).reshape(b,n,3,4,d//4).permute(2,0,3,1,4).unbind(0)
        bias=present[:,None,None,:]
        if hasattr(self,'relation_bias'):
            bias=self.relation_bias[:,torch.tensor(relation_layout(),device=x.device)][None]
            bias=bias+self.same_template_bias[None,:,None,None]*same_template[:,None]
            bias=bias.masked_fill(~present[:,None,None,:],float('-inf'))
        y=nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=bias)
        x=x+self.proj(y.transpose(1,2).reshape(b,n,d))
        h=self.norm2(x)
        if film is not None:h=h*(1+film[:,2,None])+film[:,3,None]
        return x+self.ff2(nn.functional.gelu(self.ff1(h),approximate='tanh'))


class EntityPolicy(nn.Module):
    def __init__(self, features, unit_count, width=256, token_width=64, attention_layers=0, rich=False, legacy=False, related=False, core=False, fasthead=False, descriptor_width=32, hybrid=False, private_value=False, unit_width=8, histogram=False, dense_counts=False, menu_vocab=False, hero_film=False, role_ids=False, hero_count=None, policy_units=None, residual_value=False, distributional_value=False):
        super().__init__()
        self.compact_units = True
        self.dense_counts=dense_counts
        self.descriptor_width=descriptor_width=0 if histogram else descriptor_width
        self.global_features = features-7*descriptor_width-80-7*95
        self.template = nn.Embedding(301, 32, padding_idx=0)
        self.menu_vocab=menu_vocab
        if menu_vocab:
            # Exact option units arrive as policy-vocabulary indices after the counts.
            from .tables import compile_tables
            unit_count=policy_units or len(compile_tables().arrays['policy_unit_ids'])
        self.unit = nn.Embedding(unit_count, unit_width, padding_idx=0)
        if histogram:
            self.count_unit=nn.Embedding(unit_count,32,padding_idx=0)
        if dense_counts:
            from .tables import compile_tables
            self.count_unit=nn.Embedding(policy_units or len(compile_tables().arrays['policy_unit_ids']),32,padding_idx=0)
        from sc2shop.native.heroes import NAMES
        self.hero = nn.Embedding((len(NAMES) if hero_count is None else hero_count)+1, 32)
        if rich:
            self.purpose=nn.Embedding(27 if (hero_count or len(NAMES))>=63 else 20,32)
            self.upgrade=nn.Embedding(41,32,padding_idx=0)
            self.option_unit=nn.Linear(2*unit_width,32,bias=False)
        composition_width=descriptor_width+64 if dense_counts else 64 if histogram else descriptor_width+4*unit_width
        self.entity = nn.Sequential(nn.Linear(95+composition_width+32, token_width), nn.Tanh(),
                                    nn.Linear(token_width, token_width), nn.Tanh())
        self.shop = nn.Linear(32, token_width)
        self.choice = nn.Linear(40, token_width)
        self.body = nn.Sequential(nn.Linear(self.global_features+32+13+31*token_width, width), nn.Tanh(),
                                  nn.Linear(width, width), nn.Tanh())
        self.actor = nn.Linear(width, 65)
        self.critic = nn.Linear(width, 1)
        kinds, _ = action_layout()
        self.query = nn.Linear(width, (max(kinds)+1)*token_width)
        if attention_layers:
            self.context=nn.Linear(self.global_features+32+13,token_width)
            self.positions=nn.Parameter(torch.zeros(11 if core else 32,token_width))
            if hybrid:self.core_positions=nn.Parameter(torch.zeros(11,token_width))
            self.relations=nn.ModuleList([RelationLayer(token_width,related) for _ in range(attention_layers)])
            if hero_film:
                # Hero-conditioned scale/shift for both pre-norms of every relation layer; zero init keeps the base network.
                self.film=nn.Linear(32,attention_layers*4*token_width)
                nn.init.zeros_(self.film.weight);nn.init.zeros_(self.film.bias)
        nn.init.orthogonal_(self.actor.weight, .01); nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.query.weight, .01); nn.init.zeros_(self.query.bias)
        if legacy:
            del self.body,self.actor,self.query
            d=token_width;k=max(kinds)+1
            self.final_norm=nn.LayerNorm(d)
            self.readout=nn.Sequential(nn.Linear(5*d+4,d),nn.LayerNorm(d),nn.GELU(approximate='tanh'))
            self.kind_embedding=nn.Embedding(k,16)
            self.kind_head=nn.Linear(d,k)
            self.kind_evidence=nn.Parameter(torch.zeros(2,k))
            self.local_head=nn.Sequential(nn.Linear(3*d+16,d),nn.GELU(approximate='tanh'),nn.Linear(d,1))
            self.critic=nn.Linear(d,1)
            if sum((bool(private_value), bool(residual_value), bool(distributional_value))) > 1:
                raise ValueError('Choose at most one of private, residual, or distributional value head')
            if private_value:
                self.critic=nn.Sequential(nn.Linear(features+d,256),nn.Tanh(),
                    nn.Linear(256,128),nn.Tanh(),nn.Linear(128,1))
            elif residual_value:
                self.critic=ResidualCritic(features,d)
            elif distributional_value:
                self.critic=DistributionalCritic(d)
            nn.init.orthogonal_(self.local_head[2].weight,.01);nn.init.zeros_(self.local_head[2].bias)
            if fasthead:
                del self.kind_embedding,self.local_head
                self.local_head=nn.Sequential(nn.Linear(3*d,d),nn.GELU(approximate='tanh'))
                self.candidate_heads=nn.Linear(d,k)
                nn.init.orthogonal_(self.candidate_heads.weight,.01);nn.init.zeros_(self.candidate_heads.bias)
        if role_ids:
            # Four ordered component embeddings share the card vocabulary. The
            # columns are position-specific: never pool primary and consumed roles.
            self.role_projection=nn.Linear(4*self.template.embedding_dim,token_width,bias=False)
            nn.init.zeros_(self.role_projection.weight)

    def add_semantic_inputs(self):
        """Residual public card descriptors and an unpooled count/upgrade readout."""
        from .semantic_features import template_features
        table=torch.from_numpy(template_features())
        self.register_buffer('semantic_table',table)
        self.semantic_card=nn.Sequential(nn.Linear(table.shape[1],64),nn.GELU(approximate='tanh'),nn.Linear(64,32))
        self.semantic_board=nn.Sequential(nn.Linear(self.count_unit.num_embeddings-1+41,128),
            nn.GELU(approximate='tanh'),nn.Linear(128,self.shop.out_features))
        for branch in (self.semantic_card,self.semantic_board):
            nn.init.zeros_(branch[2].weight);nn.init.zeros_(branch[2].bias)

    def add_pending_rewards(self):
        self.reward_encoder=nn.Linear(36,32)
        self.reward_projection=nn.Linear(32,self.shop.out_features)
        nn.init.zeros_(self.reward_projection.weight)
        nn.init.zeros_(self.reward_projection.bias)

    def add_hero_memories(self):
        self.hero_memory_encoder=nn.Linear(308,32)
        self.hero_memory_projection=nn.Linear(32,self.shop.out_features)
        nn.init.zeros_(self.hero_memory_projection.weight)
        nn.init.zeros_(self.hero_memory_projection.bias)

    def add_hero_heads(self):
        """Separate zero-initialized residual readouts for each hero."""
        if not hasattr(self,'kind_embedding'):
            raise ValueError('Hero heads require the typed local action head')
        d=self.kind_head.in_features;k=self.kind_head.out_features
        h=self.local_head[2].in_features
        self.hero_kind=nn.Embedding(self.hero.num_embeddings,k*(d+1))
        self.hero_local=nn.Embedding(self.hero.num_embeddings,h)
        nn.init.zeros_(self.hero_kind.weight);nn.init.zeros_(self.hero_local.weight)

    def forward(self, features, templates, units, mask, return_value_logits=False):
        memory_templates=templates
        b = len(features); g = self.global_features; d = self.shop.out_features
        reward_rows=templates[:,59:459].reshape(b,80,5) if hasattr(self,'reward_encoder') else None
        role_ids=templates[:,31:59] if hasattr(self,'role_projection') else None
        templates=templates[:,:31]
        cards = self.template(templates.long())
        if hasattr(self,'semantic_table'):
            cards=cards+self.semantic_card(self.semantic_table[templates.long()])*(templates!=0).unsqueeze(-1)
        options=features[:,g+665:g+745].reshape(b,10,8)
        if hasattr(self,'purpose'):
            decoded=torch.expm1(options.float()*5).round().long()
            upgrades=torch.where((decoded[:,:,0]==3)|(decoded[:,:,0]==4),decoded[:,:,1],0)
            if self.menu_vocab:
                p=self.unit.num_embeddings;ids=units[:,7*p:].reshape(b,10,2).long()
                unit_options=self.unit(torch.where(ids<p,ids,0)).flatten(2)
            else:unit_options=self.unit(decoded[:,:,6:8]).flatten(2)
            cards=torch.cat((cards[:,:21],cards[:,21:]+self.upgrade(upgrades)+self.option_unit(unit_options)),1)
        if hasattr(self,'count_unit'):
            if self.dense_counts:
                # Column 0 only counts out-of-vocabulary units; DeviceStorage rejects those.
                p=self.count_unit.num_embeddings;table=self.count_unit.weight[1:]
                counts=units[:,:7*p].reshape(b,7,p)[...,1:].float()
                proportions=counts/counts.sum(-1,keepdim=True).clamp_min(1)
                composition=torch.cat((features[:,-7*self.descriptor_width:].reshape(b,7,self.descriptor_width),
                    proportions@table,(torch.log1p(counts)*.2)@table),-1)
            else:
                packed=units.reshape(b,7,200).long()
                counts=(packed>>16).float()
                proportions=counts/counts.sum(-1,keepdim=True).clamp_min(1)
                encoded=self.count_unit(packed&65535)
                composition=torch.cat(((proportions[...,None]*encoded).sum(2),
                                       ((torch.log1p(counts)*.2)[...,None]*encoded).sum(2)),-1)
        else:
            composition=torch.cat((features[:,-7*self.descriptor_width:].reshape(b,7,self.descriptor_width),
                                   self.unit(units.long()).reshape(b,7,4*self.unit.embedding_dim)),-1)
        board = torch.cat((features[:,g:g+665].reshape(b,7,95),composition,cards[:,14:21]),-1)
        if role_ids is not None:
            roles=self.template(role_ids.long())*(role_ids!=0).unsqueeze(-1)
            first=self.entity[0](board)+self.role_projection(roles.reshape(b,7,-1))
            board=self.entity[3](self.entity[2](self.entity[1](first)))
        else:board=self.entity(board)
        if hasattr(self,'semantic_board'):
            raw=features[:,g:g+665].reshape(b,7,95)
            explicit=torch.cat((torch.log1p(counts)*.2,raw[:,:,34:75]),-1)
            board=board+self.semantic_board(explicit)
        board=board*(features[:,g:g+665].reshape(b,7,95)[:,:,:1]!=0)
        shop = torch.tanh(self.shop(cards[:,:14]))*(templates[:,:14]!=0).unsqueeze(-1)
        choice = torch.tanh(self.choice(torch.cat((cards[:,21:],features[:,g+665:g+745].reshape(b,10,8)),-1)))
        tokens = torch.cat((shop,board,choice),1)
        hero = torch.expm1(features[:,1].float()*5).round().long().clamp(0,self.hero.num_embeddings-1)
        packs = torch.expm1(features[:,14].float()*5).round().long()
        bits = ((packs[:,None] >> torch.arange(13,device=packs.device))&1).to(features.dtype)
        hero_encoded=self.hero(hero)
        if hasattr(self,'purpose'):
            bits=torch.cat((torch.zeros_like(features[:,:1]),(features[:,g-64:g-52]>0).to(features.dtype)),1)
            purpose=torch.expm1(features[:,g-51].float()*5).round().long()
            hero_encoded=hero_encoded+self.purpose(purpose)
        context=torch.cat((features[:,:g],hero_encoded,bits),-1)
        if hasattr(self,'relations'):
            present=torch.cat((torch.ones((b,1),device=mask.device,dtype=torch.bool),templates[:,:14]!=0,
                features[:,g:g+665].reshape(b,7,95)[:,:,0]!=0,
                # Option kind 0 is a real option type, so presence cannot be read from column 0.
                (options!=0).any(-1)|mask[:,choice_actions()]),1)
            context_token=self.context(context)
            if hasattr(self,'hero_memory_encoder'):
                from .hero_memories import torch_encode
                context_token=context_token+torch_encode(self,memory_templates)
            if reward_rows is not None:
                ids=reward_rows[:,:,0].long()
                scalars=torch.log1p(reward_rows[:,:,1:].float())*.2
                encoded=torch.tanh(self.reward_encoder(torch.cat((self.template(ids),scalars),-1)))
                context_token=context_token+self.reward_projection((encoded*(ids!=0).unsqueeze(-1)).sum(1))
            mixed=torch.cat((context_token[:,None,:],tokens),1)
            attention_present=present
            if self.positions.shape[0]==11:
                groups=[(1,9),(9,15),(22,32)]
                pooled=[(mixed[:,s:e]*present[:,s:e,None]).sum(1,keepdim=True)/(e-s) for s,e in groups]
                mixed=torch.cat((mixed[:,:1],pooled[0],pooled[1],mixed[:,15:22],pooled[2]),1)
                attention_present=torch.cat((present[:,:1],present[:,1:9].any(1,keepdim=True),
                    present[:,9:15].any(1,keepdim=True),present[:,15:22],present[:,22:32].any(1,keepdim=True)),1)
            mixed=mixed+self.positions
            same=None
            if hasattr(self.relations[0],'relation_bias'):
                ids=nn.functional.pad(templates,(1,0))
                same=(ids[:,:,None]==ids[:,None,:])&(ids[:,:,None]!=0)&(ids[:,None,:]!=0)
            film=self.film(self.hero(hero)).reshape(b,len(self.relations),4,d) if hasattr(self,'film') else None
            if hasattr(self,'film_table'):
                film=self.film_table(hero).reshape(b,len(self.relations),4,d)
            for i,layer in enumerate(self.relations):
                if i==1 and hasattr(self,'core_positions'):
                    tokens=mixed[:,1:]
                    groups=[(1,9),(9,15),(22,32)]
                    pooled=[(mixed[:,s:e]*present[:,s:e,None]).sum(1,keepdim=True)/(e-s) for s,e in groups]
                    mixed=torch.cat((mixed[:,:1],pooled[0],pooled[1],mixed[:,15:22],pooled[2]),1)+self.core_positions
                    attention_present=torch.cat((present[:,:1],present[:,1:9].any(1,keepdim=True),
                        present[:,9:15].any(1,keepdim=True),present[:,15:22],present[:,22:32].any(1,keepdim=True)),1)
                mixed=layer(mixed,attention_present,same,film[:,i] if film is not None else None)
            if mixed.shape[1]==11:
                mixed=torch.cat((mixed[:,:1],tokens[:,:8]+mixed[:,1:2],tokens[:,8:14]+mixed[:,2:3],
                    mixed[:,3:10],tokens[:,21:]+mixed[:,10:11]),1)
            tokens=mixed[:,1:]
        if hasattr(self,'local_head'):
            x=self.final_norm(mixed);pooled=[];counts=[]
            for start,end in ((0,8),(8,14),(14,21),(21,31)):
                weight=present[:,1+start:1+end].to(x.dtype)
                pooled.append((x[:,1+start:1+end]*weight[:,:,None]).sum(1)/(end-start))
                counts.append(weight.sum(1,keepdim=True)/(end-start))
            context=self.readout(torch.cat([x[:,0],*pooled,*counts],-1))
            kinds,rows=action_layout()
            if hasattr(self,'candidate_heads'):
                inputs=torch.cat((context[:,None].expand(-1,32,-1),x,x[:,:1].expand(-1,32,-1)),-1)
                all_logits=self.candidate_heads(self.local_head(inputs))
                logits=all_logits[:,rows,kinds].masked_fill(~mask,-1e9)
            else:
                kind=self.kind_embedding(torch.tensor(kinds,device=x.device))
                inputs=torch.cat((context[:,None].expand(-1,65,-1),x[:,rows],x[:,:1].expand(-1,65,-1),kind[None].expand(b,-1,-1)),-1)
                hidden=self.local_head[1](self.local_head[0](inputs))
                logits=self.local_head[2](hidden).squeeze(-1)
                if hasattr(self,'hero_local'):
                    logits=logits+(hidden*self.hero_local(hero)[:,None]).sum(-1)
                logits=logits.masked_fill(~mask,-1e9)
            norms=[];maxima=[];legal=[];numbers=[]
            for k in range(self.kind_head.out_features):
                indices=[i for i,v in enumerate(kinds) if v==k]
                norms.append(torch.logsumexp(logits[:,indices],-1));maxima.append(logits[:,indices].amax(-1))
                legal.append(mask[:,indices].any(-1));numbers.append(mask[:,indices].sum(-1).clamp_min(1))
            norm=torch.stack(norms,-1);maximum=torch.stack(maxima,-1);valid=torch.stack(legal,-1)
            evidence=self.kind_evidence[0]*maximum+self.kind_evidence[1]*(norm-torch.stack(numbers,-1).log())
            kind_logits=self.kind_head(context)
            if hasattr(self,'hero_kind'):
                delta=self.hero_kind(hero).reshape(b,self.kind_head.out_features,d+1)
                kind_logits=kind_logits+(delta[:,:,:d]*context[:,None]).sum(-1)+delta[:,:,d]
            kp=torch.log_softmax((kind_logits+torch.where(valid,evidence,0)).masked_fill(~valid,-1e9),-1)
            value_logits = None
            if isinstance(self.critic, DistributionalCritic):
                value_logits = self.critic.logits(context)
                value = (value_logits.softmax(-1) * self.critic.bins).sum(-1)
            elif isinstance(self.critic, ResidualCritic):
                value = self.critic(features, context)
            else:
                critic_input=(torch.cat((features,context.detach()),-1)
                              if isinstance(self.critic,nn.Sequential) else context)
                value = self.critic(critic_input).squeeze(-1)
            policy_logits = (logits-norm[:,kinds]+kp[:,kinds]).masked_fill(~mask,-1e9)
            if return_value_logits:
                return policy_logits, value, value_logits
            return policy_logits, value
        hidden = self.body(torch.cat((context,tokens.flatten(1)),-1))
        kinds, rows = action_layout()
        tokens = torch.cat((torch.zeros_like(tokens[:,:1]),tokens),1)
        query = self.query(hidden).reshape(b,-1,d)
        logits = self.actor(hidden)+(query[:,kinds]*tokens[:,rows]).sum(-1)/(d**.5)
        return logits.float().masked_fill(~mask,-1e9),self.critic(hidden).float().squeeze(-1)


def make_policy(features, unit_count, width=648, network='mlp', token_width=64, hero_count=None, *, ffn_width=None, local_head_width=None, policy_units=None):
    if network.startswith('entity'):
        if '-herofilm-' in network and '-herofilmtable-' in network:
            raise ValueError('Choose linear hero FiLM or independent hero modulation tables')
        layers=int(network.rsplit('-',1)[1]) if '-attention-' in network or '-legacy-' in network else 0
        model=EntityPolicy(features,unit_count,width,token_width,layers,'-rich' in network,'-legacy-' in network,
                            '-related-' in network,'-core-' in network,'-fasthead-' in network,128 if '-wide-' in network else 32,'-hybrid-' in network,'-value-' in network,32 if '-unit32-' in network else 8,'-counts-' in network,'-countdense-' in network,'-menuvocab-' in network,'-herofilm-' in network,'-roleids-' in network,hero_count,policy_units,'-resvalue-' in network,'-distvalue-' in network)
        if '-rewardids-' in network:
            if '-roleids-' not in network or not layers:raise ValueError('Pending rewards require ordered-role attention policy')
            model.add_pending_rewards()
        if '-heromem-' in network:
            if not model.dense_counts or not model.menu_vocab or '-rewardids-' not in network or not layers:
                raise ValueError('Hero memories require the pending-reward dense entity policy')
            model.add_hero_memories()
        if '-semantic-' in network:
            if not model.dense_counts:raise ValueError('Semantic representation requires dense unit counts')
            model.add_semantic_inputs()
        if ffn_width is not None:
            if type(ffn_width) is not int or not 16<=ffn_width<=2*token_width or not layers:
                raise ValueError('Unsupported entity FFN width')
            if ffn_width!=2*token_width:
                for layer in model.relations:
                    layer.ff1=nn.Linear(token_width,ffn_width)
                    layer.ff2=nn.Linear(ffn_width,token_width)
        if local_head_width is not None:
            if type(local_head_width) is not int or not 16<=local_head_width<=token_width or not hasattr(model,'kind_embedding'):
                raise ValueError('Unsupported entity local-head width')
            if local_head_width!=token_width:
                model.local_head[0]=nn.Linear(3*token_width+16,local_head_width)
                model.local_head[2]=nn.Linear(local_head_width,1)
                nn.init.orthogonal_(model.local_head[2].weight,.01);nn.init.zeros_(model.local_head[2].bias)
        if '-heroheads-' in network:model.add_hero_heads()
        if '-herofilmtable-' in network:
            if not layers:raise ValueError('Hero modulation tables require attention layers')
            model.film_table=nn.Embedding(model.hero.num_embeddings,layers*4*token_width)
            nn.init.zeros_(model.film_table.weight)
        return model
    if ffn_width is not None or local_head_width is not None:
        raise ValueError('Intermediate widths require an entity policy')
    from .training import Policy
    return Policy(features,unit_count,width,compact_units=True)


_ROW_GATHERER = None


def _row_gatherer():
    """Scatter-free gather over static action->token rows (contiguous slice-add VJP)."""
    global _ROW_GATHERER
    if _ROW_GATHERER is not None:
        return _ROW_GATHERER
    import jax
    import jax.numpy as jnp
    import numpy as np
    _, rows = action_layout()
    by_row = {}
    for action, row in enumerate(rows):
        by_row.setdefault(row, []).append(action)
    if len(by_row) != 32:
        raise ValueError(f'Expected 32 token rows in action_layout, got {len(by_row)}')
    # Keep index table as a plain NumPy array so caching inside jax.jit never captures a tracer.
    rows_arr = np.asarray(rows, dtype=np.int32)
    # Build contiguous slice groups once so backward uses coalesced slice additions instead of atomic scatter-add.
    groups = []
    r = 0
    while r < 32:
        deg = len(by_row[r])
        end = r + 1
        while end < 32 and len(by_row[end]) == deg and all(by_row[end][k] == by_row[end - 1][k] + 1 for k in range(deg)):
            end += 1
        groups.append(tuple((by_row[r][k], by_row[end - 1][k] + 1) for k in range(deg)))
        r = end

    @jax.custom_vjp
    def gather_rows(source):
        return source[:, rows_arr]

    def _fwd(source):
        return source[:, rows_arr], None

    def _bwd(_, gradient):
        parts = [sum(gradient[:, start:stop] for start, stop in spans) for spans in groups]
        return (jnp.concatenate(parts, axis=1),)

    gather_rows.defvjp(_fwd, _bwd)
    _ROW_GATHERER = gather_rows
    return _ROW_GATHERER


def forward(params, features, templates, units, mask, embed, detach_critic=False, return_value_logits=False):
    memory_templates=templates
    import jax
    import jax.numpy as jnp
    unit_width=params['unit.weight'].shape[1]
    histogram='count_unit.weight' in params
    descriptor_width=params['entity.0.weight'].shape[1]-95-(64 if histogram else 4*unit_width)-32
    b = features.shape[0]; g = features.shape[1]-7*descriptor_width-80-665
    d = params['shop.bias'].shape[0]
    def linear(x, name):
        shape=x.shape[:-1];weight=params[name+'.weight'];bias=params[name+'.bias']
        flat=x.reshape(-1,x.shape[-1]).astype(jnp.bfloat16)
        result=flat@weight.astype(jnp.bfloat16).T+bias.astype(jnp.bfloat16)
        return result.reshape(*shape,bias.shape[0])
    reward_rows=templates[:,59:459].reshape(b,80,5) if 'reward_encoder.weight' in params else None
    role_ids=templates[:,31:59] if 'role_projection.weight' in params else None
    # Diagnostic oracle only: a routed-teacher code appended after the role ids.
    route=templates[:,59] if 'route.weight' in params else None
    templates=templates[:,:31]
    cards = embed(params['template.weight'],templates)
    if 'semantic_table' in params:
        public=jax.lax.stop_gradient(params['semantic_table'])[templates]
        cards=cards+linear(jax.nn.gelu(linear(public,'semantic_card.0')),'semantic_card.2')*(templates!=0)[...,None]
    shop_cards,board_cards,choice_cards=cards[:,:14],cards[:,14:21],cards[:,21:]
    options=features[:,g+665:g+745].reshape(b,10,8)
    if 'purpose.weight' in params:
        decoded=jnp.rint(jnp.expm1(options.astype(jnp.float32)*5)).astype(jnp.int32)
        upgrades=jnp.where((decoded[:,:,0]==3)|(decoded[:,:,0]==4),decoded[:,:,1],0)
        if 'count_unit.weight' in params and units.shape[1]==7*params['count_unit.weight'].shape[0]+20:
            p=params['count_unit.weight'].shape[0];ids=units[:,7*p:].reshape(b,10,2).astype(jnp.int32)
            unit_options=embed(params['unit.weight'],jnp.where(ids<p,ids,0)).reshape(b,10,2*unit_width)
        else:unit_options=embed(params['unit.weight'],decoded[:,:,6:8]).reshape(b,10,2*unit_width)
        extra=unit_options.astype(jnp.bfloat16)@params['option_unit.weight'].astype(jnp.bfloat16).T
        choice_cards=choice_cards.astype(jnp.bfloat16)+embed(params['upgrade.weight'],upgrades).astype(jnp.bfloat16)+extra
    raw = features[:,g:g+665].reshape(b,7,95)
    if histogram:
        if descriptor_width:
            p=params['count_unit.weight'].shape[0]
            counts=units[:,:7*p].reshape(b,7,p)[...,1:].astype(jnp.float32)
            proportions=counts/jnp.maximum(counts.sum(-1,keepdims=True),1)
            table=params['count_unit.weight'][1:].astype(jnp.bfloat16)
            board = jnp.concatenate((raw.astype(jnp.bfloat16),
                features[:,-7*descriptor_width:].reshape(b,7,descriptor_width).astype(jnp.bfloat16),
                proportions.astype(jnp.bfloat16)@table,(jnp.log1p(counts)*.2).astype(jnp.bfloat16)@table,
                board_cards.astype(jnp.bfloat16)),-1)
        else:
            packed=units.reshape(b,7,200).astype(jnp.int32)
            counts=(packed>>16).astype(jnp.float32)
            proportions=counts/jnp.maximum(counts.sum(-1,keepdims=True),1)
            encoded=embed(params['count_unit.weight'],packed&65535)
            composition=jnp.concatenate(((proportions[...,None]*encoded).sum(2),
                                         ((jnp.log1p(counts)*.2)[...,None]*encoded).sum(2)),-1)
            board = jnp.concatenate((raw,composition,board_cards),-1)
    else:
        composition=jnp.concatenate((features[:,-7*descriptor_width:].reshape(b,7,descriptor_width),
                                     embed(params['unit.weight'],units).reshape(b,7,4*unit_width)),-1)
        board = jnp.concatenate((raw,composition,board_cards),-1)
    first=linear(board,'entity.0')
    if role_ids is not None:
        roles=embed(params['template.weight'],role_ids)*(role_ids!=0)[...,None]
        first=first+roles.reshape(b,7,-1).astype(jnp.bfloat16)@params['role_projection.weight'].astype(jnp.bfloat16).T
    board = jnp.tanh(linear(jnp.tanh(first),'entity.2'))
    if 'semantic_table' in params:
        explicit=jnp.concatenate((jnp.log1p(counts)*.2,raw[:,:,34:75]),-1)
        board=board+linear(jax.nn.gelu(linear(explicit,'semantic_board.0')),'semantic_board.2')
    board=board*(raw[:,:,:1]!=0)
    shop = jnp.tanh(linear(shop_cards,'shop'))*(templates[:,:14]!=0)[...,None]
    choice = jnp.tanh(linear(jnp.concatenate((choice_cards.astype(jnp.bfloat16),options.astype(jnp.bfloat16)),-1),'choice'))
    hero = jnp.clip(jnp.rint(jnp.expm1(features[:,1].astype(jnp.float32)*5)).astype(jnp.int32),0,params['hero.weight'].shape[0]-1)
    hero_encoded=params['hero.weight'][hero]
    if 'purpose.weight' in params:
        bits=jnp.concatenate((jnp.zeros((b,1),dtype=jnp.bfloat16),(features[:,g-64:g-52]>0).astype(jnp.bfloat16)),1)
        purpose=jnp.rint(jnp.expm1(features[:,g-51].astype(jnp.float32)*5)).astype(jnp.int32)
        hero_encoded=hero_encoded+params['purpose.weight'][purpose]
    else:
        packs = jnp.rint(jnp.expm1(features[:,14].astype(jnp.float32)*5)).astype(jnp.int32)
        bits = ((packs[:,None]>>jnp.arange(13))&1).astype(jnp.bfloat16)
    if route is not None:hero_encoded=hero_encoded+params['route.weight'][route]
    context=jnp.concatenate((features[:,:g].astype(jnp.bfloat16),hero_encoded.astype(jnp.bfloat16),bits),-1)
    if 'positions' in params:
        present=jnp.concatenate((jnp.ones((b,1),dtype=bool),templates[:,:14]!=0,raw[:,:,0]!=0,
            (options!=0).any(-1)|mask[:,jnp.array(choice_actions())]),1)
        context_token=linear(context,'context')
        if 'hero_memory_encoder.weight' in params:
            from .hero_memories import jax_encode
            context_token=context_token+jax_encode(params,memory_templates,embed,linear)
        if reward_rows is not None:
            ids=reward_rows[:,:,0]
            scalars=(jnp.log1p(reward_rows[:,:,1:].astype(jnp.float32))*.2).astype(jnp.bfloat16)
            encoded=jnp.tanh(linear(jnp.concatenate((embed(params['template.weight'],ids).astype(jnp.bfloat16),scalars),-1),'reward_encoder'))
            context_token=context_token+linear((encoded*(ids!=0)[...,None]).sum(1),'reward_projection')
        mixed=jnp.concatenate((context_token[:,None,:],shop,board,choice),1).astype(jnp.bfloat16)
        attention_present=present
        if params['positions'].shape[0]==11:
            tokens=mixed[:,1:]
            groups=((1,9),(9,15),(22,32))
            pooled=[(mixed[:,s:e]*present[:,s:e,None]).sum(1,keepdims=True)/(e-s) for s,e in groups]
            mixed=jnp.concatenate((mixed[:,:1],pooled[0],pooled[1],mixed[:,15:22],pooled[2]),1)
            attention_present=jnp.concatenate((present[:,:1],present[:,1:9].any(1,keepdims=True),
                present[:,9:15].any(1,keepdims=True),present[:,15:22],present[:,22:32].any(1,keepdims=True)),1)
        mixed=mixed+params['positions'].astype(jnp.bfloat16);n=mixed.shape[1]
        def norm(x,name):
            from .fused_norm import layer_norm
            return layer_norm(x.astype(jnp.bfloat16),params[name+'.weight'],params[name+'.bias'])
        layers=sum(k.endswith('.qkv.bias') for k in params)
        if 'relations.0.relation_bias' in params:
            ids=jnp.pad(templates,((0,0),(1,0)))
            same=(ids[:,:,None]==ids[:,None,:])&(ids[:,:,None]!=0)&(ids[:,None,:]!=0)
            relations=jnp.array(relation_layout())
        film=None
        if 'film.weight' in params:
            film=(params['hero.weight'][hero].astype(jnp.bfloat16)@params['film.weight'].astype(jnp.bfloat16).T+params['film.bias'].astype(jnp.bfloat16)).reshape(b,layers,4,d)
        if 'film_table.weight' in params:
            film=params['film_table.weight'][hero].astype(jnp.bfloat16).reshape(b,layers,4,d)
        def modulated(x,name,i,j):
            x=norm(x,name)
            return x if film is None else x*(jnp.bfloat16(1)+film[:,i,j,None])+film[:,i,j+1,None]
        for i in range(layers):
            if i==1 and 'core_positions' in params:
                tokens=mixed[:,1:]
                groups=((1,9),(9,15),(22,32))
                pooled=[(mixed[:,s:e]*present[:,s:e,None]).sum(1,keepdims=True)/(e-s) for s,e in groups]
                mixed=jnp.concatenate((mixed[:,:1],pooled[0],pooled[1],mixed[:,15:22],pooled[2]),1)+params['core_positions'].astype(jnp.bfloat16)
                attention_present=jnp.concatenate((present[:,:1],present[:,1:9].any(1,keepdims=True),
                    present[:,9:15].any(1,keepdims=True),present[:,15:22],present[:,22:32].any(1,keepdims=True)),1)
                n=11
            name=f'relations.{i}'
            h1=modulated(mixed,name+'.norm1',i,0)
            if n==32 and d==128 and name+'.relation_bias' not in params:
                from .fused_attention import attention
                qkv=(h1.reshape(-1,d).astype(jnp.bfloat16)@params[name+'.qkv.weight'].astype(jnp.bfloat16).T).reshape(b,n,3*d)
                y=attention(qkv,attention_present,params[name+'.qkv.bias'])
            else:
                qkv=linear(h1,name+'.qkv')
                q,k,v=jnp.transpose(qkv.reshape(b,n,3,4,d//4),(2,0,3,1,4))
                scores=(q@jnp.swapaxes(k,-1,-2)).astype(jnp.float32)/(d//4)**.5
                if name+'.relation_bias' in params:
                    scores=scores+params[name+'.relation_bias'][:,relations][None]
                    scores=scores+params[name+'.same_template_bias'][None,:,None,None]*same[:,None]
                weights=jax.nn.softmax(jnp.where(attention_present[:,None,None,:],scores,-1e9),axis=-1).astype(jnp.bfloat16)
                y=jnp.transpose(weights@v,(0,2,1,3)).reshape(b,n,d)
            mixed=mixed+linear(y,name+'.proj')
            mixed=mixed+linear(jax.nn.gelu(linear(modulated(mixed,name+'.norm2',i,2),name+'.ff1')),name+'.ff2')
        if n==11:
            mixed=jnp.concatenate((mixed[:,:1],tokens[:,:8]+mixed[:,1:2],tokens[:,8:14]+mixed[:,2:3],
                mixed[:,3:10],tokens[:,21:]+mixed[:,10:11]),1)
        tokens=mixed[:,1:]
    else:
        tokens = jnp.concatenate((shop,board,choice),1)
    if 'local_head.0.weight' in params:
        x=norm(mixed,'final_norm');pooled=[];counts=[]
        for start,end in ((0,8),(8,14),(14,21),(21,31)):
            weight=present[:,1+start:1+end].astype(x.dtype)
            pooled.append((x[:,1+start:1+end]*weight[:,:,None]).sum(1)/(end-start))
            counts.append(weight.sum(1,keepdims=True)/(end-start))
        context=jax.nn.gelu(norm(linear(jnp.concatenate([x[:,0],*pooled,*counts],-1),'readout.0'),'readout.1'))
        kinds,rows=action_layout()
        weight=params['local_head.0.weight'].astype(jnp.bfloat16)
        base_proj=(context.astype(jnp.bfloat16)@weight[:,:d].T+
                   x[:,0].astype(jnp.bfloat16)@weight[:,2*d:3*d].T+
                   params['local_head.0.bias'].astype(jnp.bfloat16))[:,None,:]
        source=x.astype(jnp.bfloat16)@weight[:,d:2*d].T
        if 'candidate_heads.weight' in params:
            projected=base_proj+source
            logits=linear(jax.nn.gelu(projected),'candidate_heads')[:,jnp.array(rows),jnp.array(kinds)].astype(jnp.float32)
        else:
            kind=params['kind_embedding.weight'][jnp.array(kinds)]
            projected=base_proj+_row_gatherer()(source)+(kind.astype(jnp.bfloat16)@weight[:,3*d:].T)[None]
            hidden=jax.nn.gelu(projected)
            logits=linear(hidden,'local_head.2').astype(jnp.float32).squeeze(-1)
            if 'hero_local.weight' in params:
                logits=logits+(hidden*params['hero_local.weight'][hero,None].astype(jnp.bfloat16)).sum(-1).astype(jnp.float32)
        logits=jnp.where(mask,logits,-1e9)
        num_kinds=params['kind_head.bias'].shape[0]
        groups=[[i for i,v in enumerate(kinds) if v==k] for k in range(num_kinds)]
        max_group=max(len(group) for group in groups)
        group_indices=jnp.array([group+[0]*(max_group-len(group)) for group in groups])
        group_valid=jnp.array([[True]*len(group)+[False]*(max_group-len(group)) for group in groups])
        grouped_logits=jnp.where(group_valid[None],logits[:,group_indices],-jnp.inf)
        grouped_mask=mask[:,group_indices]&group_valid[None]
        normalization=jax.scipy.special.logsumexp(grouped_logits,-1)
        maximum=grouped_logits.max(-1)
        valid=grouped_mask.any(-1)
        numbers=jnp.maximum(grouped_mask.sum(-1),1)
        evidence=params['kind_evidence'][0]*maximum+params['kind_evidence'][1]*(normalization-jnp.log(numbers))
        kind_logits=linear(context,'kind_head').astype(jnp.float32)
        if 'hero_kind.weight' in params:
            delta=params['hero_kind.weight'][hero].reshape(b,params['kind_head.bias'].shape[0],d+1)
            kind_logits=kind_logits+(delta[:,:,:d]*context.astype(jnp.float32)[:,None]).sum(-1)+delta[:,:,d]
        kp=jax.nn.log_softmax(jnp.where(valid,kind_logits+jnp.where(valid,evidence,0),-1e9),-1)
        value_logits = None
        if 'critic.bins' in params:
            critic_context=jax.lax.stop_gradient(context) if detach_critic else context
            critic_hidden=jax.nn.gelu(norm(linear(critic_context,'critic.net.0'),'critic.net.1'))
            value_logits=linear(critic_hidden,'critic.net.3').astype(jnp.float32)
            bins=jax.lax.stop_gradient(params['critic.bins']).astype(jnp.float32)
            value=(jax.nn.softmax(value_logits,axis=-1)*bins).sum(-1)
        elif 'critic.base.weight' in params:
            base_context=jax.lax.stop_gradient(context) if detach_critic else context
            critic_context=jnp.concatenate((features.astype(jnp.bfloat16),jax.lax.stop_gradient(context).astype(jnp.bfloat16)),-1)
            residual=linear(jnp.tanh(linear(jnp.tanh(linear(critic_context,'critic.residual.0')),'critic.residual.2')),'critic.residual.4')
            value=linear(base_context,'critic.base').astype(jnp.float32)+residual.astype(jnp.float32)
        elif 'critic.0.weight' in params:
            critic_context=jnp.concatenate((features.astype(jnp.bfloat16),jax.lax.stop_gradient(context).astype(jnp.bfloat16)),-1)
            value=linear(jnp.tanh(linear(jnp.tanh(linear(critic_context,'critic.0')),'critic.2')),'critic.4')
        else:
            critic_context=jax.lax.stop_gradient(context) if detach_critic else context
            value=linear(critic_context,'critic')
        policy_logits=jnp.where(mask,logits-normalization[:,jnp.array(kinds)]+kp[:,jnp.array(kinds)],-1e9)
        value=value.astype(jnp.float32).squeeze(-1) if value.ndim>1 else value.astype(jnp.float32)
        if return_value_logits:
            return policy_logits,value,value_logits
        return policy_logits,value
    x = jnp.concatenate((context,tokens.reshape(b,-1)),-1)
    hidden = jnp.tanh(linear(jnp.tanh(linear(x,'body.0')),'body.2'))
    kinds,rows = action_layout()
    tokens = jnp.concatenate((jnp.zeros_like(tokens[:,:1]),tokens),1)
    query = linear(hidden,'query').reshape(b,-1,d)
    logits = linear(hidden,'actor').astype(jnp.float32)+(query[:,jnp.array(kinds)]*tokens[:,jnp.array(rows)]).astype(jnp.float32).sum(-1)/(d**.5)
    critic_hidden=jax.lax.stop_gradient(hidden) if detach_critic else hidden
    return jnp.where(mask,logits,-1e9),linear(critic_hidden,'critic').astype(jnp.float32).squeeze(-1)
