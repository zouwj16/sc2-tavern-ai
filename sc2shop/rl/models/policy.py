"""Shared entity encoder, order-sensitive card contents, typed action policy."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Formal initial copies (template, expansion pack, copies), independent of
# live pools and training interventions. Embedded for standalone inference.
STANDARD_POOL = (
    (1, 1, 16), (2, 1, 16), (3, 1, 15), (4, 1, 15), (5, 1, 15),
    (6, 1, 15), (7, 1, 13), (8, 1, 13), (9, 1, 13), (10, 1, 13),
    (11, 1, 11), (12, 1, 11), (13, 1, 11), (14, 1, 11), (15, 1, 11),
    (16, 1, 9), (17, 1, 9), (18, 1, 9), (19, 1, 9), (20, 1, 6),
    (21, 1, 6), (22, 1, 6), (23, 1, 16), (24, 1, 16), (25, 1, 15),
    (26, 1, 15), (27, 1, 15), (28, 1, 15), (29, 1, 13), (30, 1, 13),
    (31, 1, 13), (32, 1, 13), (33, 1, 11), (34, 1, 11), (35, 1, 11),
    (36, 1, 11), (37, 1, 11), (38, 1, 9), (39, 1, 9), (40, 1, 9),
    (41, 1, 9), (42, 1, 6), (43, 1, 6), (44, 1, 6), (45, 1, 16),
    (46, 1, 16), (47, 1, 15), (48, 1, 15), (49, 1, 15), (50, 1, 15),
    (51, 1, 13), (52, 1, 13), (53, 1, 13), (54, 1, 13), (55, 1, 11),
    (56, 1, 11), (57, 1, 11), (58, 1, 11), (59, 1, 11), (60, 1, 9),
    (61, 1, 9), (62, 1, 9), (63, 1, 9), (64, 1, 6), (65, 1, 6),
    (66, 1, 6), (67, 1, 16), (68, 1, 15), (69, 1, 13), (70, 1, 13),
    (71, 1, 11), (72, 1, 11), (73, 1, 9), (74, 1, 9), (75, 1, 9),
    (76, 1, 6), (77, 1, 6), (78, 2, 1), (95, 4, 16), (96, 4, 13),
    (97, 4, 11), (98, 4, 11), (99, 4, 9), (100, 4, 6), (101, 5, 16),
    (102, 5, 15), (103, 5, 13), (104, 5, 13), (105, 5, 11), (106, 5, 11),
    (107, 5, 9), (108, 5, 9), (109, 6, 16), (110, 6, 11), (111, 6, 11),
    (112, 6, 9), (113, 6, 9), (114, 6, 6), (115, 7, 15), (116, 7, 13),
    (117, 7, 11), (118, 7, 6), (119, 8, 13), (120, 8, 11), (121, 8, 9),
    (122, 8, 6), (123, 9, 15), (124, 9, 11), (125, 9, 9), (126, 9, 6),
    (127, 10, 16), (128, 10, 15), (129, 10, 13), (130, 10, 11), (131, 10, 9),
    (132, 10, 6), (133, 11, 13), (134, 11, 11), (135, 11, 9), (136, 11, 6),
    (137, 12, 13), (140, 12, 6), (143, 12, 6), (146, 12, 6),
)


class _ExpandSequences(torch.autograd.Function):
    """Gather repeated sequences with a stable, atomics-free first derivative.

    CUDA index_select backward normally sums repeated rows using atomic adds.
    A stable grouping plus segmented reduction fixes the addition order without
    enabling global deterministic-mode changes to unrelated policy operators.
    """
    @staticmethod
    def forward(ctx, encoded, indices, grouped_indices, counts):
        ctx.save_for_backward(grouped_indices, counts)
        return encoded.index_select(0, indices)

    @staticmethod
    def backward(ctx, gradient):
        grouped_indices, counts = ctx.saved_tensors
        grouped = gradient.index_select(0, grouped_indices)
        # counts are constructed by collate, all positive and sum to len(rows).
        reduced = torch.segment_reduce(grouped, 'sum', lengths=counts, axis=0, unsafe=True)
        return reduced, None, None, None


class _SmallTableLookup(torch.autograd.Function):
    """Exact embedding lookup for a few-row table indexed per attention pair.

    embedding_dense_backward sorts millions of indices into a handful of rows
    and dominated the update. A one-hot product gives the same gradient in a
    fixed (atomics-free) summation order; the forward is unchanged.
    """
    @staticmethod
    def forward(ctx, weight, indices, padding_idx):
        ctx.save_for_backward(indices)
        ctx.rows, ctx.padding_idx = weight.shape[0], padding_idx
        return F.embedding(indices, weight)

    @staticmethod
    def backward(ctx, gradient):
        indices, = ctx.saved_tensors
        one_hot = F.one_hot(indices.reshape(-1), ctx.rows).to(gradient.dtype)
        grad = one_hot.T @ gradient.reshape(-1, gradient.shape[-1])
        if ctx.padding_idx is not None:
            grad[ctx.padding_idx] = 0
        return grad, None, None


def small_table_lookup(embedding, indices):
    return _SmallTableLookup.apply(embedding.weight, indices, embedding.padding_idx)


def collate(observations, device, deduplicate=False):
    out = {k: torch.as_tensor(np.stack([o[k] for o in observations]), device=device)
           for k in ('cards', 'ids', 'present', 'global', 'mask')}
    for key in ('links', 'pool', 'heroes', 'hero_features'):
        if key in observations[0]:
            out[key] = torch.as_tensor(np.stack([o[key] for o in observations]), device=device)
    sequences = [seq for o in observations for seq in [o['context']]+o['sequences']]
    if deduplicate:
        # Recompute unique inputs in EVERY minibatch with gradients enabled.
        # Stable segmented backward sums all occurrences, including empty slots.
        unique, lookup, indices = [], {}, []
        for seq in sequences:
            seq = np.asarray(seq, dtype=np.float32)
            key = (len(seq), seq.tobytes())
            if key not in lookup:
                lookup[key] = len(unique)
                unique.append(seq)
            indices.append(lookup[key])
        out.update(collate_sequences(unique, device))
        out['sequence_indices'] = torch.as_tensor(indices, device=device)
        out['sequence_groups'] = torch.as_tensor(np.argsort(indices, kind='stable'), device=device)
        out['sequence_counts'] = torch.as_tensor(np.bincount(indices, minlength=len(unique)), device=device)
    else:
        out.update(collate_sequences(sequences, device))
    return out


def collate_sequences(sequences, device):
    lengths = np.asarray([len(s) for s in sequences], dtype=np.int64)
    padded = np.zeros((len(sequences), int(lengths.max()), 3), dtype=np.float32)
    for i, seq in enumerate(sequences): padded[i, :len(seq)] = seq
    return dict(sequence=torch.as_tensor(padded, device=device),
                lengths=torch.as_tensor(lengths))  # packed GRU requires CPU lengths


# Card rows: zone 0 shop, 1 reserve, 2 board, 3 option; slots are 1-based
# (options 1-32). Policy.forward rejects coordinates outside this table, so
# they fail instead of aliasing another position.
POSITION_ZONES, POSITION_SLOTS = 4, 33
# Attention token classes for the zone-pair prior: global, shop, reserve,
# board, option, hero, register.
TOKEN_CLASSES = 7
# Fixed packed card-row count for fixed-shape (CUDA graph) inference. Whole
# games use at most 15 rows (present + action-referenced); eager forward packs
# to the batch maximum instead. Larger batches fall back to the eager policy.
ENTITY_CAPACITY = 24


def card_coordinates(cards):
    return torch.expm1(cards[:, :, 0]).round().long(), torch.expm1(cards[:, :, 1]).round().long()


def gather_rows(tensor, rows):
    """tensor[b, rows[b, i], ...] for per-sample row indices [b, m]."""
    index = rows.reshape(*rows.shape, *([1]*(tensor.dim()-2))).expand(*rows.shape, *tensor.shape[2:])
    return tensor.gather(1, index)


def upgrade_structured_v3_state(model, state):
    """Load a structured-v3 state_dict into a structured-v4 policy.

    Only the zero-initialized position tables and zone-pair attention biases
    are new; everything else must match exactly, so the upgraded policy
    computes the v3 function (entity packing only reorders float sums).
    """
    if not model.entity_v4:
        raise ValueError('Target policy is not structured-v4')
    added = model.v4_parameter_names()
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or set(result.missing_keys) != set(added):
        raise ValueError('Not a structured-v3 state: missing {} unexpected {}'.format(
            result.missing_keys, result.unexpected_keys))
    with torch.no_grad():
        for name in added: model.get_parameter(name).zero_()
    return model


class RelationBlock(nn.Module):
    def __init__(self, width, heads=4, relation_types=15, same_template=False, token_classes=0):
        super().__init__()
        self.width, self.heads = width, heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3*width), nn.Linear(width, width)
        self.ff = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(), nn.Linear(2*width, width))
        self.relation = nn.Embedding(relation_types, heads)
        nn.init.zeros_(self.relation.weight)
        if same_template:
            # Additive: template equality never overwrites distance/target edges.
            self.template_relation = nn.Embedding(2, heads, padding_idx=0)
            nn.init.zeros_(self.template_relation.weight)
        if token_classes:
            # Zone-pair prior (structured-v4): one bias per head for each
            # (query class, key class), e.g. option -> board or reserve -> board.
            self.class_relation = nn.Parameter(torch.zeros(heads, token_classes, token_classes))

    def forward(self, x, relations, key_present=None, same_template=None, classes=None):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        bias = small_table_lookup(self.relation, relations).permute(0, 3, 1, 2)
        if same_template is not None:
            bias = bias + small_table_lookup(self.template_relation, same_template.long()).permute(0, 3, 1, 2)
        if classes is not None:
            # One-hot classes [b, n, c]: two small matmuls, no per-pair lookup.
            bias = bias + torch.einsum('bqc,hcd,bkd->bhqk', classes, self.class_relation, classes)
        if key_present is not None:
            bias = bias.masked_fill(~key_present[:, None, None, :], float('-inf'))
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(h)
        return x + self.ff(self.norm2(x))


class Policy(nn.Module):
    def __init__(self, schema, card_dim, global_dim, width=128, layers=2, algorithm='ppo', value_channels=1, unit_embedding_rank=None, hero_readout=False):
        super().__init__()
        self.spec = dict(card_dim=card_dim, global_dim=global_dim, width=width, layers=layers)
        if type(value_channels) is not int or value_channels < 1:
            raise ValueError('value_channels must be a positive integer')
        if value_channels != 1: self.spec['value_channels'] = value_channels
        # Execution setting only: keep parameter names and checkpoint spec intact.
        self.factor_action_head = False
        # structured-v4 only: drop card rows whose outputs are never used.
        self.pack_entities = True
        # structured-v3 keeps every v2 mechanism and adds modules at the end of
        # __init__, so v2 parameter order, shapes and checkpoints are unchanged.
        # structured-v4 extends v3 the same way (see _init_v4).
        self.entity_v4 = schema.get('policy_architecture') == 'structured-v4'
        self.entity_v3 = schema.get('policy_architecture') == 'structured-v3' or self.entity_v4
        self.entity_v2 = schema.get('policy_architecture') == 'structured-v2' or self.entity_v3
        self.hero_readout = hero_readout
        if hero_readout:
            if not self.entity_v3: raise ValueError('Hero readout requires structured-v3/v4 entities')
            self.spec['hero_readout'] = True
        # Static formal initial counts replace all live count channels. Keep
        # checkpoint shapes and standalone inference independent of native data.
        self.pool_observation_masked = False
        self.pool_observation_mode = 'standard-initial-v1'
        if self.entity_v2:
            self.pool_card_column = schema['card_features'].index('pool_remaining')
            self.pool_global_column = schema['global_features'].index('pool_total')
            columns = [schema['global_features'].index('pack:'+str(i)) for i in range(1,13)]
            self.register_buffer('pool_pack_columns', torch.tensor(columns), persistent=False)
            pool = torch.zeros(12, schema['pool_size']+5)
            for template, pack, copies in STANDARD_POOL:
                pool[pack-1, template] = copies
            self.register_buffer('standard_pool', pool, persistent=False)
            self.pool_size = schema['pool_size']
        embed, hidden = (32, 64) if self.entity_v3 else (24, 32)
        self.unit = nn.Embedding(schema['vocab_size'], embed, padding_idx=0)
        self.sequence = nn.GRU(embed+2, hidden, batch_first=True)
        self.template = nn.Embedding(schema['pool_size']+5, embed, padding_idx=0)
        self.card = nn.Sequential(nn.Linear(card_dim+embed+hidden+embed, width), nn.LayerNorm(width), nn.GELU())
        self.global_encoder = nn.Sequential(nn.Linear(global_dim+hidden+(32 if self.entity_v2 else 0), width), nn.LayerNorm(width), nn.GELU())
        if self.entity_v2:
            self.pool_encoder = nn.Sequential(nn.Linear(embed+1, 32), nn.GELU())
            self.final_norm = nn.LayerNorm(width)
            self.action_variant = nn.Embedding(7, 16, padding_idx=0)
            # Hero-slot entities follow the 53 card rows. Empty slots are masked
            # keys, so these weights receive no gradient until heroes exist.
            self.hero_embedding = nn.Embedding(schema['hero_vocab_size'], 24, padding_idx=0)
            self.hero = nn.Sequential(nn.Linear(len(schema['hero_features'])+24, width), nn.LayerNorm(width), nn.GELU())
        self.entity_link_relations = schema.get('entity_link_relations', False)
        self.blocks = nn.ModuleList([RelationBlock(width, relation_types=16 if self.entity_link_relations else 15,
                                                  same_template=self.entity_v2,
                                                  token_classes=TOKEN_CLASSES if self.entity_v4 else 0)
                                    for _ in range(layers)])
        kinds = list(dict.fromkeys(a['kind'] for a in schema['actions']))
        self.kinds = kinds
        self.kind_embedding = nn.Embedding(len(kinds), 16)
        self.kind_head = nn.Linear(width, len(kinds))
        self.action_head = nn.Sequential(nn.Linear(width*3+16, width), nn.GELU(), nn.Linear(width, 1))
        self.value_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, value_channels))
        source, target, types, variants = [], [], [], []
        for a in schema['actions']:
            k, i, j = a['kind'], a['index'], a['target']
            s = 1+i-1 if k in ('buy', 'reserve') else 1+8+i-1 if k in ('play', 'sell_reserve') else 1+14+i-1 if k in ('sell', 'upgrade_card', 'position') else 1+21+i-1 if k == 'choose' else 0
            t = 0
            variant = 0
            if self.entity_v2:
                if k == 'hero_skill':
                    if i != 0 or j != 0:
                        raise ValueError('Hero activation must not carry a target')
                    variant = 3
                    s = 54  # First (and only active) hero entity.
                elif k == 'choice_button':
                    if i not in (0, 2):
                        raise ValueError('Unknown footer action')
                    variant = 1 if i == 0 else 2
            source.append(s); target.append(t); types.append(kinds.index(k)); variants.append(variant)
        self.register_buffer('source', torch.tensor(source))
        self.register_buffer('target', torch.tensor(target))
        self.register_buffer('types', torch.tensor(types))
        self.register_buffer('membership', torch.tensor(types)[:, None] == torch.arange(len(kinds))[None, :])
        if self.entity_v2:
            self.register_buffer('variants', torch.tensor(variants))
        # Near-uniform within each legal kind regardless of candidate count.
        nn.init.orthogonal_(self.action_head[-1].weight, .01)
        nn.init.zeros_(self.action_head[-1].bias)
        nn.init.orthogonal_(self.kind_head.weight, .01)
        nn.init.zeros_(self.kind_head.bias)
        if self.entity_v3:
            self._init_v3(schema, embed, width)
        if self.entity_v4:
            self._init_v4(width)
        if unit_embedding_rank is not None:
            from .compact import compress
            compress(self, dict(adapter_version=1, unit_embedding_rank=unit_embedding_rank))
            # Finite random initialization also supports a new compact model;
            # archived factors subsequently replace these tensors strictly.
            nn.init.normal_(self.unit.left, std=1/math.sqrt(unit_embedding_rank))
            nn.init.normal_(self.unit.right)
            with torch.no_grad(): self.unit.left[0].zero_()
            self.spec['unit_embedding_rank'] = unit_embedding_rank
        self.configure_algorithm(algorithm)

    def configure_algorithm(self, algorithm):
        """Configure after strict BC loading; ordinary PPO checkpoints stay unchanged."""
        if algorithm not in ('ppo', 'ppg', 'pqn'):
            raise ValueError('Unknown learning algorithm: ' + algorithm)
        self.algorithm = algorithm
        self.aux_phase = False
        self.aux_prediction = None
        if algorithm != 'ppo':
            self.spec['algorithm'] = algorithm
        if algorithm == 'ppg' and not hasattr(self, 'aux_value_head'):
            import copy
            self.aux_value_head = copy.deepcopy(self.value_head)

    def _init_v3(self, schema, embed, width):
        # (1) Compositional effect semantics: every template's rule DSL is
        # encoded from a shared token vocabulary and added to the template,
        # effect:<t> and template:<t> embeddings. Cards that are rarely or never
        # offered still share meaning with cards that were trained.
        catalog = schema['effect_catalog']
        rows = catalog['templates']
        length = max(len(r) for r in rows)
        tokens = torch.zeros(len(rows), length, dtype=torch.long)
        values = torch.zeros(len(rows), length)
        for i, row in enumerate(rows):
            tokens[i, :len(row)] = torch.tensor([t for t, _ in row])
            values[i, :len(row)] = torch.tensor([v for _, v in row])
        if len(rows) > schema['pool_size']+5 or tokens.max() >= len(catalog['vocabulary']):
            raise ValueError('Effect catalog does not match the template table')
        # Static schema data: rebuilt from the (hashed) schema, not checkpointed.
        self.register_buffer('effect_tokens', tokens, persistent=False)
        self.register_buffer('effect_values', torch.sign(values)*torch.log1p(values.abs()), persistent=False)
        vocabulary = {name: i for i, name in enumerate(schema['structured_tokens'])}
        rows_e = [(vocabulary['effect:'+str(t)], t) for t in range(1, len(rows)) if 'effect:'+str(t) in vocabulary]
        rows_t = [(vocabulary['template:'+str(t)], t) for t in range(1, len(rows)) if 'template:'+str(t) in vocabulary]
        for name, pairs in (('effect', rows_e), ('template', rows_t)):
            self.register_buffer(name+'_token_rows', torch.tensor([r for r, _ in pairs], dtype=torch.long), persistent=False)
            self.register_buffer(name+'_token_templates', torch.tensor([t for _, t in pairs], dtype=torch.long), persistent=False)
        self.effect_token = nn.Embedding(len(catalog['vocabulary']), 32, padding_idx=0)
        self.effect_value = nn.Linear(1, 32)
        self.effect_conv = nn.ModuleList([nn.Conv1d(32, 64, 3, padding=1), nn.Conv1d(64, 64, 3, padding=1)])
        self.effect_out = nn.Sequential(nn.Linear(128, embed), nn.LayerNorm(embed))
        self.effect_to_sequence = nn.Linear(embed, embed)
        self.template_to_sequence = nn.Linear(embed, embed)
        # (2) A learned register token is always a valid key, so attention is
        # never forced to distribute all mass over the present entities.
        self.register_token = nn.Parameter(torch.zeros(1, 1, width))
        nn.init.normal_(self.register_token, std=.02)
        # (3) Cardinality-aware readout: zone sums are divided by fixed slot
        # capacities (not counts), plus explicit occupancy fractions.
        self.readout = nn.Sequential(nn.Linear((5+int(self.hero_readout))*width+4, width), nn.LayerNorm(width), nn.GELU())
        # (4) Kind choice comes from the context; candidate evidence (best and
        # log-mean-exp logits) enters only through zero-initialized per-kind gates.
        self.kind_evidence = nn.Parameter(torch.zeros(2, len(self.kinds)))

    def effect_semantics(self):
        """Per-template semantic vectors [templates, embed]; row 0 is zero."""
        tokens = self.effect_tokens
        valid = (tokens > 0).unsqueeze(1)
        h = self.effect_token(tokens) + self.effect_value(self.effect_values.unsqueeze(-1))
        h = h.transpose(1, 2) * valid
        for i, conv in enumerate(self.effect_conv):
            out = F.gelu(conv(h)) * valid
            h = out if i == 0 else h + out
        mean = h.sum(-1) / valid.sum(-1).clamp_min(1)
        peak = h.masked_fill(~valid, float('-inf')).amax(-1)
        semantic = self.effect_out(torch.cat((mean, peak), -1))
        return semantic * (torch.arange(len(tokens), device=tokens.device) > 0).unsqueeze(-1)

    def _unit_table(self, semantic):
        table = self.unit.weight.index_add(0, self.effect_token_rows,
                                           self.effect_to_sequence(semantic[self.effect_token_templates]))
        return table.index_add(0, self.template_token_rows,
                               self.template_to_sequence(semantic[self.template_token_templates]))

    def _init_v4(self, width):
        # Physical position as a category: zone (shop, reserve, board, option)
        # plus a zone-specific slot offset, instead of only two log-scaled
        # numbers in a shared linear input. The shared zone term is the prior
        # that slots of one zone are alike: rare slots (late options, board 7)
        # start from their zone's vector and learn only their difference.
        # Zero initialization keeps a loaded structured-v3 checkpoint's outputs
        # exactly unchanged.
        self.zone_embedding = nn.Embedding(POSITION_ZONES, width)
        self.slot_embedding = nn.Embedding(POSITION_ZONES*POSITION_SLOTS, width)
        nn.init.zeros_(self.zone_embedding.weight)
        nn.init.zeros_(self.slot_embedding.weight)

    def v4_parameter_names(self):
        return (['zone_embedding.weight', 'slot_embedding.weight']
                + ['blocks.{}.class_relation'.format(i) for i in range(len(self.blocks))])

    def position_table(self):
        """[zones*slots, width]: zone vector + zone-specific slot offset."""
        return self.slot_embedding.weight + self.zone_embedding.weight.repeat_interleave(POSITION_SLOTS, 0)

    def _template_table(self, semantic):
        return self.template.weight + F.pad(semantic, (0, 0, 0, self.template.num_embeddings-len(semantic)))

    def encode_sequences(self, seq, lengths, semantic=None):
        if self.entity_v3:
            semantic = self.effect_semantics() if semantic is None else semantic
            u = F.embedding(seq[:, :, 0].long(), self._unit_table(semantic), padding_idx=0)
        else:
            u = self.unit(seq[:, :, 0].long())
        counts = seq[:, :, 1].float()
        extra = torch.stack((counts.sign()*torch.log1p(counts.abs()), seq[:, :, 2].float()), -1)
        packed = nn.utils.rnn.pack_padded_sequence(torch.cat((u, extra), -1), lengths, batch_first=True, enforce_sorted=False)
        _, order = self.sequence(packed)
        unit_counts = counts * (seq[:, :, 2] < 2)
        bag = (u * unit_counts.unsqueeze(-1)).sum(1) / unit_counts.sum(1).clamp_min(1).unsqueeze(-1)
        return order.squeeze(0), bag

    def forward(self, obs, references=None):
        cards, ids = obs['cards'], obs['ids']
        b, n, _ = cards.shape
        if 'sequence_encoding' in obs and (self.training or torch.is_grad_enabled()):
            raise ValueError('Cached sequence encodings cannot be used for optimization')
        # One effect-semantics pass shared by the sequence and entity encoders.
        semantic = self.effect_semantics() if self.entity_v3 else None
        order, bag = (obs['sequence_encoding'] if 'sequence_encoding' in obs else
                      self.encode_sequences(obs['sequence'], obs['lengths'], *([] if semantic is None else [semantic])))
        if 'sequence_indices' in obs:
            if 'sequence_encoding' in obs:
                raise ValueError('Cannot combine frozen encodings and sequence deduplication')
            expanded = _ExpandSequences.apply(torch.cat((order, bag), -1),
                                             obs['sequence_indices'], obs['sequence_groups'],
                                             obs['sequence_counts'])
            order, bag = expanded[:, :self.sequence.hidden_size], expanded[:, self.sequence.hidden_size:]
        trusted=obs.get('_validated_inputs',False)
        if not trusted and not obs['mask'].any(-1).all():
            raise ValueError('Policy received terminal/all-illegal observation')
        # Eager forward packs to the batch's own maximum row count.
        capacity = obs['_entity_capacity'] if trusted else self.check_entities(obs,references) if self.entity_v4 else None
        joint, value = self.forward_encoded(obs, order, bag, references, semantic, capacity)
        return torch.distributions.Categorical(logits=joint,validate_args=not trusted), value

    def entity_rows(self, obs, references=None):
        """[b, cards] rows whose outputs are used: present keys, readout rows
        and rows referenced by a legal action (e.g. an empty board slot)."""
        cards, mask = obs['cards'], obs['mask']
        source, target = references if references is not None else (self.source, self.target)
        source, target = source.to(mask.device), target.to(mask.device)
        tokens = torch.arange(1, cards.shape[1]+1, device=cards.device)
        referenced = ((source[:, None] == tokens) | (target[:, None] == tokens)).to(cards.dtype)
        referenced = (mask.to(cards.dtype) @ referenced) > 0
        occupied = torch.cat((cards[:, :21, 2] > 0, obs['present'][:, 21:]), 1)
        return obs['present'] | occupied | referenced

    def check_entities(self, obs, references=None):
        """Validate structured-v4 rows; return the packed row count needed.

        Data-dependent (synchronizing), so it runs outside forward_encoded and
        CUDA graph capture. Works on CPU copies of the inputs as well.
        """
        zone, slot = card_coordinates(obs['cards'])
        if ((zone < 0) | (zone >= POSITION_ZONES) | (slot < 0) | (slot >= POSITION_SLOTS)).any():
            raise ValueError('Card coordinates outside the structured-v4 position table')
        return max(1, int(self.entity_rows(obs, references).sum(1).max()))

    def forward_encoded(self, obs, order, bag, references=None, semantic=None, capacity=None):
        """Tensor-only heads; caller validates masks and encoding freshness.

        Kept separate for CUDA capture of a deterministic frozen-policy forward.
        Sequence encoding, input validation and stochastic sampling stay outside.
        structured-v4 packs card rows to `capacity` (default ENTITY_CAPACITY);
        callers must have checked that the needed rows fit (check_entities).
        """
        cards, ids = obs['cards'], obs['ids']
        globals_ = obs['global']
        if self.entity_v2:
            packs = (globals_.index_select(1, self.pool_pack_columns) > 0).to(self.standard_pool.dtype)
            standard = packs @ self.standard_pool
            pool = standard[:, :self.pool_size]
            cards = cards.clone()
            cards[:, :, self.pool_card_column] = standard.gather(1, ids[:, :, 0]).log1p()
            globals_ = globals_.clone()
            globals_[:, self.pool_global_column] = pool.sum(1).log1p()
        b, n, _ = cards.shape
        rows_total = n
        order = order.reshape(b, n+1, -1)
        if self.entity_v3:
            templates_table = self._template_table(self.effect_semantics() if semantic is None else semantic)
        else:
            templates_table = self.template.weight
        inputs = torch.cat((cards, F.embedding(ids[:, :, 0], templates_table, padding_idx=0),
                            order[:, 1:], bag.reshape(b, n+1, -1)[:, 1:]), -1)
        present, links = obs['present'], obs.get('links')
        occupied = torch.cat(((cards[:, :21, 2] > 0), present[:, 21:]), 1)
        source, target = references if references is not None else (self.source, self.target)
        types = self.types
        rows = None
        if self.entity_v4 and self.pack_entities:
            # Most rows are empty. Absent keys are masked and unused queries
            # feed nothing, so attending over only the needed rows leaves the
            # policy unchanged (up to float summation order).
            capacity = ENTITY_CAPACITY if capacity is None else capacity
            keep = self.entity_rows(obs, references)
            rows = torch.sort((~keep).to(torch.uint8), dim=1, stable=True).indices[:, :capacity]
            kept = keep.gather(1, rows)
            inputs, cards, ids, present, occupied = (gather_rows(t, rows) for t in (inputs, cards, ids, present, occupied))
            n = rows.shape[1]
            # Original token (card row + 1) -> packed token; 0 if dropped.
            packed = torch.where(kept, torch.arange(1, n+1, device=rows.device), 0)
            card_token = F.pad(rows.new_zeros(b, rows_total).scatter(1, rows, packed), (1, 0))
            if links is not None:
                links = card_token.gather(1, gather_rows(links, rows).long())
            heroes = obs['heroes'].shape[1] if self.entity_v2 else 0
            token = torch.cat((card_token, (n+1+torch.arange(heroes, device=rows.device)).expand(b, -1)), 1)
            source, target = token[:, source], token[:, target]
        h = self.card(inputs)
        # Physical coordinates travel with entities. Reordering input rows does
        # not change the game; physically swapping cards CAN change the game.
        zone, slot = card_coordinates(cards)
        if self.entity_v4:
            # One gather from the summed table; gradients reach both terms.
            h = h + F.embedding(zone*POSITION_SLOTS + slot, self.position_table())
        global_inputs = [globals_, order[:, 0]]
        if self.entity_v2:
            embedding = templates_table[:pool.shape[1]][None].expand(b, -1, -1)
            pool_entities = self.pool_encoder(torch.cat((embedding, pool.log1p().unsqueeze(-1)), -1))
            global_inputs.append((pool_entities*pool.unsqueeze(-1)).sum(1)/pool.sum(1, keepdim=True).clamp_min(1))
        x = torch.cat((self.global_encoder(torch.cat(global_inputs, -1)).unsqueeze(1), h), 1)
        board_pair = (zone[:, :, None] == 2) & (zone[:, None, :] == 2)
        rel = torch.where(board_pair, (slot[:, :, None]-slot[:, None, :]+7).clamp(1, 13), 0)
        rel = F.pad(rel, (1, 0, 1, 0))
        if self.entity_link_relations:
            # Explicit option -> affected board-card edges, in both directions.
            links = F.pad(links, (1, 0))
            edges = (links[:, :, None] == torch.arange(n + 1, device=cards.device)[None, None, :]) & (links[:, :, None] > 0)
            rel = torch.where(edges, 14, torch.where(edges.transpose(1, 2), 15, rel))
        key_present = same_template = classes = None
        if self.entity_v2:
            key_present = F.pad(present, (1, 0), value=True)
            templates = F.pad(ids[:, :, 0], (1, 0))
            same_template = ((templates[:, :, None] == templates[:, None, :]) &
                             (templates[:, :, None] > 0) & key_present[:, :, None] & key_present[:, None, :])
            heroes = obs['heroes']
            x = torch.cat((x, self.hero(torch.cat((obs['hero_features'], self.hero_embedding(heroes)), -1))), 1)
            k = heroes.shape[1]
            rel, same_template = F.pad(rel, (0, k, 0, k)), F.pad(same_template, (0, k, 0, k))
            key_present = torch.cat((key_present, heroes > 0), 1)
        if self.entity_v3:
            x = torch.cat((x, self.register_token.expand(b, -1, -1)), 1)
            rel, same_template = F.pad(rel, (0, 1, 0, 1)), F.pad(same_template, (0, 1, 0, 1))
            key_present = F.pad(key_present, (0, 1), value=True)
        if self.entity_v4:
            # Token classes: global 0, zones 1-4, heroes 5, register 6.
            classes = torch.cat((F.pad(zone+1, (1, 0)), torch.full((b, k), 5, device=zone.device),
                                 torch.full((b, 1), 6, device=zone.device)), 1)
            classes = F.one_hot(classes, TOKEN_CLASSES).to(x.dtype)
        for block in self.blocks: x = block(x, rel, key_present, same_template, classes=classes)
        if self.entity_v2:
            x = self.final_norm(x)
        context = x[:, 0]
        if self.entity_v3:
            # Rows: shop 0-7, reserve 8-13, board 14-20 (occupied cards), options 21-52.
            # Sums are divided by fixed slot capacities, packed or not.
            weight = occupied.to(x.dtype)
            pooled, counts = [], []
            for start, end in ((0, 8), (8, 14), (14, 21), (21, rows_total)):
                if rows is None:
                    w, entities = weight[:, start:end], x[:, 1+start:1+end]
                else:
                    w, entities = weight*((rows >= start) & (rows < end)), x[:, 1:1+n]
                pooled.append((entities*w.unsqueeze(-1)).sum(1)/(end-start))
                counts.append(w.sum(1, keepdim=True)/(end-start))
            readout_inputs = [context]+pooled+counts
            if self.hero_readout:
                # The active hero is the first hero slot, immediately after
                # the (possibly packed) cards. Mask absent heroes explicitly.
                readout_inputs.append(x[:, 1+n] * (heroes[:, :1] > 0).to(x.dtype))
            context = self.readout(torch.cat(readout_inputs, -1))
        take = (lambda t, index: t[:, index]) if rows is None else gather_rows
        kind_embedding = self.kind_embedding(types)
        if self.entity_v2:
            kind_embedding = kind_embedding + self.action_variant(self.variants)
        if self.factor_action_head:
            # Linear([context, source, target, kind]) is the sum of four
            # projections. Project shared entities once before action gathers.
            # Same learned tensors and gradients; float32 summation order differs.
            first, activation, last = self.action_head
            width = context.shape[-1]
            w = first.weight
            projected = (F.linear(context, w[:, :width], first.bias)[:, None]
                         + take(F.linear(x, w[:, width:2*width]), source)
                         + take(F.linear(x, w[:, 2*width:3*width]), target)
                         + F.linear(kind_embedding, w[:, 3*width:])[None])
            logits = last(activation(projected)).squeeze(-1)
        else:
            a = torch.cat((context[:, None].expand(-1, len(types), -1), take(x, source), take(x, target),
                           kind_embedding[None].expand(b, -1, -1)), -1)
            logits = self.action_head(a).squeeze(-1)
        joint = self.joint_logits(logits, context, obs['mask'])
        value = self.value_head(context).squeeze(-1)
        if self.algorithm == 'ppg' and self.aux_phase:
            self.aux_prediction = self.aux_value_head(context).squeeze(-1)
        if self.algorithm == 'pqn':
            # Dueling Q readout: retain the complete v4 hierarchical action
            # representation and its greedy ordering, plus the existing scalar
            # head as the state offset. Only legal advantages are centered.
            mask = obs['mask']
            center = joint.masked_fill(~mask, 0.).sum(-1) / mask.sum(-1)
            q = (value[:, None] + joint - center[:, None]).masked_fill(~mask, -1e9)
            # Categorical normalizes Q; max Q lets the learner recover its
            # absolute level without another forward pass or graph output.
            return q, q.amax(-1)
        return joint, value

    def joint_logits(self, logits, context, mask):
        """Factorized legal distribution, with candidate evidence in v2/v3."""
        masked = logits.masked_fill(~mask, -1e9)
        # Joint distribution: pi(kind|s) pi(candidate|kind,s), one forward pass.
        grouped = masked[:, :, None].masked_fill(~self.membership[None], -1e9)
        norm = torch.logsumexp(grouped, 1)
        legal_kinds = (mask[:, :, None] & self.membership[None]).any(1)
        kind_logits = self.kind_head(context)
        if self.entity_v3:
            count = (mask[:, :, None] & self.membership[None]).sum(1).clamp_min(1)
            evidence = (self.kind_evidence[0]*grouped.amax(1)
                        + self.kind_evidence[1]*(norm - count.to(logits.dtype).log()))
            kind_logits = kind_logits + torch.where(legal_kinds, evidence, 0.)
        elif self.entity_v2:
            count = (mask[:, :, None] & self.membership[None]).sum(1).clamp_min(1)
            # log-mean-exp transmits candidate quality while avoiding the
            # automatic preference for kinds with many interchangeable choices.
            kind_logits = kind_logits + norm - count.to(logits.dtype).log()
        kind_logp = F.log_softmax(kind_logits.masked_fill(~legal_kinds, -1e9), -1)
        joint = (masked - norm[:, self.types] + kind_logp[:, self.types]).masked_fill(~mask, -1e9)
        return joint
