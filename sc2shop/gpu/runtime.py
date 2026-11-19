"""Torch-owned storage and native CUDA entry points, with no per-step copies."""
from sc2shop.rounds import TRAINING_ROUNDS, score_weights
import ctypes as C
from pathlib import Path
import subprocess
import hashlib
import os

import numpy as np

from .tables import compile_tables
from sc2shop.native.reward_defaults import POWER_FLOOR_PENALTY_COEFFICIENT
from sc2shop.native.heroes import NAMES as HERO_NAMES

# CUDA compiler and target; override with SC2_NVCC / SC2_CUDA_ARCH (e.g. sm_89).
NVCC = os.environ.get('SC2_NVCC', '/usr/local/cuda/bin/nvcc')
SCIENCE_VESSEL_SKILL_MIN_TRAINING_ROUND = 9


def cuda_arch(device=None):
    configured = os.environ.get('SC2_CUDA_ARCH')
    if configured:
        return configured
    import torch
    major, minor = torch.cuda.get_device_capability(device)
    return f'sm_{major}{minor}'


def unit_descriptors(arrays,width=32):
    descriptors=np.empty((len(arrays['unit_flags']),width),np.float32)
    descriptors[:,:16]=(arrays['unit_flags'][:,None]>>np.arange(16))&1
    descriptors[:,16:20]=np.log1p(arrays['unit_values'])*.1
    descriptors[:,20:32]=np.random.default_rng(20261025).normal(0,.25,(len(descriptors),12))
    if width>32:descriptors[:,32:]=np.random.default_rng(20261026).normal(0,.25,(len(descriptors),width-32))
    descriptors[0]=0
    return descriptors


class StaticTables(C.Structure):
    _fields_ = [(name, C.c_void_p) for name in (
        'templates', 'template_units', 'template_custom', 'template_upgrades',
        'unit_flags', 'unit_values', 'player_defaults', 'position_defaults',
        'pool_copies', 'reward_values', 'public_values',
        'elite', 'morph', 'upgrade_definitions', 'terrazine', 'subscriptions',
        'score_units', 'buff_coefficients', 'score_parameters', 'combat_masks',
        'crowd_index', 'crowd_ids', 'compiled_buffs', 'airdrop_overrides', 'active_upgrades', 'policy_descriptors', 'buff_membership', 'card_reward_factors')]

class TrainingRules(C.Structure):
    _fields_ = [('weights', C.c_void_p), ('scale', C.c_float), ('floor', C.c_float * TRAINING_ROUNDS),
                ('floor_coefficient', C.c_float), ('turn_limit', C.c_int),
                ('freeze_end', C.c_int), ('shaping', C.c_int), ('hero_mask', C.c_uint64),
                ('banned_card_sales', C.c_void_p), ('science_vessel_skill_min_round', C.c_int),
                ('episode_rounds', C.c_int)]


def build(directory, tables, nvcc=None):
    nvcc = nvcc or NVCC
    arch = cuda_arch()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'generated_tables.h').write_text(tables.header, encoding='utf-8')
    sources = Path(__file__).parent
    library = directory / 'libtavern_gpu.so'
    digest = hashlib.sha256(tables.header.encode())
    debug_flags=['-lineinfo'] if os.environ.get('SC2_GPU_LINEINFO')=='1' else []
    if debug_flags:digest.update(b'lineinfo')
    for path in sorted(sources.iterdir()):
        if path.suffix in ('.cu', '.cuh') and path.name != 'score_cases.cu':
            digest.update(path.read_bytes())
    cache=os.environ.get('SC2_GPU_KERNEL_CACHE')
    if cache:
        import fcntl
        cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
        compiler=Path(nvcc).resolve()
        digest.update(f'{compiler}:{compiler.stat().st_mtime_ns}:O3,fast-math,c++17,{arch},fPIC'.encode())
        key=digest.hexdigest();library=cache/(key+'.so')
        with (cache/(key+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if library.exists():
                library.touch()
                return library
            temporary=cache/(key+'.tmp.so')
            subprocess.run([nvcc,'-O3',*debug_flags,'--use_fast_math','-std=c++17','-arch='+arch,
                            '-shared','-Xcompiler','-fPIC','-I',str(directory),
                            '-I',str(sources),str(sources/'kernels.cu'),'-o',str(temporary)],check=True)
            temporary.replace(library)
        # Retain 16 versions plus the active hour; prune only at compilation.
        import time
        with (cache/'prune.lock').open('a') as pruning:
            fcntl.flock(pruning,fcntl.LOCK_EX)
            previous=sorted((p for p in cache.glob('*.so') if p!=library and not p.name.endswith('.tmp.so')),
                            key=lambda p:p.stat().st_mtime,reverse=True)
            for old in previous[15:]:
                with old.with_suffix('.lock').open('a') as lock:
                    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    if old.stat().st_mtime<time.time()-3600:old.unlink()
        return library
    digest.update(arch.encode())
    stamp = directory / 'source.sha256'
    if library.exists() and stamp.exists() and stamp.read_text() == digest.hexdigest():
        return library
    subprocess.run([nvcc, '-O3', *debug_flags, '--use_fast_math', '-std=c++17', '-arch='+arch,
                    '-shared', '-Xcompiler', '-fPIC', '-I', str(directory),
                    '-I', str(sources), str(sources / 'kernels.cu'),
                    '-o', str(library)], check=True)
    stamp.write_text(digest.hexdigest())
    return library


class DeviceStorage:
    """Batched CUDA economy, observations and training rewards."""
    def __init__(self, batch, build_directory, *, device='cuda', pool_copies=None,
                 reward_parameters=None, buff_coefficients=None, round_score_weights=None,
                 unit_values=None, scale=10000., turn_limit=100, freeze_end=True, shaping=True, stack_bytes=16384, unit_encoding='ids', group_actions=False, policy_descriptors=None, hero_mask=None, card_race_multipliers=None, card_multipliers=None, training=False, episode_rounds=TRAINING_ROUNDS):
        if type(episode_rounds) is not int or episode_rounds < TRAINING_ROUNDS:
            raise ValueError('Evaluation must include at least the training round horizon')
        if training and episode_rounds != TRAINING_ROUNDS:
            raise ValueError('Extended round horizons are evaluation-only')
        self.episode_rounds = episode_rounds
        if hero_mask is None:
            from .hero_scope import hero_mask as supported_mask
            hero_mask = supported_mask({})
        import torch
        if not isinstance(hero_mask,int) or not 0 < hero_mask < (1<<len(HERO_NAMES)):
            raise ValueError('Hero scope must select at least one supported hero')
        self.batch = batch
        self.scenario_reset = None
        self.banned_card_sales = ()
        self.sale_ban_bitmap = None
        self.unit_encoding = unit_encoding
        self.group_actions = group_actions
        self.metadata = compile_tables()
        library = build(build_directory, self.metadata)
        self.library = C.CDLL(str(library))
        self.library.configure_device.argtypes = [C.c_int]
        status = self.library.configure_device(stack_bytes)
        if status:
            raise RuntimeError(f'CUDA stack configuration failed: {status}')
        self.library.world_bytes.restype = C.c_size_t
        self.library.reset_base_batch.argtypes = [C.c_void_p, C.POINTER(StaticTables),
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_void_p]
        self.library.export_base_batch.argtypes = [C.c_void_p] * 4 + [C.c_int, C.c_void_p]
        self.library.draw_batch.argtypes = [C.c_void_p, C.POINTER(StaticTables), C.c_void_p,
            C.c_int, C.c_int, C.c_int, C.c_uint, C.c_void_p]
        prefix = [C.c_void_p, C.POINTER(StaticTables), C.POINTER(TrainingRules)]
        self.library.reset_full_batch.argtypes = prefix + [C.c_void_p]*3 + [C.c_int, C.c_void_p]
        self.library.observe_batch.argtypes = prefix + [C.c_void_p]*4 + [C.c_int, C.c_void_p]
        self.library.observe_compact_batch.argtypes = self.library.observe_batch.argtypes
        self.library.observe_rich_batch.argtypes = self.library.observe_batch.argtypes
        self.library.observe_rich128_batch.argtypes = self.library.observe_batch.argtypes
        self.library.observe_histogram_batch.argtypes = self.library.observe_batch.argtypes
        self.library.observe_countdense_batch.argtypes = self.library.observe_batch.argtypes
        self.library.observe_countdense_menu_batch.argtypes = self.library.observe_batch.argtypes
        self.library.observe_roleids_batch.argtypes = self.library.observe_batch.argtypes
        self.library.observe_rewards_batch.argtypes = self.library.observe_batch.argtypes
        self.library.observe_heroes63_batch.argtypes = self.library.observe_batch.argtypes
        self.hero_memories=unit_encoding.endswith('-heroes63')
        self.pending_rewards=unit_encoding.startswith('rich-countdense-menu-roles-rewards')
        self.role_ids=unit_encoding.startswith('rich-countdense-menu-roles')
        self.template_count=459 if self.pending_rewards else 59 if self.role_ids else 31
        if self.hero_memories:
            from .hero_memories import size
            self.template_count+=size(len(self.metadata.arrays['policy_unit_ids']))
        self.observe_kernel = {'descriptors':self.library.observe_compact_batch,'rich':self.library.observe_rich_batch,'rich128':self.library.observe_rich128_batch,'rich-counts':self.library.observe_histogram_batch,'rich-countdense':self.library.observe_countdense_batch,'rich-countdense-menu':self.library.observe_countdense_menu_batch,'rich-countdense-menu-roles':self.library.observe_roleids_batch,'rich-countdense-menu-roles-rewards':self.library.observe_rewards_batch,'rich-countdense-menu-roles-rewards-heroes63':self.library.observe_heroes63_batch,'ids':self.library.observe_batch}[unit_encoding]
        self.library.step_batch.argtypes = prefix + [C.c_void_p]*4 + [C.c_int, C.c_bool, C.c_void_p, C.c_void_p]
        from .score_tables import compile_score_tables,card_reward_factors
        from sc2shop.native.rules import load_rules
        arrays = dict(self.metadata.arrays, **compile_score_tables(load_rules(), self.metadata.units,
                      reward_parameters, buff_coefficients))
        descriptor_width=128 if unit_encoding=='rich128' else 32
        descriptors=unit_descriptors(arrays,descriptor_width)
        if policy_descriptors is not None:descriptors=np.asarray(policy_descriptors,dtype=np.float32)
        arrays['policy_descriptors']=descriptors
        arrays['card_reward_factors']=card_reward_factors(load_rules(),card_race_multipliers,card_multipliers)
        self.tables = {k: torch.from_numpy(v).to(device) for k, v in arrays.items()}
        copies = self.metadata.arrays['templates'][:, 9].copy()
        if pool_copies:
            for key, value in pool_copies.items():
                copies[int(key)] = value
        from sc2shop.native.card_bans import REMOVED_CARDS
        for index in REMOVED_CARDS:copies[index] = 0
        self.tables['pool_copies'] = torch.from_numpy(copies).to(device)
        self.tables['reward_values'] = self.tables['unit_values'][:, 1].contiguous()
        if unit_values:
            for name, value in unit_values.items():
                self.tables['reward_values'][self.metadata.units[name]] = value
        self.tables['public_values'] = self.tables['reward_values']
        self.arguments = StaticTables(*(self.tables[name].data_ptr() for name, _ in StaticTables._fields_))
        self.state_bytes = self.library.world_bytes()
        # Zeroed so bytes that reset never writes (inactive slots) do not depend on earlier GPU use.
        self.state = torch.zeros((batch, self.state_bytes), dtype=torch.uint8, device=device)
        self.weights = torch.tensor(score_weights(round_score_weights if round_score_weights is not None else [1/15]*15), device=device, dtype=torch.float32)
        parameters = reward_parameters or {}
        self.rules = TrainingRules(self.weights.data_ptr(), scale,
            (C.c_float*TRAINING_ROUNDS)(*(parameters.get(f'round{r}_power_floor', 0) for r in range(1,TRAINING_ROUNDS+1))),
            parameters.get('power_floor_penalty_coefficient', POWER_FLOOR_PENALTY_COEFFICIENT), turn_limit, freeze_end, shaping, hero_mask,
            science_vessel_skill_min_round=SCIENCE_VESSEL_SKILL_MIN_TRAINING_ROUND if training else 0,
            episode_rounds=episode_rounds)
        self.feature_count = self.library.observation_floats()+(7*descriptor_width if unit_encoding not in ('ids','rich-counts') else 0)+(64 if unit_encoding.startswith('rich') else 0)
        self.observed_units = 1400 if unit_encoding in ('ids','rich-counts') else 28
        self.policy_units=len(self.metadata.arrays['policy_unit_ids'])
        self.dense_counts=unit_encoding.startswith('rich-countdense')
        if self.dense_counts:self.observed_units=7*self.policy_units+(20 if unit_encoding.startswith('rich-countdense-menu') else 0)
        # Device flag for units outside the static vocabulary; read only by check_vocabulary().
        self.unknown_units=torch.zeros((),dtype=torch.bool,device=device)
        self.observation = self.allocate_observation()
        self.rewards = torch.empty(batch, device=device)
        self.dones = torch.empty(batch, device=device, dtype=torch.bool)
        self.metrics = torch.empty((batch, 8), device=device)

    def stream(self):
        import torch
        return C.c_void_p(torch.cuda.current_stream(self.state.device).cuda_stream)

    def apply_rules(self, profile, previous):
        """Called only for a changed edition, between complete PPO updates."""
        import torch
        from .score_tables import compile_score_tables,card_reward_factors
        from sc2shop.native.rules import load_rules
        live=profile['live_rules_effective'];old=previous['live_rules_effective']
        self.set_banned_card_sales(live.get('banned_card_sales',[]))
        def upload(name, array):
            self.tables[name].copy_(torch.as_tensor(array,device=self.state.device))
        if live.get('pool_copies')!=old.get('pool_copies'):
            if self.scenario_reset is not None:
                raise ValueError('Changing the pool requires a newly collected scenario bank')
            copies=self.metadata.arrays['templates'][:,9].copy()
            for key,value in live.get('pool_copies',{}).items():copies[int(key)]=value
            from sc2shop.native.card_bans import REMOVED_CARDS
            for index in REMOVED_CARDS:copies[index]=0
            upload('pool_copies',copies)
        reward_changed=any(live.get(k)!=old.get(k) for k in ('reward_values','reward_parameters','buff_coefficients','card_race_multipliers','card_multipliers'))
        if any(live.get(k)!=old.get(k) for k in ('card_race_multipliers','card_multipliers')):
            upload('card_reward_factors',card_reward_factors(load_rules(),live.get('card_race_multipliers'),live.get('card_multipliers')))
        if live.get('reward_values')!=old.get('reward_values'):
            values=self.metadata.arrays['unit_values'][:,1].copy()
            for name,value in live.get('reward_values',{}).items():values[self.metadata.units[name]]=value
            upload('reward_values',values)
        if any(live.get(k)!=old.get(k) for k in ('reward_parameters','buff_coefficients')):
            arrays=compile_score_tables(load_rules(),self.metadata.units,live.get('reward_parameters'),live.get('buff_coefficients'))
            for name,array in arrays.items():upload(name,array)
            parameters=live.get('reward_parameters',{})
            for i,r in enumerate(range(1,TRAINING_ROUNDS+1)):self.rules.floor[i]=parameters.get(f'round{r}_power_floor',0)
            self.rules.floor_coefficient=parameters.get('power_floor_penalty_coefficient',POWER_FLOOR_PENALTY_COEFFICIENT)
        if profile['round_score_weights']!=previous['round_score_weights']:
            self.weights.copy_(torch.tensor(score_weights(profile['round_score_weights']),device=self.state.device));reward_changed=True
        if reward_changed:
            self.rebase_reward()

    def set_banned_card_sales(self, identities):
        """Training-only mask edition; no world, RNG or model mutation."""
        from sc2shop.native.live_rules import _operations
        from sc2shop.native.rules import load_rules
        identities=tuple(_operations({'banned_card_sales':identities},load_rules())['banned_card_sales'])
        if identities==self.banned_card_sales:return
        import torch
        bitmap=np.zeros(len(self.metadata.arrays['templates']),dtype=np.uint8)
        bitmap[list(identities)]=1
        if self.sale_ban_bitmap is None:
            self.sale_ban_bitmap=torch.zeros(len(bitmap),dtype=torch.uint8,device=self.state.device)
        self.sale_ban_bitmap.copy_(torch.as_tensor(bitmap,device=self.state.device))
        self.rules.banned_card_sales=self.sale_ban_bitmap.data_ptr() if identities else None
        self.banned_card_sales=identities

    def rebase_reward(self):
        """Refresh potential after a scoring-only migration; worlds/RNG otherwise stay intact."""
        kernel=self.library.rebase_reward_batch
        kernel.argtypes=[C.c_void_p,C.POINTER(StaticTables),C.POINTER(TrainingRules),C.c_int,C.c_void_p]
        kernel(self.state.data_ptr(),C.byref(self.arguments),C.byref(self.rules),self.batch,self.stream())

    def allocate_observation(self, leading=()):
        import torch
        def allocate(width,dtype,size):
            # JAX requires aligned input pointers, including slices of small rollouts.
            # Only the storage stride is padded; policy batch and feature shapes stay exact.
            stride=(width,1);extent=(self.batch*width*size+15)//16*16//size
            for length in reversed(leading):stride=(extent,*stride);extent*=length
            return torch.empty_strided((*leading,self.batch,width),stride,device=self.state.device,dtype=dtype)
        units=(torch.uint8,1) if self.dense_counts else (torch.int32,4) if self.unit_encoding=='rich-counts' else (torch.int16,2)
        return (allocate(self.feature_count,torch.float16,2),allocate(self.template_count,torch.int32,4),
                allocate(self.observed_units,*units),allocate(65,torch.bool,1))

    def reset(self, seeds, heroes, packs):
        self.library.reset_full_batch(self.state.data_ptr(), C.byref(self.arguments), C.byref(self.rules),
            seeds.data_ptr(), heroes.data_ptr(), packs.data_ptr(), self.batch, self.stream())
        if self.scenario_reset is not None:self.scenario_reset.apply()
        return self.observe()

    def observe(self, output=None):
        output = self.observation if output is None else output
        self.observe_kernel(self.state.data_ptr(), C.byref(self.arguments), C.byref(self.rules),
            *(tensor.data_ptr() for tensor in output), self.batch, self.stream())
        if self.dense_counts:self.track_vocabulary(output[2],output[1])
        return output

    def track_vocabulary(self, units, templates=None):
        # Column 0 counts out-of-vocabulary units; menu cells mark them with policy_units.
        board=units[...,:7*self.policy_units].unflatten(-1,(7,self.policy_units))
        self.unknown_units|=(board[...,0]!=0).any()|(units[...,7*self.policy_units:]>=self.policy_units).any()
        if templates is not None and templates.shape[-1]>459:
            self.unknown_units|=(templates[...,459]!=0).any()

    def check_vocabulary(self):
        """Synchronizing check; call at logging or episode boundaries, not per step."""
        if bool(self.unknown_units):
            raise RuntimeError('Observed a unit outside the static policy vocabulary (policy_unit_ids)')

    def advance(self, actions, rewards, dones, *, autoreset=True):
        order=actions.int().argsort() if self.group_actions else None
        self.library.step_batch(self.state.data_ptr(), C.byref(self.arguments), C.byref(self.rules),
            actions.data_ptr(), rewards.data_ptr(), dones.data_ptr(), self.metrics.data_ptr(),
            self.batch, autoreset, order.data_ptr() if order is not None else 0, self.stream())
        if autoreset and self.scenario_reset is not None:self.scenario_reset.apply(dones)

    def step(self, actions, *, output=None, autoreset=True):
        self.advance(actions,self.rewards,self.dones,autoreset=autoreset)
        return self.observe(output), self.rewards, self.dones

    def reset_base(self, seeds, heroes, packs, *, version=0):
        import torch
        self.library.reset_base_batch(self.state.data_ptr(), C.byref(self.arguments),
            seeds.data_ptr(), heroes.data_ptr(), packs.data_ptr(), self.batch, version,
            C.c_void_p(torch.cuda.current_stream(self.state.device).cuda_stream))

    def draw(self, output, *, tier=0, races=15):
        import torch
        self.library.draw_batch(self.state.data_ptr(), C.byref(self.arguments),
            output.data_ptr(), self.batch, output.shape[1], tier, races,
            C.c_void_p(torch.cuda.current_stream(self.state.device).cuda_stream))

    def export_base(self):
        """Explicit developer/checkpoint boundary; normal transitions do not call it."""
        import torch
        pool = torch.empty((self.batch, len(self.metadata.arrays['templates'])), dtype=torch.int32, device=self.state.device)
        shop = torch.empty((self.batch, 15), dtype=torch.int32, device=self.state.device)
        players = torch.empty((self.batch, len(self.metadata.players)), dtype=torch.float32, device=self.state.device)
        self.library.export_base_batch(self.state.data_ptr(), pool.data_ptr(), shop.data_ptr(),
            players.data_ptr(), self.batch, C.c_void_p(torch.cuda.current_stream(self.state.device).cuda_stream))
        return pool, shop, players
