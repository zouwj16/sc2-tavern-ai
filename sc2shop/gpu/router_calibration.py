"""Calibrate the four base experts over every supported hero, without specialists."""
from copy import copy
import numpy as np


def target_shares(values):
    values=np.asarray(values,dtype=float)
    if values.shape!=(4,) or not np.isfinite(values).all() or (values<=0).any():
        raise ValueError('Router target requires four finite positive weights in T/P/Z/N order')
    return values/values.sum()


def calibration_heroes():
    from .hero_scope import hero_ids
    return list(hero_ids({}))


def base_router(reference):
    """Share the resident base weights/scales, but never call specialist models."""
    if len(reference.models)<4:raise ValueError('Four base teachers are required')
    result=copy(reference)
    result.models=reference.models[:4]
    result.teachers=reference.teachers[:4]
    result.specialists={}
    return result


def next_scales(scales, measured, target, iteration):
    # Moderate early moves, with a decaying step near the target. Normalizing
    # the common scale leaves every argmax decision unchanged.
    gain=.30/(1+iteration*.08)
    update=np.clip(gain*(target_shares(target)-np.asarray(measured)), -.06,.06)
    result=np.asarray(scales)*np.exp(update)
    return result/result[0]


def acceptable(shares,target,tolerance,neutral_share_range=None):
    shares=np.asarray(shares,dtype=float)
    if neutral_share_range is not None:
        bounds=np.asarray(neutral_share_range,dtype=float)
        if bounds.shape!=(2,) or not np.isfinite(bounds).all() or not 0<bounds[0]<=bounds[1]<1:
            raise ValueError('Neutral share range requires positive lower/upper bounds below one')
        if shares.shape!=(4,) or not bounds[0]<=shares[3]<=bounds[1]:return False
    return bool(np.max(np.abs(shares-target_shares(target)))<=tolerance)


def validate_pinned(measured,teachers,target,neutral_share_range=None):
    from sc2shop.native.heroes import SUPPORTED_NAMES as NAMES
    if measured.get('hero_pool')!=list(NAMES) or measured.get('excluded_heroes')!=[]:
        raise ValueError('Pinned router must be recalibrated over all supported heroes')
    if measured.get('teacher_sha256')!=[t['sha256'] for t in teachers[:4]]:
        raise ValueError('Pinned router belongs to different teachers or teacher order')
    if measured.get('lock_round')!=8 or not np.allclose(target_shares(measured['target']),target_shares(target)):
        raise ValueError('Pinned router target or lock round differs')
    if not measured.get('passed') or not acceptable(measured['confirmation_shares'],target,measured['confirmation_tolerance'],neutral_share_range):
        raise ValueError('Pinned router did not pass its independent confirmation')


def load_calibration(config, folder, checkpoint=None):
    """Reuse a completed same-run calibration on recovery, never recalibrate it."""
    import hashlib
    import json
    from pathlib import Path
    fixed = config.get('fixed_router')
    if fixed:
        if config.get('neutral_share_range') is not None:
            raise ValueError('Fixed router needs independent calibration to verify the neutral share range')
        scales = np.asarray(fixed['scales'], dtype=float)
        if fixed['teacher_sha256'] != [t['sha256'] for t in config['teachers'][:4]]:
            raise ValueError('Fixed router belongs to different base teachers')
        if scales.shape != (4,) or not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError('Invalid fixed router scales')
        if not np.array_equal(scales, np.asarray(config['router_scales'])):
            raise ValueError('Fixed router scales differ from configuration')
        if checkpoint is not None and not np.array_equal(scales, checkpoint['router_scales'].cpu().tolist()):
            raise ValueError('Saved router scales differ from fixed configuration')
        return dict(fixed, mode='fixed-user-scales', lock_round=8, calibration_performed=False)
    pinned = config.get('calibrated_router')
    if not pinned and checkpoint is not None and (Path(folder)/'router.json').exists():
        pinned = Path(folder)/'router.json'
    if not pinned: return None
    payload = Path(pinned).read_bytes()
    if config.get('calibrated_router') and hashlib.sha256(payload).hexdigest()!=config['calibrated_router_sha256']:
        raise ValueError('Pinned router measurement changed')
    measured = json.loads(payload)
    validate_pinned(measured, config['teachers'], config['router_target'],config.get('neutral_share_range'))
    if checkpoint is not None and not np.array_equal(measured['scales'], checkpoint['router_scales'].cpu().tolist()):
        raise ValueError('Saved calibration scales differ from the continuation checkpoint')
    return measured


def calibrate(reference,evaluator,confirmation,*,seed,target,iterations=48,tolerance=.015,confirmation_tolerance=.02,neutral_share_range=None,record=None):
    import torch
    from sc2shop.native.heroes import SUPPORTED_NAMES as NAMES
    from sc2shop.native.rules import default_packs
    target=target_shares(target);router=base_router(reference);heroes=calibration_heroes();history=[]
    if not 0<tolerance<1 or not 0<confirmation_tolerance<1:raise ValueError('Invalid calibration tolerance')
    if not acceptable(target,target,1.,neutral_share_range):raise ValueError('Router target lies outside the neutral share range')
    def cases(device,offset):
        if device.batch%len(heroes):raise ValueError('Calibration requires equal cases per supported hero')
        seeds=np.arange(device.batch,dtype=np.int64)+offset
        return seeds,np.tile(heroes,device.batch//len(heroes)).astype(np.int32),np.array([sum(1<<p for p in default_packs(int(s))) for s in seeds],np.int32)
    def measure(evaluation,offset):
        router.reset(evaluation.device.batch)
        episodes,timing=evaluation.run_device(cases(evaluation.device,offset),router)
        locked=router.locked.cpu().numpy()
        if (locked<0).any():raise ValueError('Calibration ended before all routes locked')
        counts=np.bincount(locked,minlength=4)
        shares=counts/evaluation.device.batch
        return shares,dict(counts=counts.tolist(),games=evaluation.device.batch,timing=timing,
            objective_mean=float(np.mean([e['objective'] for e in episodes])),seed_start=offset,
            cases_per_hero=evaluation.device.batch//len(heroes))
    confirmed=False;confirmation_result=None
    for iteration in range(iterations):
        shares,details=measure(evaluator,seed)
        row=dict(iteration=iteration,shares=shares.tolist(),scales=router.scales.cpu().tolist(),**details)
        history.append(row)
        if record:record(dict(phase='search',target=target.tolist(),history=history))
        if acceptable(shares,target,tolerance,neutral_share_range):
            # Disjoint starts; never reuse confirmation worlds as search cases.
            checked,confirmation_result=measure(confirmation,seed+10000000+iteration*100000)
            confirmation_result.update(shares=checked.tolist())
            row['confirmation']=confirmation_result
            if record:record(dict(phase='confirmation',target=target.tolist(),history=history))
            if acceptable(checked,target,confirmation_tolerance,neutral_share_range):
                confirmed=True;break
        if iteration+1<iterations:
            updated=next_scales(router.scales.cpu().numpy(),shares,target,iteration)
            router.scales.copy_(torch.as_tensor(updated,device=router.scales.device,dtype=router.scales.dtype))
    result=dict(passed=confirmed,target=target.tolist(),scales=router.scales.cpu().tolist(),lock_round=8,
        hero_pool=list(NAMES),excluded_heroes=[],teacher_sha256=[t['sha256'] for t in reference.teachers[:4]],
        calibration_tolerance=tolerance,confirmation_tolerance=confirmation_tolerance,neutral_share_range=neutral_share_range,
        confirmation_shares=confirmation_result['shares'] if confirmation_result else None,
        confirmation_games=confirmation.device.batch if confirmation_result else 0,
        confirmation=confirmation_result,history=history,student_updates=0)
    if record:record(dict(phase='confirmed' if confirmed else 'failed',**result))
    if not confirmed:raise RuntimeError('Router calibration did not pass the requested target; see search history')
    return result
