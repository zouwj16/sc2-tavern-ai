"""Function-preserving, weights-only expansion of an existing entity student."""
from copy import deepcopy
import torch
from .structured_policy import make_policy


def expand(checkpoint, *, hero_film=False, hero_heads=False, ffn_width=None, layers=None,
           ffn_initialization='split', hero_film_table=False, residual_value=False, distributional_value=False):
    architecture=deepcopy(checkpoint['architecture']);old=checkpoint['model']
    kind=architecture['kind']
    if hero_film_table and (hero_film or '-herofilm-' in kind):
        raise ValueError('Choose linear hero FiLM or independent hero modulation tables')
    if hero_film and '-herofilmtable-' in kind:
        raise ValueError('Choose linear hero FiLM or independent hero modulation tables')
    if residual_value and distributional_value:
        raise ValueError('Choose residual value or distributional value expansion')
    if residual_value and ('-value-' in kind or '-distvalue-' in kind):
        raise ValueError('Residual deep value expansion requires a linear or residual-value source critic')
    if distributional_value and ('-value-' in kind or '-resvalue-' in kind):
        raise ValueError('Distributional value expansion requires a linear or distributional source critic')
    if not kind.startswith('gpu-entity-') or '-legacy-' not in kind:
        raise ValueError('Student expansion requires an entity legacy attention checkpoint')
    old_layers=int(kind.rsplit('-',1)[1]);layers=old_layers if layers is None else layers
    if type(layers) is not int or not old_layers<=layers<=6:
        raise ValueError('Expansion may append attention layers, up to six')
    old_ffn=old['relations.0.ff1.weight'].shape[0]
    if ffn_initialization not in ('split','zero'):
        raise ValueError('Unknown FFN expansion initialization')
    ffn_width=old_ffn if ffn_width is None else ffn_width
    if type(ffn_width) is not int or not old_ffn<=ffn_width<=2*architecture['token_width']:
        raise ValueError('FFN expansion must not shrink the source network')
    if hero_film and '-herofilm-' not in kind:kind=kind.replace('entity-','entity-herofilm-',1)
    if hero_heads and '-heroheads-' not in kind:kind=kind.replace('entity-','entity-heroheads-',1)
    if hero_film_table and '-herofilmtable-' not in kind:kind=kind.replace('entity-','entity-herofilmtable-',1)
    if residual_value and '-resvalue-' not in kind:kind=kind.replace('entity-','entity-resvalue-',1)
    if distributional_value and '-distvalue-' not in kind:kind=kind.replace('entity-','entity-distvalue-',1)
    kind=kind.rsplit('-',1)[0]+'-'+str(layers)
    architecture.update(kind=kind,ffn_width=ffn_width,hero_count=old['hero.weight'].shape[0]-1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model=make_policy(architecture['features'],old['unit.weight'].shape[0],architecture['width'],kind[4:],
            architecture['token_width'],architecture['hero_count'],ffn_width=ffn_width,
            local_head_width=architecture.get('local_head_width'),policy_units=old['count_unit.weight'].shape[0])
    new=model.state_dict()
    for key,value in old.items():
        if key in new and value.shape==new[key].shape:new[key]=value.clone()
    # Replicate hidden units and divide their outgoing weights by multiplicity.
    index=torch.arange(ffn_width)%old_ffn
    # Unequal outgoing splits break duplicate-unit symmetry while summing to one.
    share=1.+.1*(torch.arange(ffn_width)//old_ffn).float()
    totals=torch.zeros(old_ffn).scatter_add_(0,index,share)
    share=share/totals[index]
    for i in range(old_layers):
        prefix=f'relations.{i}.'
        if ffn_initialization=='split':
            new[prefix+'ff1.weight']=old[prefix+'ff1.weight'][index].clone()
            new[prefix+'ff1.bias']=old[prefix+'ff1.bias'][index].clone()
            new[prefix+'ff2.weight']=old[prefix+'ff2.weight'][:,index]*share
        else:
            # Preserve the original units verbatim. New random features start
            # with zero outgoing weights, avoiding duplicate-feature symmetry.
            new[prefix+'ff1.weight'][:old_ffn]=old[prefix+'ff1.weight']
            new[prefix+'ff1.bias'][:old_ffn]=old[prefix+'ff1.bias']
            new[prefix+'ff2.weight'].zero_()
            new[prefix+'ff2.weight'][:,:old_ffn]=old[prefix+'ff2.weight']
    # A zero residual output makes an appended block initially the identity.
    for i in range(old_layers,layers):
        for suffix in ('proj.weight','proj.bias','ff2.weight','ff2.bias'):
            new[f'relations.{i}.{suffix}'].zero_()
    if 'film.weight' in new:
        new['film.weight'].zero_();new['film.bias'].zero_()
        if 'film.weight' in old:
            count=old['film.bias'].numel()
            new['film.weight'][:count]=old['film.weight'];new['film.bias'][:count]=old['film.bias']
    if 'film_table.weight' in new:
        new['film_table.weight'].zero_()
        if 'film_table.weight' in old:
            new['film_table.weight'][:,:old['film_table.weight'].shape[1]]=old['film_table.weight']
    if 'critic.base.weight' in new and 'critic.weight' in old:
        new['critic.base.weight']=old['critic.weight'].clone()
        new['critic.base.bias']=old['critic.bias'].clone()
        new['critic.residual.4.weight'].zero_()
        new['critic.residual.4.bias'].zero_()
    model.load_state_dict(new,strict=True)
    architecture['parameters']=sum(p.numel() for p in model.parameters())
    receipt=dict(protocol='function-preserving-student-expansion-v1',source_architecture=checkpoint['architecture'],
        target_architecture=architecture,old_layers=old_layers,layers=layers,old_ffn_width=old_ffn,ffn_width=ffn_width,
        ffn_initialization=ffn_initialization,
        hero_film_table='film_table.weight' in new,
        hero_film='film.weight' in new,hero_heads='hero_kind.weight' in new,
        residual_value='critic.base.weight' in new,distributional_value='critic.bins' in new,
        optimizer='new',training_performed=False)
    return dict(model=new,architecture=architecture),receipt
