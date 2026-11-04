"""AI+13 changes over the immutable 1.3.5.16 static export.

Source: user-supplied AI+13, SHA256 ca961e8c8c5572a6e5718f71ea6136ca1812ab26aa54e54e0e1f7a79597ce9dc.
Runtime mechanics live in the ordinary native/GPU handlers, not this metadata layer.
"""
VERSION = '1.3.5.16+AI+13'
MAP_SHA256 = 'ca961e8c8c5572a6e5718f71ea6136ca1812ab26aa54e54e0e1f7a79597ce9dc'
PROGRAM_SHA256 = 'be0f3ab910b14a8da1b6e370700f376e7bee4b72865cb272d518443b6a439d91'


def apply(data, generated):
    cards = {entry['id']: entry for entry in data['cards']}
    def units(index, values):
        card, metadata = cards[index]['card'], cards[index]['metadata']
        card['lv_units'] = len(values)
        card['lv_unitType']['values'] = {str(i+1): u for i,u in enumerate(values)}
        card['lv_unitType2']['values'] = {str(i+1): False for i in range(len(values))}
        metadata['lv_单位数量（不计数不计数单位）'] = len(values)
        metadata['lv_显示图片单位数量'] = len(values)
        metadata['lv_卡牌价值'] = sum(data['units'][u]['minerals']+data['units'][u]['gas'] for u in values)
    units(13, ['WarHound']*4+['VikingAssault']*3+['TechLab'])
    units(18, ['ThorAP2']*3+['WarHoundElite']*2+['TechLab'])
    units(89, ['OrbitalStrikesArchon']+['Archon2']*4)
    cards[94]['card']['lv_race'] = 0
    def trigger(name):
        return 'gt$'+name.encode('utf8').hex().upper()+'$Func.false.0'
    card=cards[34]['card']
    card['lv_specialString'] += 'Normal_WhenSellPre_True_None_RunTrigger.'+trigger('应用效果_孵化所出售')+','
    card=cards[40]['card']
    card['lv_specialString']=card['lv_specialString'].replace('CardsCount.Zerg.LargeOrEqual.4','CardsCount.Zerg.LargeOrEqual.5').replace('_4,','_5,')
    card=cards[41]['card']
    card['lv_specialString']=card['lv_specialString'].replace('精英化随机1重型单位'.encode('utf8').hex().upper(),'精英化卡牌内1重型单位'.encode('utf8').hex().upper())
    card=cards[60]['card']
    card['lv_specialString']=card['lv_specialString'].replace('Mass_WERE_PowerCheck.LargeOrEqual.5_All.Any.-1.-1','Normal_WERE_True_None')
    cards[79]['card']['lv_specialString']='Normal_WhenEnter_True_All.Any.-1.-1_RunTrigger.'+trigger('奖励触发器_豆浆油条')+','
    cards[94]['card']['lv_specialString']='Normal_WERE_True_Self.Any.-1.-1_AddUnits.NowadaysMarine-10.Empty.Empty.1.[2.0].1,'+cards[94]['card']['lv_specialString']
    data['schema']['map_version'] = VERSION
    data['schema']['map_raw_sha256'] = MAP_SHA256
    data['schema']['adun_offer_rows'] = 5
    # The supplemental list is appended without deduplication in Galaxy.
    # Keep the occurrences already discovered from card templates/variants.
    kinds = generated['random_unit_types']
    for kind in ('InfestedTerranCampaign', 'InfestedTerranCampaignElite', 'InfestedAbomination'):
        index = len(kinds)-1-kinds[::-1].index(kind)
        kinds.pop(index)
    anchor = len(kinds)-1-kinds[::-1].index('OrbitalStrikesArchon')
    kinds.insert(anchor+1, 'NowadaysMarine')


def hatch_candidates(env, card):
    filters = env.rules.unit_filters
    return [u.type for u in card.units if filters.nonhero_nonspecial[u.type]
            and not env.rules.units[u.type]['attributes']['Massive']]


def hatchery_sale(env, slot, event):
    from .events import EventKind
    from .mechanics import golden
    from .state import TargetKind, TargetRequest
    from .targets import metadata_name
    if event.kind is EventKind.SELF_SELL_PRE:
        env._start_target(TargetRequest(slot, TargetKind.HATCHERY_SALE,
            metadata_name('gt_应用效果_孵化所出售_Func'), golden(event.card)))
