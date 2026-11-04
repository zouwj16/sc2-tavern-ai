from scripts.map_policy.entity.deployment import resize_weight_bounds


def test_old_weight_count_can_be_a_valid_new_tensor_address():
    # Adding one hero shifts the 128-wide final bias to the old array length.
    # Its new address must survive the loader's independent length update.
    bounds='\n'.join(f'int {name} () {{ return 947595; }}' for name in
                     ('N4WeightRaw','N4DotParts','N4Linear','N4LoadBlock','N4LoadTick'))
    head='void N5Heads () { n5_headShared[i]=N4Weight(947595+i); }'
    result=resize_weight_bounds(bounds+'\n'+head,947595,947723)
    assert result.count('return 947723;')==5
    assert head in result
    assert 947595+128==947723


def test_unchanged_weight_count_keeps_source_exactly():
    source='\n'.join(f'int {name} () {{ return 947723; }}' for name in
                     ('N4WeightRaw','N4DotParts','N4Linear','N4LoadBlock','N4LoadTick'))
    assert resize_weight_bounds(source,947723,947723)==source
