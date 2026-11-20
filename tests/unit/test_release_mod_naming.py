import struct
from pathlib import Path
import pytest
from scripts.release.mod_naming import mod_filename,name_pair


def header(dependencies,title):
    prefix=bytearray(44);prefix[:8]=b'H2CS\x08\0\0\0'
    key=b'DocInfo/Name';value=title.encode()
    return (bytes(prefix)+struct.pack('<I',len(dependencies))+
            b''.join(d.encode()+b'\0' for d in dependencies)+struct.pack('<I',1)+
            struct.pack('<H',len(key))+key+b'enUS'+struct.pack('<H',len(value))+value)


def pair(tmp_path):
    map_dev=tmp_path/'map-dev.SC2Map';mod_dev=tmp_path/'mod-dev.SC2Mod'
    map_dev.mkdir();mod_dev.mkdir()
    dependency='bnet:SC2NN Mixed 571k Weights/0.0/188608,file:Mods\\SC2NN-V1.0.SC2Mod'
    other='bnet:Resource/1.0/185496,file:Mods\\Resource.SC2Mod'
    (map_dev/'DocumentInfo').write_text('<DocInfo><Dependencies><Value>'+other+'</Value><Value>'+dependency+'</Value></Dependencies></DocInfo>')
    (map_dev/'DocumentHeader').write_bytes(header([other,dependency],'Map'))
    (mod_dev/'DocumentHeader').write_bytes(header([],'SC2NN-V1.0'))
    for locale in ('enUS','zhCN'):
        p=mod_dev/f'{locale}.SC2Data/LocalizedData/GameStrings.txt';p.parent.mkdir(parents=True)
        p.write_text('DocInfo/Name=SC2NN-V1.0\nOther=preserved\n')
    return map_dev,mod_dev,other


def test_test_channel_detaches_production_identity_in_both_dependency_copies(tmp_path):
    map_dev,mod_dev,other=pair(tmp_path)
    filename=mod_filename('1.0','test');assert filename=='SC2NN-Test63-V1.0.SC2Mod'
    result=name_pair(map_dev,mod_dev,filename)
    assert result['battlenet_dependency_id'] is None and result['needs_battlenet_binding']
    for name in ('DocumentInfo','DocumentHeader'):
        raw=(map_dev/name).read_bytes()
        assert b'188608' not in raw and other.encode() in raw
        assert ('file:Mods\\'+filename).encode() in raw
    for locale in ('enUS','zhCN'):
        assert (mod_dev/f'{locale}.SC2Data/LocalizedData/GameStrings.txt').read_text()=='DocInfo/Name=SC2NN-Test63-V1.0\nOther=preserved\n'
    # First publication can bind the new identity without touching other resources.
    result=name_pair(map_dev,mod_dev,filename,dependency_id=199999)
    assert result['battlenet_dependency_id']==199999 and not result['needs_battlenet_binding']
    assert b'bnet:SC2NN-Test63-V1.0/0.0/199999,' in (map_dev/'DocumentHeader').read_bytes()


def test_test_channel_rejects_the_live_id_before_writing(tmp_path):
    map_dev,mod_dev,_=pair(tmp_path)
    before={p:p.read_bytes() for d in (map_dev,mod_dev) for p in d.rglob('*') if p.is_file()}
    with pytest.raises(ValueError,match='production dependency'):
        name_pair(map_dev,mod_dev,mod_filename('1.0','test'),dependency_id=188608)
    assert all(p.read_bytes()==value for p,value in before.items())


def test_production_channel_keeps_its_existing_identity(tmp_path):
    map_dev,mod_dev,_=pair(tmp_path)
    result=name_pair(map_dev,mod_dev,mod_filename('1.1'))
    assert result['battlenet_dependency_id']==188608
    assert b'bnet:SC2NN-V1.1/0.0/188608,file:Mods\\SC2NN-V1.1.SC2Mod' in (map_dev/'DocumentHeader').read_bytes()


def test_new_production_publication_keeps_the_name_and_detaches_old_dependency(tmp_path):
    map_dev, mod_dev, other = pair(tmp_path)
    filename = mod_filename('3.0')
    result = name_pair(map_dev, mod_dev, filename, new_publication=True)
    assert filename == 'SC2NN-V3.0.SC2Mod'
    assert result['battlenet_dependency_id'] is None
    assert result['needs_battlenet_binding']
    for name in ('DocumentInfo', 'DocumentHeader'):
        raw = (map_dev / name).read_bytes()
        assert b'bnet:SC2NN' not in raw
        assert b'file:Mods\\SC2NN-V3.0.SC2Mod' in raw
        assert other.encode() in raw
