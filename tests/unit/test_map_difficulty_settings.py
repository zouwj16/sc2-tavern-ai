import xml.etree.ElementTree as ET
import pytest
from scripts.map_policy.entity.difficulty_settings import rewrite,install,FIELDS


def inputs():
    root=ET.Element('TriggerData');source=''
    for i,(key,name) in enumerate(FIELDS.items()):
        var=ET.SubElement(root,'Element',Type='Variable',Id='V'+str(i))
        ET.SubElement(var,'Identifier').text=name
        ET.SubElement(var,'Value',Type='Param',Id='P'+str(i))
        param=ET.SubElement(root,'Element',Type='Param',Id='P'+str(i));ET.SubElement(param,'Value').text='1'
        source+=f'    gv_{name} = 1;\n'
    source+='int untouched=123;\n'
    return ET.tostring(root),source


def test_existing_gui_defaults_and_galaxy_agree_without_changing_graph():
    before,source=inputs();settings=dict(first_round=3,max_changes=12,candidates=12,log_floor=-13.5,temperature=80)
    text,code,report=rewrite(before,source,settings)
    root=ET.fromstring(text)
    for i,(key,name) in enumerate(FIELDS.items()):
        expected=str(settings[key]) if i<3 else str(float(settings[key]))
        assert root.find(f'Element[@Id="P{i}"]/Value').text==expected
        assert f'gv_{name} = {expected};' in code
    assert code.endswith('int untouched=123;\n')
    assert report['trigger_references']['added']==report['trigger_references']['new_dangling']==report['trigger_references']['new_orphaned']==0


@pytest.mark.parametrize('key,value',[('first_round',2),('candidates',19),('max_changes',0),('temperature',0),('log_floor',float('nan'))])
def test_runtime_bounds_and_protected_rounds_are_enforced(key,value):
    settings=dict(first_round=3,max_changes=12,candidates=12,log_floor=-13.5,temperature=80);settings[key]=value
    with pytest.raises(ValueError):rewrite(*inputs(),settings)


def test_install_preserves_crlf_bytes_and_uses_small_literal_patch(tmp_path):
    before,source=inputs()
    # Include repeated XML lines to exercise real Triggers line structure.
    before=before.replace(b'><',b'>\r\n<')
    source=source.replace('\n','\r\n')
    dev=tmp_path/'fixture-dev.SC2Map';dev.mkdir()
    (dev/'Triggers').write_bytes(before)
    (dev/'MapScript.galaxy').write_bytes(source.encode('utf8'))
    settings=dict(first_round=3,max_changes=12,candidates=12,log_floor=-14.0,temperature=80)
    expected,code,_=rewrite(before,source,settings)
    patch=tmp_path/'sampler.patch'
    install(dev,settings,patch)
    assert (dev/'Triggers').read_bytes()==expected.encode('utf8')
    assert (dev/'MapScript.galaxy').read_bytes()==code.encode('utf8')
    assert b'\r\n' in (dev/'Triggers').read_bytes()
