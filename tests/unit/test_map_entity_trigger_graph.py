import pytest
from scripts.map_policy.entity.trigger_graph import check


BASE=b'<TriggerData><Root><Item Type="FunctionDef" Id="A"/></Root><Element Type="FunctionDef" Id="A"/></TriggerData>'


def test_new_unreferenced_call_is_rejected():
    after=BASE.replace(b'</TriggerData>',b'<Element Type="FunctionCall" Id="B"/></TriggerData>')
    with pytest.raises(ValueError,match='orphaned'):check(BASE,after)


def test_reference_cannot_be_satisfied_by_same_id_in_external_scope():
    after=BASE.replace(b'<Element Type="FunctionDef" Id="A"/>',b'<Element Type="FunctionDef" Id="A"><FunctionCall Type="FunctionCall" Id="B"/></Element>')
    after=after.replace(b'</TriggerData>',b'<Library Id="Other"><Element Type="FunctionCall" Id="B"/></Library></TriggerData>')
    with pytest.raises(ValueError,match='dangling'):check(BASE,after)


def test_new_reachable_action_and_external_reference_are_accepted():
    after=BASE.replace(b'<Element Type="FunctionDef" Id="A"/>',b'<Element Type="FunctionDef" Id="A"><FunctionCall Type="FunctionCall" Id="B"/></Element>')
    after=after.replace(b'</TriggerData>',b'<Element Type="FunctionCall" Id="B"><FunctionDef Type="FunctionDef" Library="Ntve" Id="123"/></Element></TriggerData>')
    assert check(BASE,after)['added']==1


def test_picked_unit_operand_must_not_be_shared_between_parameters():
    before=b'''<TriggerData>
    <Element Type="FunctionDef" Id="A"><FunctionCall Type="FunctionCall" Id="B"/></Element>
    <Element Type="FunctionCall" Id="B"><Parameter Type="Param" Id="P"/></Element>
    <Element Type="Param" Id="P"><FunctionCall Type="FunctionCall" Id="Picked"/></Element>
    <Element Type="FunctionCall" Id="Picked"><FunctionDef Type="FunctionDef" Library="Ntve" Id="19CE733E"/></Element>
    </TriggerData>'''
    after=before.replace(b'<Parameter Type="Param" Id="P"/>',b'<Parameter Type="Param" Id="P"/><Parameter Type="Param" Id="Q"/>')
    after=after.replace(b'</TriggerData>',b'<Element Type="Param" Id="Q"><FunctionCall Type="FunctionCall" Id="Picked"/></Element></TriggerData>')
    with pytest.raises(ValueError,match='shared'):check(before,after)
    fixed=after.replace(b'<Element Type="Param" Id="Q"><FunctionCall Type="FunctionCall" Id="Picked"/>',b'<Element Type="Param" Id="Q"><FunctionCall Type="FunctionCall" Id="Picked2"/>')
    fixed=fixed.replace(b'</TriggerData>',b'<Element Type="FunctionCall" Id="Picked2"><FunctionDef Type="FunctionDef" Library="Ntve" Id="19CE733E"/></Element></TriggerData>')
    assert check(before,fixed)['added']==2
