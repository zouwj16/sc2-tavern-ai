import pytest
from scripts.map_policy.entity.contract import GPU_TO_NATIVE,KINDS,ROWS,gpu_mask,native_action
from sc2shop.gpu.structured_policy import action_layout


def test_action_coordinates_match_training_and_map():
    assert (list(KINDS),list(ROWS))==action_layout()
    assert len(GPU_TO_NATIVE)==len(set(GPU_TO_NATIVE))==65
    for action in range(65):
        mask=[False]*88;mask[native_action(action)]=True
        assert gpu_mask(mask)==[i==action for i in range(65)]
    assert native_action(63)==85 and native_action(64)==86


def test_unrepresented_menu_slots_never_silently_disappear():
    for slot in (*range(63,85),87):
        mask=[False]*88;mask[slot]=True
        with pytest.raises(ValueError,match='outside'):gpu_mask(mask)
    for action in (-1,65,True,1.5):
        with pytest.raises(ValueError):native_action(action)
