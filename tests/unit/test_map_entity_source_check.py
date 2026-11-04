"""Galaxy requires declarations before calls, unlike the diagnostic Python VM."""
import pytest
from scripts.map_policy.entity.source_check import declared_calls


def test_forward_declaration_and_noncode_names():
    body='void N5First () { N5Later(); }\nint N5Later () { return 1; }'
    with pytest.raises(ValueError,match='N5Later'):declared_calls(body)
    declared_calls('int N5Later ();\n'+body)
    declared_calls('// N5Absent();\nstring text="N5Other()";\nvoid N5Self () { N5Self(); }')
