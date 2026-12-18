"""The old sampler arm draws exactly what it drew before the registry repair.

It reads the real taxonomy tree (read only): absent on another machine, the test skips.
A change to taxonomy.py's old path or to any file it reads fails it.
"""

import pytest

from writing_assistant.makers.taxonomy import ROOT
from writing_assistant.priming.registry import old_arm_moved


@pytest.mark.skipif(not ROOT.is_dir(), reason="no taxonomy data tree")
def test_old_arm_reproduces_its_snapshot():
    assert old_arm_moved() == []
