# Copyright (c) 2026 Robotiq
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
#    * Redistributions of source code must retain the above copyright
#      notice, this list of conditions and the following disclaimer.
#
#    * Redistributions in binary form must reproduce the above copyright
#      notice, this list of conditions and the following disclaimer in the
#      documentation and/or other materials provided with the distribution.
#
#    * Neither the name of the copyright holder nor the names of its
#      contributors may be used to endorse or promote products derived from
#      this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""Where each gripper's tcp_link sits, seen from the link the gripper is mounted on."""

import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

URDF_DIR = Path(__file__).parents[1] / "urdf"

pytestmark = pytest.mark.skipif(
    shutil.which("xacro") is None, reason="xacro not on PATH"
)


def origin(joint):
    """The joint's origin as a 4x4 matrix; its rotation is about z only."""
    element = joint.find("origin")
    x, y, z = (float(v) for v in element.get("xyz").split())
    roll, pitch, yaw = (float(v) for v in element.get("rpy").split())
    assert (roll, pitch) == (0.0, 0.0)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]])


@pytest.mark.parametrize(
    "model, z, yaw",
    [
        ("2f_85", 0.163, -math.pi / 2),
        ("2f_140", 0.233, -math.pi / 2),
        ("hand_e", 0.1325, -math.pi / 2),
        ("hand_e_c10", 0.15477, 0.0),
    ],
)
def test_tcp_link_from_the_mounting_link(model, z, yaw):
    result = subprocess.run(
        [
            "xacro",
            str(URDF_DIR / "robotiq_gripper.urdf.xacro"),
            f"gripper_model:={model}",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    joints = {
        j.find("child").get("link"): j
        for j in ET.fromstring(result.stdout).iter("joint")
        if j.find("child") is not None
    }

    pose, link = np.eye(4), "tcp_link"
    while link != "world":
        assert joints[link].get("type") == "fixed"
        pose = origin(joints[link]) @ pose
        link = joints[link].find("parent").get("link")

    assert pose[:3, 3] == pytest.approx([0.0, 0.0, z])
    assert pose[:2, 0] == pytest.approx([math.cos(yaw), math.sin(yaw)])
