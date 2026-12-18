# Copyright (c) 2026, Ryohei Sasaki
# All rights reserved.
#
# Software License Agreement (BSD License 2.0)
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
#  * Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#  * Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software
#    without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.


"""Every shipped parameter file must be loadable by the rcl YAML parser."""

from pathlib import Path
import re

import pytest
import yaml

PARAM_DIR = Path(__file__).resolve().parents[1] / 'param'
PARAM_FILES = sorted(PARAM_DIR.rglob('*.yaml'))
# rcl_yaml_param_parser treats these plain (unquoted) scalars as booleans,
# including the single letters y/n that PyYAML would read as strings.
RCL_BOOLEANS = {
    'y', 'Y', 'yes', 'Yes', 'YES', 'true', 'True', 'TRUE', 'on', 'On', 'ON',
    'n', 'N', 'no', 'No', 'NO', 'false', 'False', 'FALSE', 'off', 'Off', 'OFF'}
INTEGER = re.compile(r'^[-+]?(0|[1-9][0-9]*)$')
FLOAT = re.compile(r'^[-+]?(\.[0-9]+|[0-9]+(\.[0-9]*)?)([eE][-+]?[0-9]+)?$')


def rcl_type(node):
    """Classify a scalar node the way rcl does; quoted scalars are strings."""
    if node.style is not None:
        return 'string'
    if node.value in RCL_BOOLEANS:
        return 'bool'
    if INTEGER.match(node.value):
        return 'integer'
    if FLOAT.match(node.value):
        return 'double'
    return 'string'


def mixed_sequences(node, path=''):
    """Yield parameter paths whose list mixes scalar types (rejected by rcl)."""
    if isinstance(node, yaml.MappingNode):
        for key, value in node.value:
            child = '{}.{}'.format(path, key.value) if path else key.value
            yield from mixed_sequences(value, child)
    elif isinstance(node, yaml.SequenceNode):
        types = {rcl_type(item) for item in node.value if isinstance(item, yaml.ScalarNode)}
        if len(types - {'integer', 'double'}) + bool(types & {'integer', 'double'}) > 1:
            yield path


def test_param_files_exist():
    assert PARAM_FILES


def test_unquoted_axis_letters_are_detected():
    """[x, y, z] reads as string/bool/string in rcl and must be quoted."""
    assert list(mixed_sequences(yaml.compose('a: [x, y, z]'))) == ['a']
    assert not list(mixed_sequences(yaml.compose('a: ["x", "y", "z"]')))


@pytest.mark.parametrize('path', PARAM_FILES, ids=lambda path: path.name)
def test_param_file_sequences_have_one_type(path):
    assert not list(mixed_sequences(yaml.compose(path.read_text()))), path
