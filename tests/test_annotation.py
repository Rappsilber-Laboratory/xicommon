"""
Tests for xicommon.annotation.

The expected results (tests/fixtures/annotation_requests/xi2_expected_results.json) are
xi2annotator's exp_simple_synthetic, exp_loss_and_mod and exp_noncov_synthetic, whose
fragments were manually verified on spectrumviewer.org. The precursor-mass and
same-sequence tests are ported from xi2annotator's bug-fixes branch (a5b081a, 23865a1).
"""
import copy
import json
import os

import pytest
from recursive_diff import recursive_eq

from xicommon.annotation import annotate

FIXTURES = os.path.join(os.path.dirname(__file__), 'fixtures', 'annotation_requests')

with open(os.path.join(FIXTURES, 'xi2_expected_results.json')) as _f:
    EXPECTED = json.load(_f)

# xi2annotator adds these when the config has no losses; its expected results include them.
DEFAULT_LOSSES = [
    {"name": 'H2O', "mass": 18.01056027, "specificity": ['S', 'T', 'D', 'E', 'cterm']},
    {"name": 'NH3', "mass": 17.02654493, "specificity": ['R', 'K', 'N', 'Q', 'nterm']},
]

PROTON_MASS = 1.00727646688
KMR_MASS = 128.09496 + 131.04049 + 156.10111 + 18.010565
BS3_MASS = 138.06808
OX_MASS = 15.99491463


def load_request(name, default_losses=True, mod_syntax='Xmod'):
    """
    Load an xi2 fixture request.

    The fixtures were made for xi2annotator, which adds default losses and was asked for
    Xmod sequences (returnModSyntax); both go into the config here.
    """
    with open(os.path.join(FIXTURES, name)) as f:
        request = json.load(f)
    config = request['annotation']['config']
    if default_losses:
        config.setdefault('fragmentation', {}).setdefault('losses', copy.deepcopy(DEFAULT_LOSSES))
    if mod_syntax is not None:
        config['mod_peptide_syntax'] = mod_syntax
    return request


def ppm_to_small(fragments):
    """Scale ppm errors down so they are compared with the m/z tolerance (as xi2annotator)."""
    fragments = copy.deepcopy(fragments)
    for fragment in fragments:
        for info in fragment['clusterInfo']:
            if info['errorUnit'] == 'ppm':
                info['error'] /= 100000
    return fragments


def check_result(response, expected):
    if 'peak_cluster_ids' in expected:
        assert [p['clusterIds'] for p in response['peaks']] == expected['peak_cluster_ids']
    if 'precursor' in expected:
        assert response['calculatedMZ'] == pytest.approx(expected['precursor']['calcMZ'])
        assert response['precursorError']['tolerance'] == \
            pytest.approx(expected['precursor']['error'], abs=1e-6)
        assert response['precursorError']['unit'] == expected['precursor']['errorUnit']
    if 'cluster' in expected:
        assert [c['charge'] for c in response['clusters']] == expected['cluster']['charges']
        assert [c['firstPeakId'] for c in response['clusters']] == \
            expected['cluster']['firstPeakIds']
    recursive_eq(ppm_to_small(expected['fragments']), ppm_to_small(response['fragments']),
                 abs_tol=1e-8, rel_tol=1e-6)


@pytest.mark.parametrize('name, expected', [
    ('xi2_format_AKT-KMR_1-0_z3_BS3.json', 'exp_simple_synthetic'),
    ('xi2_format_QNCcmELFEQLGEYKFQNALLVR-KQTALVELVK_12-0_z4_BS3.json', 'exp_loss_and_mod'),
    ('xi2_format_LAsdaK-TSR_z3_NAP.json', 'exp_noncov_synthetic'),
])
def test_annotate_fixtures(name, expected):
    request = load_request(name)
    original = copy.deepcopy(request)
    response = annotate(request)

    assert request == original  # the request is not modified
    # peaks come back unchanged, in the same order
    assert [(p['mz'], p['intensity']) for p in response['peaks']] == \
        [(p['mz'], p['intensity']) for p in request['peaks']]
    check_result(response, EXPECTED[expected])
    assert response['linkSites'] == [s['linkSite'] for s in request['LinkSite']]
    json.dumps(response)  # plain JSON types only


def test_response_config():
    response = annotate(load_request('xi2_format_LAsdaK-TSR_z3_NAP.json'))
    mods = response['config']['modification']['modifications']
    assert [(m['name'], m['specificity'], m['mass']) for m in mods] == \
        [('sda', ['K'], 82.04186484)]
    assert response['crosslinkerID'] is None


def test_modx_syntax():
    request = load_request('xi2_format_QNCcmELFEQLGEYKFQNALLVR-KQTALVELVK_12-0_z4_BS3.json',
                           mod_syntax=None)
    sequences = {f['sequence'] for f in annotate(request)['fragments']}
    assert 'QNcmC' in sequences  # default modX: modification before the residue
    assert not any('Ccm' in s for s in sequences)


def test_no_losses_in_config():
    request = load_request('xi2_format_AKT-KMR_1-0_z3_BS3.json', default_losses=False)
    response = annotate(request)
    # no default losses are added
    assert response['config']['fragmentation']['losses'] == []
    assert all(f['nlosses'] == 0 for f in response['fragments'])


def test_no_precursor_mz():
    request = load_request('xi2_format_AKT-KMR_1-0_z3_BS3.json')
    del request['annotation']['precursorMZ']
    assert annotate(request)['precursorError'] is None


def _kmr_request(peptides, link_sites):
    """xi2 request (BS3 in the config) for the given KMR peptides (base_sequence, mods)."""
    request = load_request('xi2_format_AKT-KMR_1-0_z3_BS3.json')
    request['Peptides'] = [
        {'base_sequence': 'KMR', 'modification_ids': ids, 'modification_positions': positions}
        for ids, positions in peptides]
    if link_sites is None:
        del request['LinkSite']
    else:
        request['LinkSite'] = [{'id': 0, 'peptideId': i, 'linkSite': s}
                               for i, s in enumerate(link_sites)]
    request['annotation']['config']['modification'] = {'modifications': [
        {'specificity': ['M'], 'name': 'ox', 'mass': OX_MASS, 'type': 'variable'}]}
    return request


UNMODIFIED = ([], [])
OXIDISED = ([0], [2])


@pytest.mark.parametrize('mods1, mods2', [
    (UNMODIFIED, OXIDISED),
    (OXIDISED, UNMODIFIED),
])
def test_same_sequence_different_modifications(mods1, mods2):
    """Each peptide of KMR / KMoxR is annotated as itself (xi2annotator a5b081a)."""
    request = _kmr_request([mods1, mods2], [0, 0])
    # y2 (MR, no crosslinker: linked at K) of the unmodified and of the oxidised peptide, z=1
    request['peaks'] = [{'mz': 306.1595, 'intensity': 100.0}, {'mz': 322.1544, 'intensity': 100.0}]
    response = annotate(request)
    oxidised = 0 if mods1 == OXIDISED else 1
    fragments = sorted((f['name'], f['peptideId'], f['sequence']) for f in response['fragments'])
    assert fragments == sorted([('y2', oxidised, 'MoxR'), ('y2', 1 - oxidised, 'MR')])
    expected_mz = (2 * KMR_MASS + OX_MASS + BS3_MASS) / 3 + PROTON_MASS
    assert response['calculatedMZ'] == pytest.approx(expected_mz, abs=1e-3)


@pytest.mark.parametrize('n_peptides, link_sites, linker_mass', [
    (1, [-1], 0),                # linear (as xiVIEW sends xi2 linears)
    (1, [None], 0),              # linear (null link site)
    (2, [-1, -1], 0),            # noncovalent pair
    (2, [None, None], 0),        # noncovalent pair (null link sites)
    (1, [0], BS3_MASS),          # looplink (xiVIEW sends its first link site)
    (2, [0, 0], BS3_MASS),       # crosslinked pair
    (1, None, BS3_MASS),         # no link sites: the crosslinker decides
])
def test_crosslinker_mass_only_for_linked_peptides(n_peptides, link_sites, linker_mass):
    """The precursor gets the crosslinker mass unless the link sites say it's unlinked."""
    response = annotate(_kmr_request([UNMODIFIED] * n_peptides, link_sites))
    expected_mz = (n_peptides * KMR_MASS + linker_mass) / 3 + PROTON_MASS
    assert response['calculatedMZ'] == pytest.approx(expected_mz, abs=1e-3)
    assert response['linkSites'] == (link_sites if n_peptides == 2 else [])


@pytest.mark.parametrize('crosslinker_id, name, stubs', [
    (0, 'BS3', set()),
    (1, 'DSSO', {'a', 's', 't'}),
])
def test_crosslinker_choice_and_stubs(crosslinker_id, name, stubs):
    request = load_request('xi2_format_QNCcmELFEQLGEYKFQNALLVR-KQTALVELVK_12-0_z4_BS3.json')
    request['annotation']['config']['crosslinker'] = ['BS3', 'DSSO']
    request['annotation']['crosslinkerID'] = crosslinker_id
    response = annotate(request)
    assert response['crosslinkerID'] == crosslinker_id
    assert response['config']['crosslinker'][crosslinker_id]['name'] == name
    assert {f['stub'] for f in response['fragments'] if f['stub']} == stubs


@pytest.mark.parametrize('change, message', [
    ({'crosslinker': ['BS3', 'DSSO'], 'crosslinkerID': None}, 'no crosslinkerID'),
    ({'crosslinker': ['BS3', 'DSSO'], 'crosslinkerID': 2}, 'out of range'),
    ({'crosslinker': []}, 'no crosslinker in config'),
    ({'link_sites': [0, -1]}, 'Only one of the 2 peptides'),
    ({'link_sites': [0]}, '2 peptides need 2 link sites'),
    ({'n_peptides': 3}, 'Unsupported number of peptides'),
])
def test_errors(change, message):
    request = load_request('xi2_format_AKT-KMR_1-0_z3_BS3.json')
    if 'crosslinker' in change:
        request['annotation']['config']['crosslinker'] = change['crosslinker']
    if 'crosslinkerID' in change:
        request['annotation']['crosslinkerID'] = change['crosslinkerID']
    if 'link_sites' in change:
        request['LinkSite'] = [{'id': 0, 'peptideId': i, 'linkSite': s}
                               for i, s in enumerate(change['link_sites'])]
    if 'n_peptides' in change:
        request['Peptides'] = (request['Peptides'] * 2)[:change['n_peptides']]
    with pytest.raises(ValueError, match=message):
        annotate(request)
