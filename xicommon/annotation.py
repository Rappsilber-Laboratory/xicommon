"""
Spectrum annotation for xi2 data (xiSEARCH2 config + xi2 peptides).

Lives in xicommon so that every API that serves xiVIEW (crosslinking-api,
xiview-website) can use the same code.

Based on xi2annotator/annotation.py (xi2annotator 1.0.4 plus the unreleased
find_xi2_peptide_indices fix), but with every xi1/xi2 format conversion taken out.
It assumes the request is already in the format xicommon wants, and returns what
xicommon computes, serialised the same way xi2annotator does for xiSPEC.

Comments marked "FORMAT:" say which format a value is in, and where xi2annotator
(or xiVIEW) currently converts between formats. Line numbers in xicommon refer to
version 1.0.15.

Request this module expects (the xi2 half of what xiVIEW's buildAnnotationRequest
sends today; the xi1 fields it also sends are ignored):

    {
      "annotation": {
        "config": {...},           # xiSEARCH2 Config JSON (see _build_config)
        "crosslinkerID": 0,        # index into config.crosslinker (see _choose_crosslinker)
        "precursorCharge": 3,
        "precursorMZ": 297.5,      # optional
        "precursorIntensity": 1e6  # optional
      },
      "Peptides": [                # 1 = linear, 2 = crosslinked or noncovalent
        {"base_sequence": "AKT", "modification_ids": [], "modification_positions": []},
        ...
      ],
      "LinkSite": [                # only read for 2 peptides
        {"id": 0, "peptideId": 0, "linkSite": 1},
        {"id": 0, "peptideId": 1, "linkSite": 0}
      ],
      "peaks": [{"mz": ..., "intensity": ...}, ...]   # added by the route from the DB
    }
"""
import re

import numpy as np
from xicommon import const
from xicommon.config import Config
from xicommon.filters import IsotopeDetector
from xicommon.fragment_peptides import fragment_crosslinked_peptide_pair, \
    fragment_linear_peptide, fragment_noncovalent_peptide_pair
from xicommon.fragmentation import include_losses, spread_charges
from xicommon.mock_context import MockContext
from xicommon.spectra_reader import Spectrum

# xi2 modification position meaning C-terminal (see _build_peptide_db)
XI2_CTERM_POSITION = 32767
# split an Xmod peptide into modified residues (modX uses const.PEPTIDE_TO_AMINO_ACID)
XMOD_PEPTIDE_TO_AMINO_ACID = re.compile(b'([A-Z][^A-Z\\-]*)')


def annotate(request):
    """
    Annotate one spectrum match.

    The steps follow xi2annotator.annotation.annotate_request; its step letters
    (a-f) are given in each step's comment.

    :param request: annotation request (see module docstring); not modified
    :return: annotation response (see _build_response)
    """
    annotation = request['annotation']

    # step a: config
    config = _build_config(annotation['config'])

    # step c: crosslinker
    crosslinker_idx = _choose_crosslinker(config, annotation.get('crosslinkerID'))
    crosslinker = config.crosslinker[crosslinker_idx] if crosslinker_idx is not None else None

    # step d: peptide database
    ctx = MockContext(config)
    pep_idx = _build_peptide_db(ctx, request['Peptides'])

    # step e: spectrum, fragments, annotation
    precursor = {
        'mz': annotation.get('precursorMZ'),
        'charge': annotation['precursorCharge'],
        'intensity': annotation.get('precursorIntensity', -1),
    }
    spectrum = Spectrum(precursor,
                        np.array([p['mz'] for p in request['peaks']]),
                        np.array([p['intensity'] for p in request['peaks']]),
                        -1)
    # Isotope cluster detection. Its settings come from config.isotope_config,
    # which a stored search config normally doesn't set, so xicommon's defaults apply.
    full_match_spectrum = IsotopeDetector(ctx).process(spectrum)

    link_sites = _link_sites(request)
    is_linked = _is_linked(crosslinker, link_sites)
    fragments = _fragment(ctx, config, pep_idx, link_sites, crosslinker, precursor['charge'])
    annotations = full_match_spectrum.annotate_spectrum(fragments, ctx)

    # step f: response
    return _build_response(ctx, config, pep_idx, link_sites, is_linked, crosslinker,
                           crosslinker_idx, full_match_spectrum, annotations, precursor)


# ---------------------------------------------------------------------------
# step a: config
# ---------------------------------------------------------------------------

def _build_config(config_json):
    """
    Build the xicommon Config object from a xiSEARCH2 config dictionary.

    FORMAT: xi2 only. config_json is the xiSEARCH2 config dictionary as derived from
    JSON, i.e. the search.config column (s_config) that xiSEARCH2 stores verbatim 
    from the config file it was run with (xisearch2/__main__.py:724). xiVIEW passes it
    through unchanged as annotation.config.

    Not done here, unlike xi2annotator:
    - No xi1 config (annotation.fragmentTolerance / ions / modifications / losses /
      crosslinker.modMass + stubs1/stubs2). xi2annotator converts that with
      create_config_from_json_format (annotation.py:385-457). mzIdentML/PRIDE data
      would need that conversion, or a converter that writes this format.
    - No default losses. xi2annotator adds H2O and NH3 when config.fragmentation
      has no losses (annotation.py:43-53); xicommon's own default is no losses
      (config.py:896), which is also what the search used. If the display should
      show H2O/NH3 anyway, that is a choice for whoever builds the config.
    - No changes from xiVIEW's settings form. xiVIEW's form_to_json_request_xi2
      (DataSettingsView.js:360-466) edits the config client-side; that should send
      a config that is already correct.

    Note: a stored config can name a preset, e.g. "crosslinker": "DSSO". Config()
    expands the name from the installed xicommon (config.py:102), so its
    cleavage_stubs come from this xicommon version, not from the stored JSON.
    Not a format conversion, but the result depends on the xicommon version.
    """
    return Config(**config_json)


# ---------------------------------------------------------------------------
# step c: crosslinker
# ---------------------------------------------------------------------------

def _choose_crosslinker(config, crosslinker_id):
    """
    Pick the crosslinker index for this match.

    FORMAT: crosslinker_id is the index into config.crosslinker, i.e. the
    crosslinker_id that xiSEARCH2 writes for the match
    (xisearch2/pg_result_writer.py:723) and that xiVIEW gets as the match's `cl`.

    xiVIEW currently hardcodes crosslinkerID = 0 (load-spectrum.js:324), so a
    match made with a different crosslinker in a multi-crosslinker search is
    annotated with the wrong one. When crosslinkerID is missing, xiVIEW empties
    config.crosslinker client-side (load-spectrum.js:464), which also drops the
    stubs. Both need fixing in xiVIEW; here an explicit index is just used.

    :return: index into config.crosslinker, or None if the config has none
    """
    if len(config.crosslinker) == 0:
        return None
    if crosslinker_id is None:
        # xi2annotator raises on an explicit null (config.crosslinker[None]);
        # here a missing/null id only works when there is no ambiguity.
        if len(config.crosslinker) == 1:
            return 0
        raise ValueError(f"Config has {len(config.crosslinker)} crosslinkers but the "
                         "request has no crosslinkerID")
    if not 0 <= crosslinker_id < len(config.crosslinker):
        raise ValueError(f"crosslinkerID {crosslinker_id} out of range "
                         f"({len(config.crosslinker)} crosslinkers in config)")
    return crosslinker_id


# ---------------------------------------------------------------------------
# step d: peptide database
# ---------------------------------------------------------------------------

def _build_peptide_db(ctx, peptides):
    """
    Set up the MockContext peptide database and find the request's peptides in it.

    FORMAT: xi2 peptides only:
    - base_sequence: unmodified sequence, uppercase residues only.
    - modification_ids: 0-based indexes into config.modification.modifications.
      These must index the *same* config that was passed in; with a preset or
      reordered list they would point at the wrong modification.
    - modification_positions: 0 = N-terminal, 1..n = residue (1-based),
      32767 = C-terminal. This is what xicommon's setup_peptide_db_xi2annotator
      actually does (mock_context.py:100-145); its comment at :120 ("0-based, -1
      is n-terminal") is wrong.

    Not done here, unlike xi2annotator:
    - No xi1 peptides (Peptides[].sequence = [{aminoAcid, Modification}]). There
      the modifications are joined into a modX string and matched to the config
      by name (annotation.py:91-103 -> xicommon modified_peptides_from_sequences).
      xiVIEW's xi2 Apply (form_to_json_request_xi2) currently sends only those,
      and changeMod edits only those, so both would need to send xi2 peptides.
    - xiVIEW currently gets xi2 peptide sequences with modifications embedded in
      lowercase (seq from the API) plus m_as / m_ps; base_sequence and the ids /
      positions are derived from those in the JS (peptide.js). Sending the DB's
      base_seq / mod ids / mod positions straight through would avoid that.

    :return: list of peptide db indexes, in request order
    """
    if len(peptides) not in (1, 2):
        raise ValueError(f"Unsupported number of peptides: {len(peptides)}")
    base_seqs = [p['base_sequence'].encode('ascii') for p in peptides]
    mod_ids = [p['modification_ids'] for p in peptides]
    mod_pos = [p['modification_positions'] for p in peptides]

    ctx.setup_peptide_db_xi2annotator(base_seqs, mod_ids, mod_pos)

    # The db is sorted, so find each request peptide again. Match on base sequence
    # AND modifications (from the unreleased fix in xi2annotator's
    # find_xi2_peptide_indices; the released 1.0.4 matches on base sequence only,
    # so PEPTIDEK and oxidised PEPTIDEK resolve to the same entry).
    db_peps = ctx.peptide_db.peptides
    db_base_seqs = ctx.peptide_db.unmodified_sequences[db_peps['sequence_index']]
    db_mods = db_peps['modifications']

    pep_idx = []
    for base_seq, ids, positions in zip(base_seqs, mod_ids, mod_pos):
        # Same encoding as setup_peptide_db_xi2annotator: [nterm, cterm, AA1..AAn],
        # mod ids shifted by 1 (0 = unmodified).
        mods = np.zeros(db_mods.shape[1], dtype=db_mods.dtype)
        for mod_id, position in zip(ids, positions):
            if position == 0:
                mods[0] = mod_id + 1
            elif position == XI2_CTERM_POSITION:
                mods[1] = mod_id + 1
            else:
                mods[position + 1] = mod_id + 1
        matches = np.where((db_base_seqs == base_seq) & np.all(db_mods == mods, axis=1))[0]
        if len(matches) == 0:
            raise ValueError(f"Peptide {base_seq.decode()} with modifications {ids} at "
                             f"{positions} not found in peptide db")
        pep_idx.append(int(matches[0]))
    return pep_idx


# ---------------------------------------------------------------------------
# step e: fragments
# ---------------------------------------------------------------------------

def _link_sites(request):
    """
    Read the link sites, one per peptide.

    FORMAT: LinkSite[i].linkSite is 0-based on the peptide's residues (that is
    what xicommon's fragment_crosslinked_peptide_pair uses); -1 or null means
    the peptide isn't linked. The DB and xiVIEW's table use 1-based sites;
    xiVIEW subtracts 1 when building the request (load-spectrum.js:288/:290).
    That stays in xiVIEW for now. The order of LinkSite is assumed to match
    Peptides (xi2annotator assumes the same; peptideId is not checked there either).
    xiVIEW sends a linear as [-1] and a looplink as its first link site.

    :return: list of link sites (may be empty if the request has none)
    """
    return [site.get('linkSite') for site in request.get('LinkSite') or []]


def _is_unlinked_site(link_site):
    """True if a link site says its peptide isn't linked (-1, or null)."""
    return link_site is None or link_site == -1


def _is_linked(crosslinker, link_sites):
    """
    Whether the precursor carries the crosslinker.

    Same rule as xi2annotator's bug-fixes branch (23865a1, 46e621d): linked if
    there is a crosslinker, unless the request's link sites are all unlinked
    (a linear or a noncovalent pair). Without link sites, the crosslinker decides.
    So a single peptide with a link site (a looplink) gets the crosslinker mass,
    though it is fragmented as a linear (see _fragment).
    """
    if crosslinker is None:
        return False
    return not (len(link_sites) > 0 and all(_is_unlinked_site(s) for s in link_sites))


def _fragment(ctx, config, pep_idx, link_sites, crosslinker, precursor_charge):
    """
    Generate theoretical fragments with losses and charge states.

    No format conversions: everything here is xicommon working on its own Config
    and peptide db.
    - fragment_* build the basic ion series via the cython Fragmentation in the
      context (xicommon/cython/fragmentation.pyx), fragment_peptides.py:30/74/215.
      Stub fragments come from crosslinker.cleavage_stubs (fragment_peptides.py:182).
    - include_losses (fragmentation.py:431) adds config.fragmentation.losses.
    - spread_charges (fragmentation.py:560) spreads up to the precursor charge.
    These are the same functions xiSEARCH2 uses when it scores a match
    (xisearch2/crosslink.py:188-189).
    """
    add_precursor = config.fragmentation.add_precursor
    if len(pep_idx) == 1:
        # Also for looplinks: xicommon has no looplink fragmentation, and neither
        # does xi2annotator, so fragments that span the loop are missing.
        fragments = fragment_linear_peptide(pep_idx[0], ctx, add_precursor=add_precursor)
    elif len(link_sites) != 2:
        raise ValueError(f"2 peptides need 2 link sites, got {len(link_sites)}")
    elif _is_unlinked_site(link_sites[0]) and _is_unlinked_site(link_sites[1]):
        fragments = fragment_noncovalent_peptide_pair(pep_idx[0], pep_idx[1], ctx,
                                                      add_precursor=add_precursor)
    elif _is_unlinked_site(link_sites[0]) or _is_unlinked_site(link_sites[1]):
        raise ValueError(f"Only one of the 2 peptides has a link site: {link_sites}")
    elif crosslinker is not None:
        fragments = fragment_crosslinked_peptide_pair(pep_idx[0], pep_idx[1],
                                                      link_sites[0], link_sites[1],
                                                      crosslinker, ctx,
                                                      add_precursor=add_precursor)
    else:
        raise ValueError("2 peptides with link sites but no crosslinker in config")

    # xi2annotator passes [0] for linears instead of the db index; the same for a
    # one-peptide db, the index is used here for consistency.
    fragments = include_losses(fragments, pep_idx, ctx)
    return spread_charges(fragments, ctx, precursor_charge)


# ---------------------------------------------------------------------------
# step f: response
# ---------------------------------------------------------------------------

def _build_response(ctx, config, pep_idx, link_sites, is_linked, crosslinker,
                    crosslinker_idx, full_match_spectrum, annotations, precursor):
    """
    Serialise the annotation.

    peaks / clusters / fragments / calculatedMZ / precursorError are built exactly
    as in xi2annotator (annotation.py:120-283), because that is the shape xiSPEC
    draws. That is serialisation of xicommon's output, not an xi1/xi2 conversion.

    Left out, unlike xi2annotator (annotation.py:285-336), because they are
    conversions back to xi1 for xiSPEC:
    - annotation.crosslinker {name, modMass, specificity, stubs1, stubs2,
      cleavage_stubs}: stubs as "name:mass:pairs" strings, stubs1 == stubs2.
      xiSPEC reads modMass (precursor/display) and cleavage_stubs
      (FragmentationKeyView.js:91/:165); it can read them from the config instead.
    - annotation.modifications [{id, aminoAcids, mass}] and annotation.losses
      [{id, specificity, mass}] with CTerm/NTerm. xiSPEC's settings view and
      changeMod read these; they are in config.modification.modifications and
      config.fragmentation.losses (masses resolved from compositions).
    - The echo of the request. xi2annotator returns the request it was given with
      fields added; here only computed values are returned, plus the config the
      annotation used, so the caller doesn't need to know about presets/defaults.
    - returnModSyntax. xiVIEW always asks for Xmod; xi2annotator then writes the
      fragment sequences in Xmod and flips loss specificities (annotation.py:178-
      192, :319-326). Here sequences are written in config.mod_peptide_syntax
      (default modX, config.py:1165). If xiSPEC needs Xmod, set it in the config.
    """
    # peaks (mz-ordered) with the clusters each belongs to
    cluster_peaks = full_match_spectrum.isotope_cluster_peaks
    _, cluster_first_idx = np.unique(cluster_peaks['cluster_id'], return_index=True)
    peaks = [
        {'mz': float(mz), 'intensity': float(intensity),
         'clusterIds': [int(c) for c in
                        cluster_peaks['cluster_id'][cluster_peaks['peak_id'] == peak_id]]}
        for peak_id, (mz, intensity) in enumerate(
            zip(full_match_spectrum.mz_values, full_match_spectrum.int_values))
    ]
    clusters = [
        {'charge': int(charge),
         'firstPeakId': int(cluster_peaks['peak_id'][cluster_first_idx[i]])}
        for i, charge in enumerate(full_match_spectrum.isotope_cluster_charge_values)
    ]

    fragments = _serialise_fragments(ctx, config, pep_idx, annotations)

    # theoretical precursor m/z and error
    peptides_mass = ctx.peptide_db.peptide_mass(np.arange(len(pep_idx))).sum()
    if is_linked:
        peptides_mass += crosslinker.mass
    calc_mz = peptides_mass / precursor['charge'] + const.PROTON_MASS
    if precursor['mz'] is None:
        precursor_error = None
    else:
        precursor_error = {'tolerance': (precursor['mz'] - calc_mz) / calc_mz * 1e6,
                           'unit': 'ppm'}

    return {
        'peaks': peaks,
        'clusters': clusters,
        'fragments': fragments,
        # FORMAT: the request's 0-based link sites for a pair; [] for a single
        # peptide (xi2annotator also overwrites LinkSite with [] for those).
        'linkSites': list(link_sites) if len(pep_idx) == 2 else [],
        'calculatedMZ': float(calc_mz),
        # xi2annotator sends '' when there is no precursor m/z; None here.
        'precursorError': precursor_error,
        # FORMAT: xi2. The resolved config (presets expanded, masses computed from
        # compositions), as a plain dict. xiSPEC currently expects the xi1 blocks
        # listed in the docstring instead.
        'config': config.to_dict(excl_defaults=False),
        'crosslinkerID': crosslinker_idx,
        # xicommon's version, which xi2annotator reports as xiVersion
        'xiVersion': const.VERSION,
    }


def _serialise_fragments(ctx, config, pep_idx, annotations):
    """
    Group annotations into fragments, as xi2annotator does (annotation.py:175-268).

    FORMAT: matches xi2annotator's xiSPEC fragment format:
    - name: ion type + number, '+P' if not a linear-fragment (LN false), stub,
      '_' + loss if any loss.
    - peptideId 0-based (xicommon's pep_id is 1-based).
    - range[].from / .to: 0-based, inclusive (xicommon's ranges are end-exclusive).
    - sequence: modified sequence in config.mod_peptide_syntax (see _build_response).
    """
    if len(annotations) == 0:
        return []

    # each peptide as a list of modified residues, for the fragment sequences
    if config.mod_peptide_syntax == 'modX':
        pep_to_aa_re = const.PEPTIDE_TO_AMINO_ACID
    else:
        # FORMAT: Xmod splitter; xicommon has none, this is xi2annotator's (annotation.py:183)
        pep_to_aa_re = XMOD_PEPTIDE_TO_AMINO_ACID
    pep_mod_arr = [pep_to_aa_re.findall(ctx.peptide_db.mod_pep_sequence([idx])) for idx in pep_idx]
    if len(pep_mod_arr) == 1:
        pep_mod_arr.append([])

    fragment_cols = ['ion_type', 'idx', 'pep_id', 'LN', 'loss', 'nlosses', 'stub', 'ranges']
    annotations.sort(order=fragment_cols)
    if len(annotations) == 1:
        unique_frags, frag_starts, frag_counts = annotations[fragment_cols], [0], [1]
    else:
        unique_frags, frag_starts, frag_counts = np.unique(
            annotations[fragment_cols], return_index=True, return_counts=True)

    fragments = []
    for f, start, count in zip(unique_frags, frag_starts, frag_counts):
        ion_type = f['ion_type'].decode('ascii')
        stub = f['stub'].decode('ascii')
        name = ion_type
        if f['ion_type'] != b'P':
            name += str(f['idx'])
        if not f['LN']:
            name += '+P'
        name += stub
        if f['nlosses'] > 0:
            name += '_' + f['loss'].decode('ascii')

        f_annotations = annotations[start:start + count]
        cluster_ids = [int(a['cluster_id']) for a in f_annotations]
        cluster_info = [{
            'Clusterid': int(a['cluster_id']),
            'calcMZ': float(a['frag_mz']),
            'error': float(a['rel_error'] / 1e-6),
            'errorUnit': 'ppm',
            'matchedMissingMonoIsotopic': int(a['missing_monoisotopic_peak']),
            'matchedCharge': int(a['frag_charge']),
        } for a in f_annotations]

        pep_id = int(f['pep_id']) - 1  # FORMAT: xicommon 1-based -> 0-based
        if f['LN']:
            ranges = [{'peptideId': pep_id,
                       'from': int(f['ranges'][pep_id][0]),
                       'to': int(f['ranges'][pep_id][1]) - 1}]
        else:
            ranges = [{'peptideId': i, 'from': int(r[0]), 'to': int(r[1]) - 1}
                      for i, r in enumerate(f['ranges'])]

        sequence = ' + '.join(
            ''.join(aa.decode() for aa in pep_mod_arr[i][r[0]:r[1]])
            for i, r in enumerate(f['ranges']) if r.sum() > 0)

        fragments.append({
            'name': name,
            'ionNumber': int(f['idx']),
            'peptideId': pep_id,
            'range': ranges,
            'type': ion_type,
            'class': 'lossy' if f['nlosses'] > 0 else 'non-lossy',
            'nlosses': int(f['nlosses']),
            'stub': stub,
            'clusterIds': cluster_ids,
            'clusterInfo': cluster_info,
            'sequence': sequence,
        })
    return fragments
