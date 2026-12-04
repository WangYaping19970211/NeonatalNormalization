"""neonorm_eval: the QC of the pipeline (neonorm.py) and the evaluation of the project (notebooks 3-9), apart from the
pipeline, so that neonorm.py is the pipeline only.

    QC of the registrations one by one (project notebooks 3, 5, 6, 9, 10; command line --direct_norm_qc; Slurm:
    submit_direct_normalize_qc_array; the QC tutorial uses pipeline_qc, the QC at MNI, instead)
       direct_norm_qc(normalize_json)            the reference cerebellum of the scan (brain_to_cerebellum: SUITPy on
                                                 the skull-stripped T1 + T2 + brain mask, medoid of 2-3 runs; made if
                                                 missing); per template correlation, brain and cerebellum Dice and
                                                 HD95, Jacobian, figures (registration_qc)
       direct_qc_flags, plot_direct_qc_by_age    the flags against the QC of this project, the figure by age
    The template steps (avgsubj_edge, tpl2tpl_edge), the template cerebellums, the evaluation at MNI (eval_groups,
    plot_by_month, longitudinal_r, logjd_bias, edge_bias, edge_rmse, adult_mni_metrics, ...) and their Slurm jobs.

Usage:
    python neonorm_eval.py --direct_norm_qc <out_dir>/<prefix>_direct_normalize.json
"""

import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

import neonorm
from neonorm import (
    ANTS_VERSION,
    BCP_MONTHS,
    HERE,
    JACOBIAN_ARGS,
    MNI_NAME,
    N4_ORDER,
    N4_REGIONS,
    NORM_JOB,
    SETTINGS,
    _as_3d,
    _avgsubj_scan_field,
    _job_script,
    _load_bool,
    _sbatch,
    _section,
    _submit_array,
    adjacent_chain,
    avgsubj_field_without,
    chain_transforms,
    environment_info,
    main,
    mni_template,
    n4correction_and_head2brain,
    n_threads,
    register_to_template,
    rotation_search_init,
    run_ants,
    template_by_name,
)


DICE_MIN = 0.95          # QC: agreement of two SUITPy runs (SUITPy is not deterministic and can misplace the cerebellum)


CEREB_DICE_MIN = 0.90    # QC (direct_norm_qc): below this cerebellum Dice with the main template, needs_visual_check (provisional)


# Flags of the registrations of new scans (direct_qc_flags) against the QC of this project: per group (BCP template;
# MNI by age group) median and robust scale of the registrations that passed the visual QC (notebooks 3, 5; made by
# Script/make_direct_qc_reference.py of the project, not in the repository)
DIRECT_QC_REFERENCE = HERE / 'data' / 'direct_qc_reference.tsv'


# the values of these registrations (role nearest: to the nearest BCP template; MNI; age and metrics, no IDs) for
# plot_direct_qc_by_age
DIRECT_QC_VALUES = HERE / 'data' / 'direct_qc_reference_values.tsv'


DIRECT_QC_CHECKS = {'t1_corr': -1, 'brain_log10_hd95': 1, 'cerebellum_log10_hd95': 1}  # sign: 1 = high is worse


REVIEW_Z = 3             # flag: robust z beyond this in the worse direction (T1 r: z < -3; log10 HD95: z > 3)


HD95_MIN_EXCESS_MM = {'BCP': 2.4, 'MNI': 3.0}  # HD95 flags also this far above the median: 3 voxels of the template


MNI_T1R_MIN = 0.5        # flag of direct_qc_flags (step 2): T1 r with MNI below this, likely failed (rerun of
                         # 2026-11-27, notebook 5: failed direct registrations up to 0.42, usable ones from 0.48)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def is_current(json_file, templates=None):
    """True if json_file exists and its registrations were made with the current SETTINGS: a direct_normalize json
    (every template of `templates`, default all of the json, under 'normalize'), or a json with 'settings' at the top
    (tpl2tpl_edge, avgsubj_edge, scan_to_mni). For the redo of the notebooks: with redo, an output counts as done
    only if is_current; without, if it exists."""
    f = Path(json_file)
    if not f.exists():
        return False
    log = json.loads(f.read_text())
    if 'normalize' in log:
        regs = log['normalize']
        names = list(templates) if templates else list(regs)
        return bool(names) and all(regs.get(n, {}).get('settings') == SETTINGS for n in names)
    return log.get('settings') == SETTINGS


def qc_is_current(normalize_json):
    """True if <prefix>_direct_normalize_qc.json exists and is newer than every registration (1Warp) of normalize_json,
    i.e. direct_norm_qc ran after the last register_to_template of the scan."""
    nj = Path(normalize_json)
    q = nj.with_name(nj.name.replace('_direct_normalize.json', '_direct_normalize_qc.json'))
    if not (nj.exists() and q.exists()):
        return False
    regs = json.loads(nj.read_text()).get('normalize', {})
    return all(not Path(r['warp']).exists() or q.stat().st_mtime >= Path(r['warp']).stat().st_mtime for r in regs.values())


def bracket_templates(age_months):
    """The two neighbouring templates of the chain (adjacent_chain) around age_months, (a, b) with a <= age < b: the
    avgsubj edge a -> b (notebook 4) averages template a -> scan -> template b over the scans of this bracket, so each
    of them is registered to both (notebook 3, 3.1.0). From the last BCP month on: (BCP60M, MNI). The avgsubj edges of
    notebook 3 and 4 since 2026-11-02: avgsubj_edges (sliding age windows); this bracket is one of them."""
    i = max(k for k, m in enumerate(BCP_MONTHS) if m <= age_months)
    chain = adjacent_chain()
    return chain[i], chain[i + 1]


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def suitpy_cerebellum(t1, out_dseg, t2=None, brain_mask=None):
    """SUITPy isolate() on the T1, optionally with a T2 on the T1 grid and a brain mask: the one SUITPy call of the project
    (whole head: synthstrip_age_specific and skull_strip.head_to_cerebellum; skull-stripped: brain_to_cerebellum; templates:
    bcp_template_cerebellum). Returns out_dseg, or None if SUITPy finds no cerebellum."""
    import ants
    import SUITPy as suit
    with tempfile.TemporaryDirectory() as tmp:
        t1_tmp = os.path.join(tmp, 'T1.nii.gz')
        ants.image_write(_as_3d(ants.image_read(str(t1))), t1_tmp)
        t2_tmp = None
        if t2:
            t2_tmp = os.path.join(tmp, 'T2.nii.gz')
            ants.image_write(_as_3d(ants.image_read(str(t2))), t2_tmp)
        try:
            suit.isolate(t1_file=t1_tmp, t2_file=t2_tmp,
                         brain_mask_file=str(brain_mask) if brain_mask else None, result_folder=tmp, verbose=False)
        except AttributeError:  # no cerebellum found: isolate() fails writing an empty result (e.g. BCP 01M, T1 only)
            return None
        shutil.copy(os.path.join(tmp, 'T1_cerebellum_dseg.nii.gz'), out_dseg)
    return out_dseg


# ---------------------------------------------------------------------------
# Step 1 (preprocessing): 1a orientation, 1b brain mask, 1c N4 + skull stripping (n4correction_and_head2brain, n4_region)
# ---------------------------------------------------------------------------


def save_union_mask(mask_files, out_file):
    """Union of masks on one grid (e.g. the masks of brain_mask_methods) as uint8, header of the first mask."""
    ref = nib.load(mask_files[0])
    brain = np.any([_load_bool(f) for f in mask_files], axis=0)
    nib.save(nib.Nifti1Image(brain.astype(np.uint8), ref.affine, ref.header), out_file)
    return str(out_file)


# ---------------------------------------------------------------------------
# QC of steps 1-2: registration_qc, direct_norm_qc
# ---------------------------------------------------------------------------


QC_COLOURS = {'tpl_mask': ('red', 'brain outline'), 'tpl_cereb': ('lime', 'cerebellum'),
              'mov_mask': ('#ffff00', 'brain mask of the scan'),
              'mov_cereb': ('#0a84ff', 'cerebellum of the scan')}  # as Figure 1 b, c of the paper: the template brain
# outline red over its cerebellum shaded green; the masks of the scan moved there yellow and blue (until 2026-12-02 the
# template yellow / blue, the scan red / green); also the scan in its own space (notebook 3, 3.2.2)
QC_LINEWIDTH = 1.5
QC_CEREB_ALPHA = 0.3  # the shade of the template cerebellum (Figure 1 b, c)


def registration_qc_figure(tpl, warped, tpl_mask, tpl_cereb, out_png, text, mov_mask=None, mov_cereb=None,
                           tpl_name='template'):
    """Template (upper row) and the warped T1 (lower row), sagittal, coronal and axial through the centre of the template
    cerebellum (without one: of the template brain mask). Both rows, as Figure 1 b, c of the paper: the template brain
    outline (red) over the template cerebellum shaded green; lower row also the brain mask (yellow) and cerebellum
    (blue) of the moving image moved to the template (mov_mask, mov_cereb: e.g. the scan's own, as registration_qc moves
    them for Dice / HD95), so that a boundary error (HD95) shows as the gap between red and yellow, green and blue
    (QC_COLOURS). tpl_name: the template in the titles and the key (e.g. 'MNI'). Since 2026-12-02; 2026-11-27 to
    2026-12-02 the template yellow / blue and the scan red / green; until 2026-11-27 also the brain centre and only the
    template outlines (red, green) on both rows."""
    import matplotlib
    if 'inline' not in matplotlib.get_backend():  # in a notebook keep its inline figures (Agg there stops plt.show)
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    use_cereb = tpl_cereb is not None and np.any(tpl_cereb)
    c = np.round(np.mean(np.nonzero(tpl_cereb if use_cereb else tpl_mask), axis=1)).astype(int)
    where = 'through the cerebellum' if use_cereb else 'through the brain centre'
    at = 'the template' if tpl_name == 'template' else tpl_name
    rows = [(tpl_name, tpl, []), (f'scan at {at}', warped, [('mov_mask', mov_mask), ('mov_cereb', mov_cereb)])]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    for row, (name, img, scan_layers) in zip(axes, rows):
        vmax = np.percentile(img[tpl_mask], 99)
        for axis, ax in enumerate(row):
            sl = lambda v: np.take(v, c[axis], axis=axis).T
            ax.imshow(sl(img), cmap='gray', vmin=0, vmax=vmax, origin='lower')
            if use_cereb and sl(tpl_cereb).any():  # the template cerebellum shaded, below the brain outline
                ax.contourf(sl(tpl_cereb).astype(float), levels=[0.5, 1.5], colors=QC_COLOURS['tpl_cereb'][0],
                            alpha=QC_CEREB_ALPHA)
                ax.contour(sl(tpl_cereb).astype(float), levels=[0.5], colors=QC_COLOURS['tpl_cereb'][0],
                           linewidths=QC_LINEWIDTH / 2)
            for key, m in [('tpl_mask', tpl_mask)] + scan_layers:
                if m is not None and sl(m).any():
                    ax.contour(sl(m).astype(float), levels=[0.5], colors=QC_COLOURS[key][0], linewidths=QC_LINEWIDTH)
            ax.axis('off')
        row[0].set_title(f'{name}, {where}', fontsize=9, loc='left', pad=6)
    keys = ['tpl_mask'] + (['tpl_cereb'] if use_cereb else []) + [k for k, m in rows[1][2] if m is not None]
    label = lambda k: f'{tpl_name} {QC_COLOURS[k][1]}' if k.startswith('tpl') else f'{QC_COLOURS[k][1]}, at {at}'
    handles = [plt.Rectangle((0, 0), 1, 1, fc=QC_COLOURS[k][0], alpha=QC_CEREB_ALPHA, ec=QC_COLOURS[k][0], label=label(k))
               if k == 'tpl_cereb' else plt.Line2D([], [], color=QC_COLOURS[k][0], lw=3, label=label(k)) for k in keys]
    fig.legend(handles=handles, loc='lower center', ncol=len(keys), frameon=False, fontsize=9)
    fig.suptitle(text, fontsize=9, ha='left', x=0.02)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95), h_pad=2.5)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return str(out_png)


def edge_corr(t1, t2_on_t1, brain_mask):
    """Edge agreement of a T1 and a T2 on the same grid inside brain_mask (file or boolean array): correlation of their
    gradient magnitudes. About 0.4-0.6 when the T2 lies on the T1, about 0 when it does not (BCP, 2026-10-27)."""
    mask = brain_mask if isinstance(brain_mask, np.ndarray) else _load_bool(brain_mask)
    grad = lambda f: np.sqrt(sum(g ** 2 for g in np.gradient(np.squeeze(np.asanyarray(nib.load(f).dataobj)).astype(float))))
    return float(np.corrcoef(grad(t1)[mask], grad(t2_on_t1)[mask])[0, 1])


def n4_is_current(t1_brain):
    """True if <prefix>_T1w_brain_n4.nii.gz and its record <prefix>_T1w_brain_n4.json (n4correction_and_head2brain,
    since 2026-11-25) exist and the record has ANTS_VERSION and an N4 of N4_REGIONS (since 2026-11-27 by the skull
    strip; N4_ORDER, the whole head, 2026-11-25 to 2026-11-27)."""
    t1_brain = Path(t1_brain)
    rec = t1_brain.with_name(t1_brain.name.replace('.nii.gz', '.json'))
    if not (t1_brain.exists() and rec.exists()):
        return False
    r = json.loads(rec.read_text())
    return r.get('ants_version') == ANTS_VERSION and r.get('n4') in N4_REGIONS.values()


def n4_batch(items):
    """n4correction_and_head2brain of each item (dict: t1, brain_mask, t2 or None, out_dir, prefix), one after the other
    (submit_n4). A failed item is reported and the next one run."""
    for k, it in enumerate(items, 1):
        _section(f"{k}/{len(items)} {it['prefix']}")
        try:
            n4correction_and_head2brain(it['t1'], it['brain_mask'], it.get('t2'), it['out_dir'], it['prefix'],
                                        n4_region=it.get('n4_region', 'brain'))
        except Exception as e:
            print(f"FAILED {it['prefix']}: {e}", flush=True)


N4_JOB = {'cpus': 4, 'mem': '8G', 'time': '12:00:00'}  # Slurm resources of one chunk of n4_batch


def submit_n4(items, run_dir, setup='', n_chunks=40):
    """Step 1c again (e.g. with another ANTs version) for many scans whose reoriented T1 and brain mask are kept:
    n4_batch in n_chunks Slurm jobs (job n4). Returns the job ids."""
    chunks = [items[i::n_chunks] for i in range(min(n_chunks, len(items)))]
    return [_submit_python('n4', f'n4_{k}', run_dir, 'n4_batch', {'items': c}, N4_JOB, setup) for k, c in enumerate(chunks)]


def registration_qc(reg, brain_mask, t1_cerebellum=None, tpl_cerebellum=None, out_png=None, title='',
                    full_jacobian=False):
    """QC of one registration (reg: the dict of register_to_template): correlation of the warped t1_brain (reg['warped']) with
    the template T1 inside the template mask; Dice and HD95 (mm, 95th percentile surface distance; also log10(HD95),
    as HD95 is right-skewed) of the warped brain_mask with the template mask, and of the warped t1_cerebellum with
    tpl_cerebellum if both are given; Jacobian determinant inside the template mask (minimum, share <= 0) of the warp
    (reg['warp'], 1Warp: without the affine), or with full_jacobian of the whole transform (all transforms composed into
    one field: with the affine, e.g. the growth between two templates; tpl2tpl_edge, avgsubj_edge; then 'jacobian_of':
    'whole transform'); with out_png, the figure registration_qc_figure. No thresholds yet. Returns a dict."""
    import ants
    binary_like = lambda ref, f: ref.new_image_like((_as_3d(ants.image_read(str(f))).numpy() > 0).astype('float32'))
    t1_img = _as_3d(ants.image_read(reg['t1_brain']))
    fixed = _as_3d(ants.image_read(reg['tpl_t1']))
    tm = binary_like(fixed, reg['tpl_mask']).numpy() > 0
    fwd = reg.get('transforms') or [reg['warp'], reg['affine']]  # 'transforms': e.g. one field (avgsubj_edge)
    warped = (ants.image_read(reg['warped']) if reg.get('warped') else ants.apply_transforms(fixed, t1_img, fwd)).numpy()
    qc = {'t1_corr': float(np.corrcoef(warped[tm], fixed.numpy()[tm])[0, 1])}
    warped_mask = ants.apply_transforms(fixed, binary_like(t1_img, brain_mask), fwd, interpolator='nearestNeighbor')
    warped_mask = warped_mask.numpy() > 0
    qc['brain_dice'] = float(_dice(warped_mask, tm))
    qc['brain_hd95'] = _hd95(warped_mask, tm, fixed.spacing)
    qc['brain_log10_hd95'] = float(np.log10(qc['brain_hd95']))
    tpl_cereb = cereb = None
    if t1_cerebellum and tpl_cerebellum:
        cereb = ants.apply_transforms(fixed, binary_like(t1_img, t1_cerebellum), fwd, interpolator='nearestNeighbor')
        tpl_cereb = binary_like(fixed, tpl_cerebellum).numpy() > 0
        cereb = cereb.numpy() > 0
        qc['cerebellum_dice'] = float(_dice(cereb, tpl_cereb))
        qc['cerebellum_hd95'] = _hd95(cereb, tpl_cereb, fixed.spacing)
        qc['cerebellum_log10_hd95'] = float(np.log10(qc['cerebellum_hd95']))
    with tempfile.TemporaryDirectory() as tmp:
        field = reg['warp']
        if full_jacobian:
            field = os.path.join(tmp, 'field.nii')
            run_ants('antsApplyTransforms', '-d', 3, '-r', reg['tpl_t1'], '-o', f'[{field},1]',
                     *[x for t in fwd for x in ('-t', t)])
        jd = ants.create_jacobian_determinant_image(fixed, field, geom=True).numpy()[tm]  # geometric, as JACOBIAN_ARGS
    if full_jacobian:
        qc['jacobian_of'] = 'whole transform'
    qc['jacobian_min'] = float(jd.min())
    qc['jacobian_nonpositive_share'] = float((jd <= 0).mean())
    if out_png:
        hd95 = lambda k: f'HD95 {qc[k + "_hd95"]:.1f} mm'
        text = (f'{title} | T1 r {qc["t1_corr"]:.3f} | brain Dice {qc["brain_dice"]:.3f}, {hd95("brain")}'
                + (f' | cerebellum Dice {qc["cerebellum_dice"]:.3f}, {hd95("cerebellum")}'
                   if 'cerebellum_dice' in qc else '')
                + f' | min Jacobian {qc["jacobian_min"]:.2f}')
        qc['qc_figure'] = registration_qc_figure(fixed.numpy(), warped, tm, tpl_cereb, out_png, text,
                                                 mov_mask=warped_mask, mov_cereb=cereb if tpl_cereb is not None else None)
    return qc


# ---------------------------------------------------------------------------
# One scan: step 1 (preprocess) and step 2 (direct_normalize)
# ---------------------------------------------------------------------------


def direct_norm_qc(normalize_json, qc_figure=True):
    """QC of steps 1-2, apart from direct_normalize (until 2026-11-12 its part 2c / step 3): QC of one scan
    after the registrations (normalize_json: <prefix>_direct_normalize.json; command line --direct_norm_qc; Slurm:
    submit_direct_normalize_qc_array), the only QC of steps 1-2 (until 2026-11-11 direct_normalization_qc, still an alias;
    step 1 had its own QC of the brain mask; its errors show here, in the registrations).
    The cerebellum of the scan is its reference cerebellum, <prefix>_cerebellum_suitpy_from-brain-N4_dseg.nii.gz of
    brain_to_cerebellum
    (SUITPy on the skull-stripped T1 with the T2 and the brain mask, medoid of 2-3 runs, chosen without any
    registration; the same file as in the evaluation, notebook 5), made here if it is missing (brain_to_cerebellum with the
    T2 of normalize_json, inputs.t2, and the whole-head SUITPy cerebellums of skullstrip/, if any). Until 2026-11-03:
    SUITPy on the T1 alone, run again if its cerebellum Dice with the main template was low, the better run used
    (<prefix>_cerebellum_suitpy_from-T1wbrain*_dseg.nii.gz): that choice depended on the registration, and the T1 alone
    cuts off the inferior cerebellum of infants.
    The template cerebellums are looked up again (template_by_name, in the folder of the registered template T1), not
    taken from normalize_json, so a QC run uses the current ones (bcp_template: -T1_cerebellum_suitpy_dseg).
    registration_qc for every template (figures <prefix>_direct_to-<template>_qc.png). Writes
    <prefix>_direct_normalize_qc.json next to normalize_json ('t1_cerebellum'; 'cerebellum': input and checks of
    brain_to_cerebellum; 'qc' per template; 'needs_visual_check': no cerebellum, or its Dice with the main template, the
    first of normalize_json, below CEREB_DICE_MIN) and returns its content."""
    log = json.loads(Path(normalize_json).read_text())
    if not log.get('normalize'):
        raise FileNotFoundError(f'no registrations in {normalize_json}: run direct_normalize first')
    out_dir, prefix = Path(normalize_json).parent, log['inputs']['prefix']
    brain_mask = log['inputs']['brain_mask']
    main = next(iter(log['normalize']))
    tpl_cereb = {name: template_by_name(name, Path(reg['tpl_t1']).parents[1], Path(reg['tpl_t1']).parent)['cerebellum']
                 for name, reg in log['normalize'].items()}
    cereb, cereb_json = (brain_cerebellum_files(out_dir, prefix)[k] for k in ('dseg', 'json'))
    if not cereb.exists():
        _section('reference cerebellum (brain_to_cerebellum)')
        brain_to_cerebellum(normalize_json, t2=log['inputs'].get('t2'), head_cerebellums=sorted(
            (out_dir / 'skullstrip').glob(f'{prefix}_cerebellum_suitpy_from-T1wReorientHead*_dseg.nii.gz')))
    c = json.loads(cereb_json.read_text()) if cereb_json.exists() else {}
    found = cereb.exists()
    res = {'normalize_json': str(normalize_json), 'main_template': main, 'cerebellum_dice_min': CEREB_DICE_MIN,
           'tpl_cerebellums': tpl_cereb, 'software': environment_info(), 't1_cerebellum': str(cereb) if found else None,
           'cerebellum': {k: c.get(k) for k in ('input', 'rotate', 'n_found', 'medoid_mean_dice', 'head_dice_best',
                                                'needs_visual_check')}, 'qc': {}}
    for name, reg in log['normalize'].items():
        _section(f'QC of the registration to {name}')
        png = out_dir / f'{prefix}_direct_to-{name}_qc.png' if qc_figure else None
        res['qc'][name] = registration_qc(reg, brain_mask, res['t1_cerebellum'], tpl_cereb[name], png, f'{prefix} -> {name}')
    dice = res['qc'][main].get('cerebellum_dice', np.nan)  # nan without a template cerebellum: nothing to check
    res['needs_visual_check'] = bool(not found or dice < CEREB_DICE_MIN)
    with open(out_dir / f'{prefix}_direct_normalize_qc.json', 'w') as f:
        json.dump(res, f, indent=2, default=str)
    return res


direct_normalization_qc = direct_norm_qc  # the name until 2026-11-11 (notebooks 3-5)


def direct_qc_flags(rows, reference=DIRECT_QC_REFERENCE):
    """Flags of registrations (of new scans) against the QC of this project, as notebook 3, 3.2.1 and notebook 5, 5.1,
    but with the groups frozen: the median and the scale of the group come from the reference (registrations of the
    project that passed the visual QC, DIRECT_QC_REFERENCE), not from the new scans, so a flag does not depend
    on how many scans a dataset has. Group: the template (BCP, all ages), MNI by the age group of the visit.
    rows: DataFrame, one row per registration, with template, age_months and the values of registration_qc
    (t1_corr, brain_hd95, brain_log10_hd95, cerebellum_hd95, cerebellum_log10_hd95).
    A registration is flagged (to look at its QC figure, not failed) if
      - a check is an outlier: robust z = (value - median) / scale beyond REVIEW_Z in the worse direction (T1 r: z <
        -REVIEW_Z, lower is worse; log10 HD95: z > REVIEW_Z, higher is worse); an HD95 check also at least HD95_MIN_EXCESS_MM above the median HD95 of the group (the HD95 moves in
        voxel steps, so z > 3 can be one voxel); a missing value (e.g. no cerebellum) is flagged;
      - MNI: T1 r < MNI_T1R_MIN;
      - no reference group (template not in the reference).
    Returns a copy of rows with z_<check>, flags (one text per flag) and flagged."""
    ref = pd.read_csv(reference, sep='\t')
    out = rows.copy().reset_index(drop=True)
    z = {c: np.full(len(out), np.nan) for c in DIRECT_QC_CHECKS}
    flags = [[] for _ in range(len(out))]
    for i, r in out.iterrows():
        mni = r['template'] == MNI_NAME
        for c, sign in DIRECT_QC_CHECKS.items():
            g = ref[(ref['template'] == r['template']) & (ref['metric'] == c) & (ref['age_min_months'] <= r['age_months'])
                    & (r['age_months'] < ref['age_max_months'])]
            if g.empty:
                flags[i].append(f'{c}: no reference group')
                continue
            g = g.iloc[0]
            z[c][i] = (r[c] - g['median']) / g['scale']
            group = f"{r['template']}" + (f", {g['age_min_months']:g}-{g['age_max_months']:g} months" if mni else '')
            if c == 't1_corr':
                far, text = True, f"T1 r {r[c]:.3f}"
            else:
                mm, excess = r[c.replace('log10_', '')], HD95_MIN_EXCESS_MM['MNI' if mni else 'BCP']
                far = not mm - g['median_mm'] < excess  # NaN: flagged
                text = f"{c.split('_')[0]} HD95 {mm:.1f} mm"
            if not sign * z[c][i] <= REVIEW_Z and far:
                flags[i].append(f"{text} (reference median {10 ** g['median'] if c != 't1_corr' else g['median']:.3g}"
                                f" of {group}, n {g['n']:g}; z {z[c][i]:+.1f}, {'lower' if sign < 0 else 'higher'} = worse)")
        if mni and not r['t1_corr'] >= MNI_T1R_MIN:
            flags[i].append(f"T1 r with MNI {r['t1_corr']:.3f} < {MNI_T1R_MIN} (likely failed)")
    for c in DIRECT_QC_CHECKS:
        out[f'z_{c}'] = z[c]
    out['flags'] = [' | '.join(f) for f in flags]
    out['flagged'] = [bool(f) for f in flags]
    return out


HD95_MM_TICKS = ((0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100),  # fine, for a narrow range
                 (0.5, 1, 2, 3, 5, 10, 20, 50, 100))  # coarse


def hd95_mm_axis(ax, lo=None, hi=None, axis='y'):
    """An axis of log10 HD95 values (the <...>_log10_hd95 columns) shown in mm, as the figures of the paper (notebook 7):
    the log scale is kept, the ticks are at round mm values (HD95_MM_TICKS: the fine ones, the coarse ones if more than 7
    fall in the range) between lo and hi (default: the axis limits) and labelled in mm; the limits stay. Every figure
    with an HD95 uses it (axis label 'HD95 (mm, log scale)')."""
    get_lim, set_lim, set_ticks = ((ax.get_ylim, ax.set_ylim, ax.set_yticks) if axis == 'y' else
                                   (ax.get_xlim, ax.set_xlim, ax.set_xticks))
    lims = get_lim()
    lo, hi = (lims[0] if lo is None else lo), (lims[1] if hi is None else hi)
    fine, coarse = ([t for t in v if lo <= np.log10(t) <= hi] for v in HD95_MM_TICKS)
    ticks = fine if len(fine) <= 7 else coarse
    set_ticks(np.log10(ticks), [f'{t:g}' for t in ticks])
    set_lim(*lims)


DIRECT_QC_PLOT = {  # registration_qc value -> panel title (what the metric means), y label (the metric)
    't1_corr': ('Overall structural alignment', 'T1 correlation (r)'),
    'brain_dice': ('Brain overlap', 'Dice'),
    'brain_log10_hd95': ('Brain boundary error', 'HD95 (mm, log scale)'),
    'cerebellum_dice': ('Cerebellum overlap', 'Dice'),
    'cerebellum_log10_hd95': ('Cerebellum boundary error', 'HD95 (mm, log scale)'),
    'jacobian_min': ('Folding', 'Minimum Jacobian'),
}


def _qc_age_x(age_months):
    """x axis of plot_direct_qc_by_age: below OLDER_AGE_EDGES[0] the BCP template months (eval_group_x: each scan at its
    real age between the months), from there one group 8-18Y (linear in age). Returns the groups and the positions."""
    a = np.asarray(age_months, float)
    young = a < OLDER_AGE_EDGES[0]
    _, groups, x_young = eval_group_x(['BCP'] * int(young.sum()), a[young])
    x = np.empty(len(a))
    x[young] = x_young
    lo, hi = OLDER_AGE_EDGES[0], OLDER_AGE_EDGES[-1]
    x[~young] = len(groups) - 0.5 + np.clip((a[~young] - lo) / (hi - lo), 0, 1)
    return list(groups) + ([f'{lo // 12}-{hi // 12}Y'] if (~young).any() else []), x


def _flag_reason(flags, metric, z):
    """' (z -8.0)' / ' (T1 r < 0.5)' if the flags of direct_qc_flags flag a registration by this metric, else ''."""
    text = {'t1_corr': 'T1 r ', 'brain_log10_hd95': 'brain HD95', 'cerebellum_log10_hd95': 'cerebellum HD95'}.get(metric)
    items = [f for f in flags.split(' | ') if text and f.startswith(text)]
    why = [f'z {z:+.1f}' for f in items if 'reference median' in f][:1] + \
          ['T1 r < 0.5' for f in items if f.endswith('(likely failed)')] + ['no value' for f in items if 'nan' in f]
    return f" ({', '.join(why)})" if why else ''


def plot_direct_qc_by_age(rows, values=DIRECT_QC_VALUES):
    """The QC metrics of new registrations by age, among those of the project, in the style of Figure 1 (notebook 5):
    faint grey dots the registrations of the project that passed the visual QC (values, DIRECT_QC_VALUES), the new ones
    flagged (direct_qc_flags) in red (opaque, with their prefix; in the panel of the check that flagged it also the
    reason: z of the check, or T1 r < 0.5), the others in blue (half transparent; the colours of avgsubj and
    tpl2tpl). x: age groups (BCP template months, then 8-18Y), each registration at its real age. One row per metric
    (DIRECT_QC_PLOT), one column per role: to the nearest BCP template and to MNI. rows: the output of direct_qc_flags
    (prefix, role, age_months, the metrics, flagged, flags, z_<check>). Returns the figure."""
    import matplotlib.pyplot as plt
    ref = pd.read_csv(values, sep='\t').assign(new=False)
    d = pd.concat([ref, rows.assign(new=True)], ignore_index=True)
    groups, d['x'] = _qc_age_x(d['age_months'])
    roles = {'nearest': 'Nearest BCP template', 'MNI': 'MNI'}
    new_style = {False: ('tpl2tpl', 0.55, 'ok'), True: ('avgsubj', 1.0, 'flagged')}
    mm = 1 / 25.4
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
          'pdf.fonttype': 42, 'font.size': 6, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
          'ytick.major.width': 0.6, 'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.labelsize': 5,
          'ytick.labelsize': 6, 'axes.labelsize': 6}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(len(DIRECT_QC_PLOT), len(roles), figsize=(183 * mm, 36 * mm * len(DIRECT_QC_PLOT)),
                                 sharex=True, squeeze=False)
        for j, (role, name) in enumerate(roles.items()):
            for i, (k, (title, label)) in enumerate(DIRECT_QC_PLOT.items()):
                ax, v = axes[i, j], d[(d['role'] == role) & d[k].notna()]
                p = v[~v['new']]
                ax.scatter(p['x'], p[k], s=2.5, color=WAY_COLORS['direct'], alpha=0.35, linewidths=0, zorder=1,
                           label='Ref')
                for flagged, (way, alpha, text) in new_style.items():
                    n = v[v['new'] & (v['flagged'] == flagged)]
                    ax.scatter(n['x'], n[k], s=14, color=WAY_COLORS[way], alpha=alpha, edgecolors='white',
                               linewidths=0.3, zorder=3 + flagged, label=text)
                    for r in n.itertuples() if flagged else []:  # the flagged ones: prefix, here the reason too
                        ax.annotate(r.prefix + _flag_reason(r.flags, k, getattr(r, f'z_{k}', np.nan)),
                                    (r.x, getattr(r, k)), xytext=(3, 2), textcoords='offset points', fontsize=5,
                                    color=WAY_COLORS[way], zorder=5)
                if 'hd95' in k:  # log10 mm; ticks labelled in mm
                    hd95_mm_axis(ax)
                ax.set_title(f'{name}\n{title}' if i == 0 else title, fontsize=7, pad=4)
                ax.spines[['top', 'right']].set_visible(False)
                if j == 0:
                    ax.set_ylabel(label)
        for ax in axes[-1]:
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels(groups, fontsize=4.2)
            ax.set_xlim(-0.6, len(groups) - 0.4)
            ax.set_xlabel('Age group')
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=6,
                   markerscale=1.5)
        fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=0.8)
    return fig


QC_JOB = {'cpus': 4, 'mem': '24G', 'time': '01:00:00'}    # QC (SUITPy needs about 20G)


def tpl2tpl_edge(mov, fix, out_dir, bcp_dir=None, mni_dir=None, qc_figure=True, register=True):
    """tpl2tpl: registration of template `mov` to template `fix` (names as template_by_name), the same as a scan:
    register_to_template with the skull-stripped mov T1 as moving image (antsRegistrationSyN.sh with SYN_ARGS, T1 only,
    fix mask; to MNI the whole-head MNI T1 as fixed image), then registration_qc as in direct_norm_qc (T1 r; Dice, HD95, log10(HD95) of the mov brain mask and
    of the cerebellum; figure), but the Jacobian of the whole transform (0GenericAffine + 1Warp, full_jacobian; as
    avgsubj_edge, whose average field has the affine in it). The cerebellums are the template cerebellums that are the
    reference of the direct QC (BCP-<m>M-T1_cerebellum_suitpy_dseg, MNI cerebellum_mask), so no SUITPy run;
    'needs_visual_check' as in direct_norm_qc: cerebellum Dice below CEREB_DICE_MIN. register=False: the
    registration of the json is kept, only the QC again (e.g. after a change of the QC). Saved in out_dir:
    <mov>_tpl2tpl_to-<fix>_{0GenericAffine.mat, 1Warp.nii.gz, 1InverseWarp.nii.gz, Warped.nii.gz}, _qc.png and
    <mov>_tpl2tpl_to-<fix>.json (registration, QC, software), whose content it returns."""
    m, f = template_by_name(mov, bcp_dir, mni_dir), template_by_name(fix, bcp_dir, mni_dir)
    if register:
        reg = register_to_template(m['t1'], f['name'], f['t1'], f['mask'], out_dir, prefix=f'{mov}_tpl2tpl',
                                   tpl_head=f.get('head'))
    else:
        old = json.loads((Path(out_dir) / f'{mov}_tpl2tpl_to-{fix}.json').read_text())
        reg = {k: v for k, v in old.items() if k not in ('mov_mask', 'mov_cerebellum', 'tpl_cerebellum', 'qc',
                                                          'cerebellum_dice_min', 'needs_visual_check', 'software')}
    png = Path(out_dir) / f'{mov}_tpl2tpl_to-{fix}_qc.png' if qc_figure else None
    _section(f'QC of {mov} -> {fix}')
    qc = registration_qc(reg, m['mask'], m['cerebellum'], f['cerebellum'], png, f'{mov} -> {fix}', full_jacobian=True)
    res = {**reg, 'mov_mask': m['mask'], 'mov_cerebellum': m['cerebellum'], 'tpl_cerebellum': f['cerebellum'], 'qc': qc,
           'cerebellum_dice_min': CEREB_DICE_MIN, 'needs_visual_check': not qc['cerebellum_dice'] >= CEREB_DICE_MIN,
           'software': environment_info()}
    (Path(out_dir) / f'{mov}_tpl2tpl_to-{fix}.json').write_text(json.dumps(res, indent=2, default=str))
    return res


def submit_tpl2tpl(pairs, out_dir, setup='', register=True):
    """tpl2tpl_edge of each (mov, fix) of pairs as one Slurm job (NORM_JOB; job t2t_<mov>_<fix>), script and output in
    <out_dir>/log/<mov>_tpl2tpl_to-<fix>.sh / .out; register=False: the QC alone (tpl2tpl_edge). Returns one dict per
    pair: mov, fix, script, log, job_id."""
    out_dir = Path(out_dir)
    jobs = []
    for mov, fix in pairs:
        code = (f'import sys; sys.path.insert(0, {str(HERE)!r}); import neonorm, neonorm_eval; neonorm.SHOW_TOOL_OUTPUT = True; '
                f'neonorm_eval.tpl2tpl_edge({mov!r}, {fix!r}, {str(out_dir)!r}, register={register!r})')
        sh = _job_script(f't2t_{mov}_{fix}', f'{mov}_tpl2tpl_to-{fix}', out_dir / 'log', [['python', '-c', code]], setup,
                         **NORM_JOB)
        jobs.append({'mov': mov, 'fix': fix, 'script': str(sh),
                     'log': str(out_dir / 'log' / f'{mov}_tpl2tpl_to-{fix}.out'), 'job_id': _sbatch(sh)})
    return jobs


TEMPLATE_SUITPY_RUNS = 5  # SUITPy runs per BCP template (bcp_template_cerebellum); the medoid run is its cerebellum


TEMPLATE_CEREB_JOB = {'cpus': 4, 'mem': '24G', 'time': '06:00:00'}  # Slurm resources of one template (TEMPLATE_SUITPY_RUNS runs)


def template_cerebellum_figure(t1, new, old, out_png, text, old_label='earlier template cerebellum'):
    """T1 of a template (or of a scan, brain_to_cerebellum) through the centre of the new cerebellum (three planes): new
    cerebellum filled, the other cerebellum `old` (if any; earlier template cerebellum) dashed."""
    import matplotlib
    if 'inline' not in matplotlib.get_backend():  # in a notebook keep its inline figures (Agg there stops plt.show)
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    img = np.squeeze(np.asanyarray(nib.load(t1).dataobj)).astype(float)
    c = np.round(np.mean(np.nonzero(new), axis=1)).astype(int)
    vmax = np.percentile(img[img > 0], 99)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    for axis, ax in enumerate(axes):
        sl = lambda v: np.take(v, c[axis], axis=axis).T
        ax.imshow(sl(img), cmap='gray', vmin=0, vmax=vmax, origin='lower')
        ax.contourf(sl(new).astype(float), levels=[0.5, 1.5], colors=['#1baf7a'], alpha=0.35)
        if old is not None:
            ax.contour(sl(old).astype(float), levels=[0.5], colors='#e4572e', linestyles='--', linewidths=1.2)
        ax.axis('off')
    handles = [plt.Line2D([], [], color='#1baf7a', lw=6, alpha=0.4, label='SUITPy cerebellum (medoid run)')]
    if old is not None:
        handles.append(plt.Line2D([], [], color='#e4572e', ls='--', lw=2, label=old_label))
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, fontsize=9)
    fig.suptitle(text, fontsize=9, ha='left', x=0.02)
    fig.tight_layout(rect=(0, 0.06, 1, 0.9))
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return str(out_png)


def bcp_template_cerebellum(name, runs=TEMPLATE_SUITPY_RUNS, bcp_dir=None, qc_figure=True):
    """SUITPy cerebellum of a BCP template (name as template_by_name, e.g. 'BCP03M') from the template T1 with its T2
    and template mask (with the T1 alone, SUITPy cuts off the inferior cerebellar hemispheres of the 03-15M templates).
    SUITPy is not deterministic, so it runs `runs` times. The cerebellum is the medoid run: the highest mean Dice with
    the other runs (a real SUITPy output, no voting). 'needs_visual_check': fewer than half of the runs found a
    cerebellum, or the medoid's mean Dice with the other runs is below DICE_MIN (the run agreement of the skull strip
    QC).
    Saved in <template folder>/cerebellum_suitpy/: every run, <base>-T1_cerebellum_suitpy_from-<input>_run<i>_dseg.nii.gz
    (existing run files are used again), <base>-T1_cerebellum_suitpy.json (runs, input used, Dice between the runs,
    medoid, Dice and HD95 with the earlier template cerebellum -T1_cerebellum_dseg.nii.gz, NaN if it is no longer
    there) and, with qc_figure, <base>-T1_cerebellum_suitpy_qc.png; the medoid as <base>-T1_cerebellum_suitpy_dseg.nii.gz
    next to the template. Returns the json content."""
    tpl = template_by_name(name, bcp_dir)
    base = Path(tpl['t1'][:-len('-T1.nii.gz')])
    run_dir = base.parent / 'cerebellum_suitpy'
    run_dir.mkdir(exist_ok=True)
    stem = f'{base.name}-T1_cerebellum_suitpy'
    need = (runs + 1) // 2
    res = {'template': name, 't1': tpl['t1'], 'runs_per_input': runs, 'software': environment_info(), 'runs': []}
    tag, found = 'T1wT2wbrain', []
    for i in range(1, runs + 1):
        f = run_dir / f'{stem}_from-{tag}_run{i}_dseg.nii.gz'
        _section(f'{name}: SUITPy from {tag}, run {i}')
        ok = f.exists() or suitpy_cerebellum(tpl['t1'], f, t2=f'{base}-T2.nii.gz', brain_mask=tpl['mask']) is not None
        res['runs'].append({'input': tag, 'run': i, 'dseg': str(f) if ok else None})
        found += [f] if ok else []
    masks = [_load_bool(f) for f in found]
    dice = np.array([[_dice(a, b) for b in masks] for a in masks])
    mean = [(dice[i].sum() - 1) / (len(masks) - 1) if len(masks) > 1 else np.nan for i in range(len(masks))]
    k = int(np.nanargmax(mean)) if len(masks) > 1 else 0
    res.update(input_used=tag, n_found=len(found), runs_dice=dice.round(4).tolist(),
               medoid=str(found[k]) if found else None, medoid_mean_dice=float(mean[k]) if found else np.nan)
    res['needs_visual_check'] = len(found) < need or not res['medoid_mean_dice'] >= DICE_MIN
    if found:
        res['cerebellum'] = f'{base}-T1_cerebellum_suitpy_dseg.nii.gz'
        shutil.copy(found[k], res['cerebellum'])
        earlier = Path(f'{base}-T1_cerebellum_dseg.nii.gz')  # one SUITPy run, before bcp_template_cerebellum
        old = _load_bool(earlier) if earlier.exists() else None
        res['earlier_cerebellum'] = str(earlier) if old is not None else None
        res['dice_with_earlier'] = float(_dice(masks[k], old)) if old is not None else np.nan
        res['hd95_with_earlier'] = (_hd95(masks[k], old, nib.load(tpl['t1']).header.get_zooms()[:3])
                                    if old is not None else np.nan)
        if qc_figure:
            text = (f'{name} | SUITPy from {tag}: {len(found)}/{runs} runs found a cerebellum | medoid run '
                    f'{Path(found[k]).name.split("_run")[1][0]}, mean Dice with the other runs '
                    f'{res["medoid_mean_dice"]:.3f} | Dice with the earlier cerebellum {res["dice_with_earlier"]:.3f}')
            res['qc_figure'] = template_cerebellum_figure(tpl['t1'], masks[k], old, run_dir / f'{stem}_qc.png', text)
    (run_dir / f'{stem}.json').write_text(json.dumps(res, indent=2, default=str))
    return res


def submit_bcp_template_cerebellum(names, setup='', runs=TEMPLATE_SUITPY_RUNS):
    """bcp_template_cerebellum of each template of names as one Slurm job (TEMPLATE_CEREB_JOB; job tcb_<name>), script
    and output in <template folder>/cerebellum_suitpy/log/<base>-T1_cerebellum_suitpy.sh / .out. Returns one dict per
    template: template, script, log, job_id."""
    jobs = []
    for name in names:
        base = Path(template_by_name(name)['t1'][:-len('-T1.nii.gz')])
        log_dir = base.parent / 'cerebellum_suitpy' / 'log'
        stem = f'{base.name}-T1_cerebellum_suitpy'
        code = (f'import sys; sys.path.insert(0, {str(HERE)!r}); import neonorm, neonorm_eval; neonorm.SHOW_TOOL_OUTPUT = True; '
                f'neonorm_eval.bcp_template_cerebellum({name!r}, runs={runs})')
        sh = _job_script(f'tcb_{name}', stem, log_dir, [['python', '-c', code]], setup, **TEMPLATE_CEREB_JOB)
        jobs.append({'template': name, 'script': str(sh), 'log': str(log_dir / f'{stem}.out'), 'job_id': _sbatch(sh)})
    return jobs


AVGSUBJ_JOB = {'cpus': 4, 'mem': '16G', 'time': '08:00:00'}  # Slurm resources of one avgsubj edge (16 scans: 3 min)


def avgsubj_edge(a, b, scans, out_dir, bcp_dir=None, mni_dir=None, qc_figure=True):
    """avgsubj: the average over `visits` of template a -> scan -> template b (avgsubj_scan_transforms), as one
    displacement field on the grid of b: per scan the composite field (antsApplyTransforms -o [field,1]), then the
    voxelwise mean of the fields. scans: one dict per scan with 'normalize_json' (other keys, e.g. dataset,
    participant_id, child, are kept in the json). QC of template a moved with the average to b: registration_qc as in
    tpl2tpl_edge (T1 r; Dice, HD95 of the brain mask and of the template cerebellums; figure; 'needs_visual_check':
    cerebellum Dice below CEREB_DICE_MIN); the Jacobian is that of the whole average field (with the affine part, so
    also the growth from a to b), as tpl2tpl (full_jacobian).
    Saved in out_dir: <a>_avgsubj_to-<b>_Warp.nii.gz (the average: moves an image of a to b, antsApplyTransforms -t
    <field>), _sum.nii.gz (sum of the fields; the average without one child is (sum - fields of its scans) /
    (n - its scans), the fields made again with avgsubj_scan_transforms), _Warped.nii.gz (T1 of a in b), _qc.png and
    <a>_avgsubj_to-<b>.json (scans, QC, software), whose content it returns."""
    if not scans:
        raise ValueError(f'{a} -> {b}: no scans')
    if n_threads():
        os.environ.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', str(n_threads()))  # ANTs threads
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fa, fb = template_by_name(a, bcp_dir, mni_dir), template_by_name(b, bcp_dir, mni_dir)
    stem = out_dir / f'{a}_avgsubj_to-{b}'
    total = None
    with tempfile.TemporaryDirectory() as tmp:
        field = os.path.join(tmp, 'field.nii')
        for i, v in enumerate(scans, 1):
            _section(f'{a} -> {b}: scan {i}/{len(scans)}, {Path(v["normalize_json"]).parent.name}')
            img, d = _avgsubj_scan_field(v['normalize_json'], a, b, fb['t1'], field)
            total = d if total is None else total + d
            affine, header = img.affine, img.header.copy()
    header.set_data_dtype(np.float32)
    save = lambda data, f: nib.save(nib.Nifti1Image(data.astype(np.float32), affine, header), f) or str(f)
    res = {'way': 'avgsubj', 'mov': a, 'fix': b, 'n_visits': len(scans), 'visits': scans, 'settings': SETTINGS,
           'average': save(total / len(scans), f'{stem}_Warp.nii.gz'), 'sum': save(total, f'{stem}_sum.nii.gz'),
           'warped': f'{stem}_Warped.nii.gz', 'mov_t1': fa['t1'], 'mov_mask': fa['mask'], 'mov_cerebellum': fa['cerebellum'],
           'tpl_t1': fb['t1'], 'tpl_mask': fb['mask'], 'tpl_cerebellum': fb['cerebellum']}
    _section(f'{a} -> {b}: template {a} moved with the average')
    run_ants('antsApplyTransforms', '-d', 3, '-i', fa['t1'], '-r', fb['t1'], '-o', res['warped'], '-t', res['average'])
    reg = {'t1_brain': fa['t1'], 'tpl_t1': fb['t1'], 'tpl_mask': fb['mask'], 'warp': res['average'],
           'transforms': [res['average']], 'warped': res['warped']}
    png = f'{stem}_qc.png' if qc_figure else None
    _section(f'QC of {a} -> {b}')
    qc = registration_qc(reg, fa['mask'], fa['cerebellum'], fb['cerebellum'], png, f'{a} -> {b} (avgsubj, {len(scans)} visits)',
                         full_jacobian=True)
    res.update(qc=qc, cerebellum_dice_min=CEREB_DICE_MIN, needs_visual_check=not qc['cerebellum_dice'] >= CEREB_DICE_MIN,
               software=environment_info())
    Path(f'{stem}.json').write_text(json.dumps(res, indent=2, default=str))
    return res


def submit_avgsubj(edges, out_dir, setup=''):
    """avgsubj_edge of each edge as one Slurm job (AVGSUBJ_JOB; job avg_<a>_<b>). edges: {(a, b): scans} (scans as
    in avgsubj_edge), written to <out_dir>/log/<a>_avgsubj_to-<b>_scans.json, which the job reads; script and output
    <out_dir>/log/<a>_avgsubj_to-<b>.sh / .out. Returns one dict per edge: mov, fix, n_scans, script, log, job_id."""
    out_dir = Path(out_dir)
    log_dir = out_dir / 'log'
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for (a, b), scans in edges.items():
        name = f'{a}_avgsubj_to-{b}'
        scans_file = log_dir / f'{name}_scans.json'
        scans_file.write_text(json.dumps(scans, indent=2, default=str))
        code = (f'import sys, json; sys.path.insert(0, {str(HERE)!r}); import neonorm, neonorm_eval; neonorm.SHOW_TOOL_OUTPUT = True; '
                f'neonorm_eval.avgsubj_edge({a!r}, {b!r}, json.load(open({str(scans_file)!r})), {str(out_dir)!r})')
        sh = _job_script(f'avg_{a}_{b}', name, log_dir, [['python', '-c', code]], setup, **AVGSUBJ_JOB)
        jobs.append({'mov': a, 'fix': b, 'n_visits': len(scans), 'script': str(sh), 'log': str(log_dir / f'{name}.out'),
                     'job_id': _sbatch(sh)})
    return jobs


# ---------------------------------------------------------------------------
# Evaluation (notebook 5): the reference cerebellum of each scan (brain input; whole-head input: skull_strip.py)
# ---------------------------------------------------------------------------


BRAIN_SUITPY_RUNS = 2  # SUITPy runs per scan (brain_to_cerebellum); one more if they differ (Dice < DICE_MIN)


HEAD_DICE_MIN = 0.80   # brain_to_cerebellum: below this best Dice with the whole-head SUITPy of notebook 2 -> visual check


BRAIN_CEREB_JOB = {'cpus': 4, 'mem': '24G', 'time': '02:00:00'}  # Slurm resources of one scan (T2 N4, 2-3 SUITPy runs)


def brain_to_cerebellum(normalize_json, t2=None, head_cerebellums=(), qc_figure=True, rotate=None):
    """Reference cerebellum of one scan for the evaluation: one file for every way to MNI (scan_to_mni), chosen
    without any registration. (The cerebellum of the direct QC, <prefix>_direct_normalize_qc.json, is the SUITPy run
    with the higher Dice with the registered template, so it favours the direct registration.)
    As the BCP template cerebellums (bcp_template_cerebellum): SUITPy on the skull-stripped, bias-corrected T1 (t1_brain
    of normalize_json) with the T2 and the brain mask. t2: the rigid T2 on the T1 grid (<prefix>_T2w_reorient_rigid2T1.nii.gz,
    whole head); its bias-corrected, skull-stripped image <prefix>_T2w_brain_n4.nii.gz of step 1c (preprocess with the
    T2) is used, and a missing one is an error (no T2 N4 is made here, so that every T2 N4 comes from step 1, with its
    record); None: the T1 alone (with the brain mask). SUITPy is not deterministic: BRAIN_SUITPY_RUNS
    runs, one more if fewer than two found a cerebellum or they differ (Dice < DICE_MIN); the cerebellum is the medoid
    run (highest mean Dice with the other runs; of runs that agree, the first).
    rotate (a template name of normalize_json, e.g. 'BCP04M'; for a head that lies strongly rotated, where SUITPy
    misplaces the cerebellum): T1, T2 and brain mask are first moved by the rotation start of that registration (its
    init, rotation_search_init: rigid only, no registration to the template) onto the template grid, SUITPy runs there,
    and each run is moved back onto the T1 grid (inverse of init, nearest neighbour), so the result is in the space of
    the scan as without rotate; input names then end with -rot<template>.
    Check without registration: Dice with the whole-head SUITPy cerebellums of notebook 2 (head_cerebellums, e.g.
    skullstrip/<prefix>_cerebellum_suitpy_from-T1wReorientHead_dseg.nii.gz; missing files are skipped; the best Dice
    counts). 'needs_visual_check' (cerebellum_needs_check): fewer than two runs found a cerebellum, the medoid's mean Dice
    with the other runs is below DICE_MIN, or, if a whole-head cerebellum of head_cerebellums exists, its best Dice with
    them is below HEAD_DICE_MIN (a new scan has none: then the runs only). For information also the Dice with the
    cerebellum of the direct QC.
    Saved (brain_cerebellum_files) in <scan folder>/cerebellum_suitpy/: every run,
    <prefix>_cerebellum_suitpy_from-<input>_run<i>_dseg.nii.gz (existing run files are used again),
    <prefix>_cerebellum_suitpy_from-brain-N4.json and, with qc_figure, <prefix>_cerebellum_suitpy_from-brain-N4_qc.png (medoid
    filled, the best whole-head cerebellum dashed); the medoid as <prefix>_cerebellum_suitpy_from-brain-N4_dseg.nii.gz in
    the scan folder. The same SUITPy call (suitpy_cerebellum) as the whole-head references of the skull strip QC
    (skull_strip.head_to_cerebellum, <prefix>_cerebellum_suitpy_from-T1wReorientHead*_dseg.nii.gz in skullstrip/:
    reoriented T1 (+ T2), no brain mask, one run per input); only the input and the number of runs differ.
    Returns the json content."""
    nj = Path(normalize_json)
    norm = json.loads(nj.read_text())
    prefix, out_dir = norm['inputs']['prefix'], nj.parent
    t1_brain, brain_mask = norm['head2brain']['t1_brain'], str(norm['inputs']['brain_mask'])
    files = brain_cerebellum_files(out_dir, prefix)
    run_dir = files['runs']
    run_dir.mkdir(exist_ok=True)
    stem = f'{prefix}_cerebellum_suitpy'
    t2_brain = None
    if t2 is not None:
        t2_brain = out_dir / f'{prefix}_T2w_brain_n4.nii.gz'
        if not t2_brain.exists():
            raise FileNotFoundError(f'{prefix}: {t2_brain.name} missing: run step 1 (neonorm.preprocess) with the T2, '
                                    'or give t2=None (T1 only)')
    tag = 'T1wT2wbrain' if t2_brain else 'T1wbrain'
    rot_tmp = tempfile.TemporaryDirectory()
    rot = None
    if rotate:
        reg = norm['normalize'][rotate]
        if not reg.get('init'):
            raise ValueError(f'{prefix}: the registration to {rotate} has no rotation start (init)')
        rot = {'template': rotate, 'init': reg['init'], 'grid': reg['tpl_t1']}
        for key, f, interp in (('t1', t1_brain, 'Linear'), ('t2', t2_brain, 'Linear'), ('mask', brain_mask, 'NearestNeighbor')):
            if f:
                rot[key] = os.path.join(rot_tmp.name, f'{key}.nii.gz')
                _section(f'{prefix}: {key} rotated by the start transform of {rotate}')
                run_ants('antsApplyTransforms', '-d', 3, '-i', str(f), '-r', reg['tpl_t1'], '-o', rot[key], '-n', interp,
                         '-t', reg['init'])
        tag += f'-rot{rotate}'
    res = {'prefix': prefix, 'normalize_json': str(nj), 't1_brain': t1_brain, 't2_brain': str(t2_brain) if t2_brain else None,
           'brain_mask': brain_mask, 'input': tag, 'rotate': {k: v for k, v in rot.items() if k in ('template', 'init', 'grid')}
           if rot else None, 'software': environment_info(), 'runs': []}
    found, masks = [], []

    def suitpy_run(i):
        f = run_dir / f'{stem}_from-{tag}_run{i}_dseg.nii.gz'
        _section(f'{prefix}: SUITPy from {tag}, run {i}')
        if f.exists():
            ok = True
        elif rot:  # SUITPy on the rotated images, the result moved back onto the T1 grid
            rotated = os.path.join(rot_tmp.name, f'run{i}_dseg.nii.gz')
            ok = suitpy_cerebellum(rot['t1'], rotated, t2=rot.get('t2'), brain_mask=rot['mask']) is not None
            if ok:
                run_ants('antsApplyTransforms', '-d', 3, '-i', rotated, '-r', t1_brain, '-o', str(f), '-n', 'NearestNeighbor',
                         '-u', 'uchar', '-t', f"[{rot['init']},1]")
        else:
            ok = suitpy_cerebellum(t1_brain, f, t2=t2_brain, brain_mask=brain_mask) is not None
        res['runs'].append({'run': i, 'dseg': str(f) if ok else None})
        if ok:
            found.append(f)
            masks.append(_load_bool(f))

    for i in range(1, BRAIN_SUITPY_RUNS + 1):
        suitpy_run(i)
    if len(masks) < 2 or min(_dice(a, b) for j, a in enumerate(masks) for b in masks[j + 1:]) < DICE_MIN:
        suitpy_run(BRAIN_SUITPY_RUNS + 1)
    rot_tmp.cleanup()
    dice = np.array([[_dice(a, b) for b in masks] for a in masks])
    mean = [(dice[i].sum() - 1) / (len(masks) - 1) if len(masks) > 1 else np.nan for i in range(len(masks))]
    k = int(np.nanargmax(mean)) if len(masks) > 1 else 0
    res.update(n_runs=len(res['runs']), n_found=len(found), runs_dice=dice.round(4).tolist(),
               medoid=str(found[k]) if found else None, medoid_mean_dice=float(mean[k]) if found else np.nan,
               head_dice={}, head_best=None, head_dice_best=np.nan, dice_with_direct_qc=np.nan, cerebellum=None)
    if found:
        res['cerebellum'] = str(files['dseg'])
        shutil.copy(found[k], res['cerebellum'])
        heads = {str(f): _load_bool(f) for f in head_cerebellums if Path(f).exists()}
        res['head_dice'] = {f: float(_dice(masks[k], h)) for f, h in heads.items() if h.shape == masks[k].shape}
        if res['head_dice']:
            res['head_best'] = max(res['head_dice'], key=res['head_dice'].get)
            res['head_dice_best'] = res['head_dice'][res['head_best']]
        qc_json = nj.with_name(nj.name.replace('_direct_normalize.json', '_direct_normalize_qc.json'))
        direct = json.loads(qc_json.read_text()).get('t1_cerebellum') if qc_json.exists() else None
        if direct and Path(direct).exists():
            res['dice_with_direct_qc'] = float(_dice(masks[k], _load_bool(direct)))
    res['needs_visual_check'] = cerebellum_needs_check(res)
    if qc_figure and found:
        text = (f'{prefix} | SUITPy from {tag}: {len(found)}/{len(res["runs"])} runs found a cerebellum | medoid run '
                f'{found[k].name.split("_run")[1][0]}, mean Dice with the other runs {res["medoid_mean_dice"]:.3f} | '
                + (f'best Dice with the whole-head SUITPy {res["head_dice_best"]:.3f}' if res['head_dice']
                   else 'no whole-head SUITPy to compare'))
        res['qc_figure'] = template_cerebellum_figure(t1_brain, masks[k], heads.get(res['head_best']),
                                                      files['qc'], text,
                                                      old_label='whole-head SUITPy of notebook 2 (best Dice)')
    files['json'].write_text(json.dumps(res, indent=2, default=str))
    return res


def cerebellum_needs_check(res):
    """'needs_visual_check' of a brain_to_cerebellum result (res: its dict or json): fewer than two SUITPy runs found a
    cerebellum, the medoid's mean Dice with the other runs below DICE_MIN, or, only if it was compared with whole-head
    SUITPy cerebellums of notebook 2 (head_dice not empty), its best Dice with them below HEAD_DICE_MIN."""
    num = lambda k: np.nan if res.get(k) is None else float(res[k])
    return bool((res.get('n_found') or 0) < 2 or not num('medoid_mean_dice') >= DICE_MIN
                or (bool(res.get('head_dice')) and not num('head_dice_best') >= HEAD_DICE_MIN))


def submit_brain_to_cerebellum(scans, run_dir, setup='', max_running=50):
    """brain_to_cerebellum of many scans as one Slurm job array (BRAIN_CEREB_JOB; array bcereb), one task per scan (as
    submit_scans_to_mni). scans: one dict per scan with normalize_json, t2 (or None), head_cerebellums and
    optionally rotate (brain_to_cerebellum); per scan
    the job script and output <scan folder>/log/<prefix>_cerebellum_suitpy_from-brain-N4.sh / .out. run_dir: the task list
    bcereb_tasks.tsv (line i = task i), the array script and the Slurm output per task. Returns {'job_id', 'run_dir',
    'visits': the dicts with task, script, log}."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, v in enumerate(scans, 1):
        nj = Path(v['normalize_json'])
        prefix = json.loads(nj.read_text())['inputs']['prefix']
        t2 = str(v['t2']) if v.get('t2') else None
        code = (f'import sys; sys.path.insert(0, {str(HERE)!r}); import neonorm, neonorm_eval; neonorm.SHOW_TOOL_OUTPUT = True; '
                f'neonorm_eval.brain_to_cerebellum({str(nj)!r}, {t2!r}, {[str(f) for f in v.get("head_cerebellums", [])]!r}, '
                f'rotate={v.get("rotate")!r})')
        sh = _job_script(f'bcereb_{prefix}', f'{prefix}_cerebellum_suitpy_from-brain-N4', nj.parent / 'log',
                         [['python', '-c', code]], setup, **BRAIN_CEREB_JOB)
        rows.append({**v, 'task': i, 'script': str(sh),
                     'log': str(nj.parent / 'log' / f'{prefix}_cerebellum_suitpy_from-brain-N4.out')})
    tasks = run_dir / 'bcereb_tasks.tsv'
    tasks.write_text(''.join(f"{r['script']}\t{r['log']}\n" for r in rows))
    sh = run_dir / 'bcereb_array.sh'
    sh.write_text('\n'.join([
        '#!/bin/bash', '#SBATCH --job-name=bcereb', f'#SBATCH --array=1-{len(rows)}%{max_running}',
        f'#SBATCH --cpus-per-task={BRAIN_CEREB_JOB["cpus"]}', f'#SBATCH --mem={BRAIN_CEREB_JOB["mem"]}',
        f'#SBATCH --time={BRAIN_CEREB_JOB["time"]}', f'#SBATCH --output={run_dir}/bcereb_%A_%a.out',
        f'IFS=$\'\\t\' read -r script out < <(sed -n "${{SLURM_ARRAY_TASK_ID}}p" {shlex.quote(str(tasks))})',
        'bash "$script" > "$out" 2>&1']) + '\n')
    return {'job_id': _sbatch(sh), 'run_dir': str(run_dir), 'visits': rows}


def logjd_fold_table(files, out_tsv, mni_dir=None):
    """logjd_fold_pct of mni_metrics for logJD maps at MNI (`files`, e.g. the _logjd.nii.gz of scan_to_mni written
    before mni_metrics had it): out_tsv, one row per file (file_logjd, logjd_fold_pct). Returns out_tsv."""
    tm = np.squeeze(np.asanyarray(nib.load(mni_template(mni_dir)['mask']).dataobj)) > 0
    rows = []
    for f in files:
        jd = np.squeeze(np.asarray(nib.load(f).dataobj, dtype=np.float32))[tm]
        rows.append({'file_logjd': f, 'logjd_fold_pct': float(100 * (jd[np.isfinite(jd)] <= FOLD_LOGJD).mean())})
    pd.DataFrame(rows).to_csv(out_tsv, sep='\t', index=False)
    return str(out_tsv)


def adult_mni_metrics(adults, out_tsv, mni_dir=None):
    """mni_metrics of adults registered directly to MNI elsewhere (the adult reference of the evaluation, e.g. HCP
    S1200, as the earlier evaluation): per adult (dict with participant_id; t1: its T1 at MNI; brain_mask and cerebellum
    on its own grid; transforms: its ANTs transforms to MNI, warp first) the transforms composed into one field on the
    MNI grid, the brain mask and cerebellum moved with it (nearest neighbour) and its log Jacobian, as scan_to_mni. Only
    the values are kept: out_tsv, one row per adult (participant_id + mni_metrics), written after every adult; with
    'cerebellum_mni' in the dict, also the cerebellum at MNI there (uint8). Returns out_tsv."""
    mni = mni_template(mni_dir)
    rows = []
    for a in adults:
        with tempfile.TemporaryDirectory() as tmp:
            field = os.path.join(tmp, 'field.nii')
            files = {'t1': a['t1'], **{k: os.path.join(tmp, f'{k}.nii') for k in ('brain_mask', 'cerebellum', 'logjd')}}
            run_ants('antsApplyTransforms', '-d', 3, '-r', mni['t1'], '-o', f'[{field},1]',
                     *[x for t in a['transforms'] for x in ('-t', t)])
            for k in ('brain_mask', 'cerebellum'):
                run_ants('antsApplyTransforms', '-d', 3, '-i', a[k], '-r', mni['t1'], '-o', files[k], '-n',
                         'NearestNeighbor', '-u', 'uchar', '-t', field)
            run_ants('CreateJacobianDeterminantImage', 3, field, files['logjd'], *JACOBIAN_ARGS)
            rows.append({'participant_id': a['participant_id'], **mni_metrics(files, mni_dir)})
            if a.get('cerebellum_mni'):
                cer = nib.load(files['cerebellum'])
                nib.save(nib.Nifti1Image(np.asanyarray(cer.dataobj).astype(np.uint8), cer.affine),
                         a['cerebellum_mni'])
        pd.DataFrame(rows).to_csv(out_tsv, sep='\t', index=False)
    return str(out_tsv)


FOLD_JOB = {'cpus': 1, 'mem': '8G', 'time': '04:00:00'}   # Slurm resources of logjd_fold_table (a few thousand maps)


ADULT_JOB = {'cpus': 2, 'mem': '16G', 'time': '04:00:00'}  # Slurm resources of one chunk of adult_mni_metrics (~1 min per adult)


def _submit_python(job, name, log_dir, func, kwargs, resources, setup=''):
    """neonorm.<func>(**kwargs) as one Slurm job: kwargs in <log_dir>/<name>.json, script and output
    <log_dir>/<name>.sh / .out. Returns the job id."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    args = log_dir / f'{name}.json'
    args.write_text(json.dumps(kwargs, indent=1, default=str))
    code = (f'import sys, json; sys.path.insert(0, {str(HERE)!r}); import neonorm_eval; '
            f'neonorm_eval.{func}(**json.load(open({str(args)!r})))')
    return _sbatch(_job_script(job, name, log_dir, [['python', '-c', code]], setup, **resources))


def submit_logjd_fold_table(files, out_tsv, setup=''):
    """logjd_fold_table as one Slurm job (FOLD_JOB; job logjd_fold; log in <folder of out_tsv>/logs). Returns the job id."""
    out = Path(out_tsv)
    return _submit_python('logjd_fold', out.stem, out.parent / 'logs', 'logjd_fold_table',
                          {'files': [str(f) for f in files], 'out_tsv': str(out)}, FOLD_JOB, setup)


def submit_adult_mni_metrics(adults, out_dir, setup='', n_chunks=20):
    """adult_mni_metrics in n_chunks Slurm jobs (ADULT_JOB; jobs adult_<k>): <out_dir>/adult_mni_metrics_chunk<k>.tsv,
    logs in <out_dir>/logs. Returns one dict per chunk: chunk, n, tsv, job_id."""
    jobs = []
    for k in range(n_chunks):
        part = list(adults)[k::n_chunks]
        if part:
            tsv = Path(out_dir) / f'adult_mni_metrics_chunk{k:02d}.tsv'
            jobs.append({'chunk': k, 'n': len(part), 'tsv': str(tsv),
                         'job_id': _submit_python(f'adult_{k}', tsv.stem, Path(out_dir) / 'logs', 'adult_mni_metrics',
                                                  {'adults': part, 'out_tsv': str(tsv)}, ADULT_JOB, setup)})
    return jobs


ADULT_CEREB_JOB = {'cpus': 4, 'mem': '24G', 'time': '01:00:00'}  # Slurm resources of one adult (one SUITPy run)


ARRAY_MAX = 1000  # tasks per Slurm job array (MaxArraySize of the cluster: 1001, so task ids up to 1000)


def adult_brain_to_cerebellum(t1_brain, brain_mask, out_dseg):
    """Reference cerebellum of one adult of the adult reference (HCP S1200; notebook 5, 5.2.4), as the scans
    (brain_to_cerebellum): SUITPy on the skull-stripped T1 that was registered to MNI, with its brain mask
    (suitpy_cerebellum). t1_brain, brain_mask: T1_BrainExtractionBrain / T1_BrainExtractionMask of the adult's
    registration (antsBrainExtraction). T1 only, one SUITPy run (not several as brain_to_cerebellum). The HCP masks have
    no sform (sform_code 0, sform all zeros), which SUITPy reads as the affine: the mask is written again with its qform
    as sform and qform (a temporary file). Returns out_dseg, or None if SUITPy finds no cerebellum."""
    _section('SUITPy on the skull-stripped T1 with the brain mask')
    with tempfile.TemporaryDirectory() as tmp:
        m = nib.load(brain_mask)
        img = nib.Nifti1Image((np.asanyarray(m.dataobj) > 0).astype(np.uint8), m.affine)  # m.affine: the qform here
        img.set_sform(m.affine, code=1)
        img.set_qform(m.affine, code=1)
        mask = os.path.join(tmp, 'brain_mask.nii.gz')
        nib.save(img, mask)
        return suitpy_cerebellum(t1_brain, out_dseg, brain_mask=mask)


def submit_adult_brain_to_cerebellum(adults, run_dir, setup='', max_running=50):
    """adult_brain_to_cerebellum of many adults as one Slurm job array (ADULT_CEREB_JOB; array acereb), one task per
    adult. adults: one dict per adult with participant_id, t1_brain, brain_mask and cerebellum (the output). run_dir:
    the job script and output of each adult (scripts/<participant_id>.sh / .out); the task list and the array script of
    each array in part<k>/ (Slurm: at most ARRAY_MAX tasks per array, so more adults go into several arrays).
    Returns {'job_id' (the ids of the arrays, comma separated), 'run_dir', 'n'}."""
    run_dir = Path(run_dir)
    tasks = []
    for a in adults:
        code = (f'import sys; sys.path.insert(0, {str(HERE)!r}); import neonorm, neonorm_eval; neonorm.SHOW_TOOL_OUTPUT = True; '
                f'neonorm_eval.adult_brain_to_cerebellum({str(a["t1_brain"])!r}, {str(a["brain_mask"])!r}, '
                f'{str(a["cerebellum"])!r})')
        sh = _job_script(f'acereb_{a["participant_id"]}', str(a['participant_id']), run_dir / 'scripts',
                         [['python', '-c', code]], setup, **ADULT_CEREB_JOB)
        tasks.append((sh, run_dir / 'scripts' / f'{a["participant_id"]}.out'))
    ids = []
    for k in range(0, len(tasks), ARRAY_MAX):
        part = run_dir / f'part{k // ARRAY_MAX}'
        part.mkdir(parents=True, exist_ok=True)
        ids.append(_submit_array(tasks[k:k + ARRAY_MAX], part, 'acereb', ADULT_CEREB_JOB, max_running))
    return {'job_id': ','.join(ids), 'run_dir': str(run_dir), 'n': len(tasks)}


ROTATION_CHECK_JOB = {'cpus': 2, 'mem': '8G', 'time': '00:30:00'}  # Slurm resources of one rotation_check (antsAI)


def rotation_matrix(mat):
    """Rotation part of an ITK transform file (as rotation_start reads it), made orthonormal (polar decomposition)."""
    import ants
    tr = ants.read_transform(str(mat))
    m = np.column_stack([tr.apply_to_vector(list(e)) for e in np.eye(3)])
    u, _, vt = np.linalg.svd(m)
    return u @ vt


def rotation_angle(mat_a, mat_b):
    """Angle (degrees) between the rotations of two ITK transform files."""
    r = rotation_matrix(mat_a).T @ rotation_matrix(mat_b)
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


def rotation_check(t1_brain, tpl_t1, ref_init, out_json):
    """Check of the final pipeline (notebook 3, 3.4): would a rotation search against another template (tpl_t1, e.g.
    BCP05M, the oldest template of the final pipeline until 2026-11-30) give the same start as the one used (ref_init, e.g.
    <prefix>_direct_to-MNI152NLin2009cSym_init.mat, whose rotation is that of the search against the BCP template of
    the age)? rotation_search_init of t1_brain against tpl_t1 (in a temporary folder) and the angle between its
    rotation and that of ref_init. Only out_json is kept: inputs, angle_deg and the new rotation (3 x 3, so that a
    registration can be started from it without searching again). Returns out_json."""
    with tempfile.TemporaryDirectory() as tmp:
        mat = rotation_search_init(t1_brain, tpl_t1, os.path.join(tmp, 'init.mat'))
        res = {'t1_brain': str(t1_brain), 'tpl_t1': str(tpl_t1), 'ref_init': str(ref_init),
               'angle_deg': rotation_angle(mat, ref_init), 'rotation': rotation_matrix(mat).tolist()}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=1))
    return str(out_json)


def submit_rotation_check(scans, run_dir, setup='', max_running=50):
    """rotation_check of many scans as Slurm job arrays (ROTATION_CHECK_JOB; array rotchk; at most ARRAY_MAX tasks per
    array), one task per scan. scans: one dict per scan with name (unique, e.g. <dataset>_<participant_id>), t1_brain,
    tpl_t1, ref_init and out_json. run_dir: the job script and output of each scan (scripts/<name>.sh / .out); the task
    list and array script of each array in part<k>/. Returns {'job_id' (comma separated), 'run_dir', 'n'}."""
    run_dir = Path(run_dir)
    tasks = []
    for c in scans:
        code = (f'import sys; sys.path.insert(0, {str(HERE)!r}); import neonorm, neonorm_eval; neonorm.SHOW_TOOL_OUTPUT = True; '
                f'neonorm_eval.rotation_check({str(c["t1_brain"])!r}, {str(c["tpl_t1"])!r}, {str(c["ref_init"])!r}, '
                f'{str(c["out_json"])!r})')
        sh = _job_script(f'rotchk_{c["name"]}', str(c['name']), run_dir / 'scripts', [['python', '-c', code]], setup,
                         **ROTATION_CHECK_JOB)
        tasks.append((sh, run_dir / 'scripts' / f'{c["name"]}.out'))
    ids = []
    for k in range(0, len(tasks), ARRAY_MAX):
        part = run_dir / f'part{k // ARRAY_MAX}'
        part.mkdir(parents=True, exist_ok=True)
        ids.append(_submit_array(tasks[k:k + ARRAY_MAX], part, 'rotchk', ROTATION_CHECK_JOB, max_running))
    return {'job_id': ','.join(ids), 'run_dir': str(run_dir), 'n': len(tasks)}


WAY_COLORS = {'direct': 'gray', 'tpl2tpl': '#1B2A7B', 'avgsubj': '#8B1A1A', 'avgsubjl1o': '#CD5C5C'}  # earlier notebooks


def way_colors(ways):
    """WAY_COLORS for the ways of one figure: avgsubjl1o in the colour of avgsubj, unless avgsubj is in the figure too."""
    return {**WAY_COLORS, **({} if 'avgsubj' in ways else {'avgsubjl1o': WAY_COLORS['avgsubj']})}


EVAL_METRICS = {  # mni_metrics value -> panel title (what the metric means), y label (the metric), sign (1: higher is
    # better, -1: lower is better, 0: neither), y limits
    'brain_dice': ('Brain overlap', 'Dice', 1, None),
    'brain_log10_hd95': ('Brain boundary error', 'HD95 (mm, log scale)', -1, None),
    'cerebellum_dice': ('Cerebellum overlap', 'Dice', 1, None),
    'cerebellum_log10_hd95': ('Cerebellum boundary error', 'HD95 (mm, log scale)', -1, None),
    't1_corr': ('Overall structural alignment', 'T1 r with MNI', 1, (0, 1)),
    'logjd_mean': ('Volume change to MNI', 'mean logJD', 0, None),
    'logjd_fold_pct': ('Folding', 'folded voxels (%)', -1, None),
}


OLDER_AGE_EDGES = (96, 132, 168, 216)  # months: age groups of the datasets other than BCP (HCPD: 8-11, 11-14, 14-18 y)


def eval_groups(dataset, age_months):
    """Age group of each scan for plot_by_month: BCP the month of its nearest BCP template (as bcp_template; the start
    of its indirect path), e.g. '3M'; other datasets '<dataset> 8-11y' (OLDER_AGE_EDGES). Returns the labels and the
    groups in plotting order (BCP months, then the other datasets)."""
    e = OLDER_AGE_EDGES
    labels = []
    for d, a in zip(dataset, age_months):
        if d == 'BCP':
            labels.append(f'{min(BCP_MONTHS, key=lambda m: (abs(m - a), -m))}M')
        else:
            i = int(np.searchsorted(e, a, side='right')) - 1
            labels.append(f'{d} {e[i] // 12}-{e[i + 1] // 12}y' if 0 <= i < len(e) - 1 else f'{d} other')
    others = sorted({(d, l) for d, l in zip(dataset, labels) if d != 'BCP'},
                    key=lambda dl: (dl[0], dl[1].endswith('other'), int(dl[1].split()[-1].split('-')[0])
                                    if not dl[1].endswith('other') else 0))
    order = [f'{m}M' for m in BCP_MONTHS if f'{m}M' in labels] + [l for _, l in others]
    return labels, order


def eval_group_x(dataset, age_months):
    """eval_groups and the position of each scan at its real age on their axis (group k at k): BCP linear between the
    template months (e.g. 2.4 months between 2M and 3M, half a step outside the first and last month), other datasets
    linear within the years of their group. Returns the labels, the groups in plotting order and the positions."""
    labels, order = eval_groups(dataset, age_months)
    labels, ds, a = np.asarray(labels), np.asarray(dataset), np.asarray(age_months, float)
    x_of = {g: i for i, g in enumerate(order)}
    x = np.array([x_of[g] for g in labels], float)
    b = ds == 'BCP'
    bcp = [g for g in order if g in set(labels[b])]
    if bcp:
        mo, po = np.array([int(g[:-1]) for g in bcp], float), np.array([x_of[g] for g in bcp], float)
        xb = np.interp(a[b], mo, po)
        if len(mo) > 1:
            xb = np.where(a[b] < mo[0], po[0] - np.minimum(0.5, (mo[0] - a[b]) / (mo[1] - mo[0])), xb)
            xb = np.where(a[b] > mo[-1], po[-1] + np.minimum(0.5, (a[b] - mo[-1]) / (mo[-1] - mo[-2])), xb)
        x[b] = xb
    for g in order:
        if g not in bcp and not g.endswith('other'):
            lo, hi = (int(v) * 12 for v in g.split()[-1][:-1].split('-'))
            sel = (labels == g) & ~b
            x[sel] = x_of[g] - 0.5 + (a[sel] - lo) / (hi - lo)
    return list(labels), order, x


def plot_by_month(df, metrics=tuple(EVAL_METRICS), ways=('direct', 'tpl2tpl', 'avgsubj'), adult_ref=None,
                  significance=True, alpha=0.05, adult_label='adult reference', points=False, title=None, out_png=None,
                  colors=None):
    """Values at MNI per age group (eval_groups), as the figures of the earlier evaluation
    (2.2nd_postnatal_step_in.ipynb, plot_metrics_grid): one panel per metric, stacked; per way the mean +/- SD of each
    group, connected within a dataset (BCP template months; the other datasets apart, after a dotted line), the ways
    side by side; x labels with the number of scans.
    df: one row per scan x way (dataset, participant_id, age_months, way and the metric columns; 5.3_mni_metrics.tsv).
    adult_ref: None, or one row per adult with the metric columns (adult_mni_metrics): grey band mean +/- SD, dotted
    line at the mean, over the whole x axis.
    significance: per group and pair of ways a paired Wilcoxon signed-rank test (scans with both values), FDR
    (Benjamini-Hochberg) over the groups and pairs of a metric; above the data a grey bracket between the two ways of
    each pair with q < alpha (stars: * q < 0.05, ** < 0.01, *** < 0.001; non-significant pairs are not drawn), the
    pairs of a metric on fixed levels, one per pair (the shorter ones lower). The better way of each pair (EVAL_METRICS sign) is in
    the tests table.
    points: also every scan as a faint dot at its real age on the same axis (BCP: linear between the template months,
    e.g. 2.4 months between 2M and 3M; other datasets: linear within the years of the group).
    title: figure title (top left).
    out_png: also saved as PDF (same name, .pdf).
    colors: {way: colour} added to way_colors(ways) (e.g. for other labels in the column way, such as the paths of notebook 6).
    Returns the figure, the summary (metric, way, group, n, mean, sd) and the tests (metric, group, pair, n, p, q,
    better)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.stats import wilcoxon
    from statsmodels.stats.multitest import multipletests
    ways, metrics, fig_title = list(ways), list(metrics), title  # title: the panel titles below
    colors = {**way_colors(ways), **(colors or {})}
    d = df[df['way'].isin(ways)].copy()
    d['group'], groups = eval_groups(d['dataset'], d['age_months'])
    d[metrics] = d[metrics].replace([np.inf, -np.inf], np.nan)
    long = d.melt(id_vars=['way', 'group'], value_vars=metrics, var_name='metric').dropna(subset=['value'])
    summary = long.groupby(['metric', 'way', 'group'])['value'].agg(n='count', mean='mean', sd='std').reset_index()
    pairs = [(a, b) for i, a in enumerate(ways) for b in ways[i + 1:]]
    tests = []
    for m in metrics if significance else []:
        wide = d.pivot_table(index=['dataset', 'participant_id', 'group'], columns='way', values=m).reset_index()
        rows = []
        for g in groups:
            x = wide[wide['group'] == g]
            for a, b in pairs:
                v = x[[a, b]].dropna() if {a, b} <= set(x) else pd.DataFrame(columns=[a, b])
                diff = v[a] - v[b]
                p = wilcoxon(v[a], v[b]).pvalue if (diff != 0).sum() > 0 else np.nan
                sign = EVAL_METRICS.get(m, (m, m, 0, None))[2]
                rows.append({'metric': m, 'group': g, 'pair': f'{a} vs {b}', 'n': len(v), 'p': p,
                             'better': (a if diff.mean() * sign > 0 else b) if sign and len(v) else None})
        r = pd.DataFrame(rows)
        r['q'] = np.nan
        ok = r['p'].notna()
        if ok.any():
            r.loc[ok, 'q'] = multipletests(r.loc[ok, 'p'], method='fdr_bh')[1]
        tests.append(r)
    tests = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame(
        columns=['metric', 'group', 'pair', 'n', 'p', 'q', 'better'])

    x_of = {g: i for i, g in enumerate(groups)}
    dataset_of = d.groupby('group')['dataset'].first()
    segments = [[g for g in groups if dataset_of[g] == ds] for ds in dict.fromkeys(dataset_of[groups])]
    n_of = d.groupby('group')['participant_id'].nunique()
    off = {w: (k - (len(ways) - 1) / 2) * 0.2 for k, w in enumerate(ways)}
    span = {(a, b): abs(ways.index(a) - ways.index(b)) for a, b in pairs}
    level = {q: i for i, q in enumerate(sorted(pairs, key=lambda q: (span[q], ways.index(q[0]))))}  # one per pair, short low
    n_levels = len(pairs)
    stars = lambda q: '***' if q < 0.001 else '**' if q < 0.01 else '*'
    if points:  # x of each scan at its real age (eval_group_x)
        d['x_age'] = eval_group_x(d['dataset'], d['age_months'])[2]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(7, 0.5 * len(groups)), 3.4 * len(metrics)), squeeze=False)
    for ax, m in zip(axes[:, 0], metrics):
        title, label, sign, ylim = EVAL_METRICS.get(m, (m, m, 0, None))
        s = summary[summary['metric'] == m]
        for w in ways if points else []:
            v = d[d['way'] == w]
            ax.scatter(v['x_age'], v[m], s=12, color=colors.get(w), alpha=0.35, linewidths=0, zorder=1)
        for w in ways:
            sw = s[s['way'] == w].set_index('group')
            for seg in segments:
                p = sw.reindex([g for g in seg if g in sw.index])
                x = [x_of[g] + off[w] for g in p.index]
                ax.plot(x, p['mean'], color=colors.get(w), lw=2, marker='o', ms=4)
                ax.errorbar(x, p['mean'], yerr=p['sd'], fmt='none', color=colors.get(w), capsize=3, capthick=1,
                            elinewidth=0.8)
        if adult_ref is not None and m in adult_ref:
            v = adult_ref[m].replace([np.inf, -np.inf], np.nan).dropna()
            if len(v):
                ax.axhspan(v.mean() - v.std(), v.mean() + v.std(), color='gray', alpha=0.12, lw=0, zorder=0)
                ax.axhline(v.mean(), color='gray', ls=':', lw=1, zorder=0)
        for seg in segments[1:]:
            ax.axvline(x_of[seg[0]] - 0.5, color='#8a8984', ls=':', lw=1)
        if ylim:
            ax.set_ylim(*ylim)
        if significance:
            lo, hi = ax.get_ylim()
            step = 0.08 * (hi - lo)
            t = tests[(tests['metric'] == m) & (tests['q'] < alpha)]
            for g, pair, q in zip(t['group'], t['pair'], t['q']):
                a, b = pair.split(' vs ')
                x1, x2 = sorted((x_of[g] + off[a], x_of[g] + off[b]))
                y = hi + (level[(a, b)] + 0.3) * step
                ax.plot([x1, x1, x2, x2], [y, y + 0.2 * step, y + 0.2 * step, y], color='gray', lw=0.8, clip_on=False)
                ax.text((x1 + x2) / 2, y + 0.15 * step, stars(q), ha='center', va='bottom', fontsize=6, color='gray')
            ax.set_yticks([v for v in ax.get_yticks() if lo - 1e-9 <= v <= hi + 1e-9])  # no ticks at the brackets
            ax.set_ylim(lo, hi + (n_levels + 0.3) * step)
            ax.spines['left'].set_bounds(lo, hi)
        if m.endswith('log10_hd95'):  # log10 mm: ticks labelled in mm, as the paper
            hd95_mm_axis(ax, lo, hi) if significance else hd95_mm_axis(ax)
        ax.set_title(title, fontsize=9, loc='left')
        ax.set_ylabel(label, fontsize=8)
        ax.set_xticks(range(len(groups)), [f"{g.replace(' ', chr(10))}\nn={n_of[g]}" for g in groups], fontsize=7)
        ax.set_xlim(-0.5, len(groups) - 0.5)
        ax.tick_params(axis='y', labelsize=7)
        ax.grid(True, alpha=0.2, axis='x')
        ax.spines[['top', 'right']].set_visible(False)
    axes[-1, 0].set_xlabel('BCP: age-specific template (nearest to the age, months) | other datasets: age group',
                           fontsize=8)
    handles = [Line2D([0], [0], color=colors.get(w), lw=2, marker='o', ms=4, label=f'{w}')
               for w in ways]
    if adult_ref is not None:
        handles.append(Patch(color='gray', alpha=0.12, label=f'{adult_label} (n={len(adult_ref)})'))
    if significance:
        handles.append(Line2D([0], [0], color='gray', lw=0.8,
                              label='paired Wilcoxon, FDR: * q < 0.05, ** < 0.01, *** < 0.001'))
    if points:
        handles.append(Line2D([0], [0], ls='', marker='o', ms=4, color='gray', alpha=0.4, label='one dot per visit (real age)'))
    fig.legend(handles=handles, loc='upper right', ncol=len(handles), frameon=False, fontsize=8)
    if fig_title:
        fig.suptitle(fig_title, x=0.01, y=1 - 0.1 / fig.get_figheight(), ha='left', va='top', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / fig.get_figheight()))
    if out_png:
        fig.savefig(out_png, dpi=150)
        fig.savefig(Path(out_png).with_suffix('.pdf'))
    return fig, summary, tests


LONGI_JOB = {'cpus': 4, 'mem': '32G', 'time': '04:00:00'}  # Slurm resources of one longitudinal_r (a few hundred maps)


def longitudinal_r(early, late, out_tsv, mni_dir=None):
    """Pearson r between every map of `early` and every map of `late` (lists of {'key', 'file'}, e.g. the logJD at MNI
    of scan_to_mni), inside the MNI brain mask (as the earlier longitudinal evaluation, 4.eval_longitudinal.ipynb):
    out_tsv, one row per pair (early, late, r); the notebook takes the pairs of the same child (longitudinal
    reliability) and of different children (null). Missing files are skipped. Returns out_tsv."""
    mni = mni_template(mni_dir)
    tm = np.squeeze(np.asanyarray(nib.load(mni['mask']).dataobj)) > 0

    def standardised(items):
        items = [it for it in items if Path(it['file']).exists()]
        x = np.empty((len(items), int(tm.sum())), dtype=np.float32)
        for i, it in enumerate(items):
            v = np.squeeze(np.asarray(nib.load(it['file']).dataobj, dtype=np.float32))[tm]
            v -= v.mean()
            x[i] = v / np.linalg.norm(v)  # then r = dot product
        return [it['key'] for it in items], x

    ek, e = standardised(early)
    lk, l = standardised(late)
    r = e @ l.T
    pd.DataFrame({'early': np.repeat(ek, len(lk)), 'late': np.tile(lk, len(ek)), 'r': r.ravel()}).to_csv(
        out_tsv, sep='\t', index=False)
    return str(out_tsv)


def submit_longitudinal_r(tasks, out_dir, setup=''):
    """longitudinal_r of each task (a dict with name, early, late) as one Slurm job (LONGI_JOB; job longi_<name>): the
    maps in <out_dir>/<name>_maps.json, the result <out_dir>/<name>_r.tsv, script and output in
    <out_dir>/log/<name>.sh / .out. Returns one dict per task: name, r_tsv, log, job_id."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for t in tasks:
        maps = out_dir / f"{t['name']}_maps.json"
        maps.write_text(json.dumps({'early': t['early'], 'late': t['late']}, indent=1, default=str))
        r_tsv = out_dir / f"{t['name']}_r.tsv"
        code = (f'import sys, json; sys.path.insert(0, {str(HERE)!r}); import neonorm, neonorm_eval; '
                f'm = json.load(open({str(maps)!r})); neonorm_eval.longitudinal_r(m["early"], m["late"], {str(r_tsv)!r})')
        sh = _job_script(f"longi_{t['name']}", t['name'], out_dir / 'log', [['python', '-c', code]], setup, **LONGI_JOB)
        jobs.append({'name': t['name'], 'r_tsv': str(r_tsv), 'log': str(out_dir / 'log' / f"{t['name']}.out"),
                     'job_id': _sbatch(sh)})
    return jobs


BIAS_JOB = {'cpus': 4, 'mem': '32G', 'time': '04:00:00'}  # Slurm resources of one logjd_bias (a few dozen scans)


def logjd_bias(scans, ways, out_dir, name, mni_dir=None, alpha=0.05, n_perm=5000, seed=0):
    """Systematic bias of indirect ways against direct (as the bias evaluation of depreciated/1.tpl_xfm_build.ipynb, 7):
    per scan and way the difference of the logJD at MNI, way - direct, inside the MNI brain mask; per voxel a one-sample
    t-test of the differences of the scans against 0 (two-sided), corrected over the voxels in two ways: FDR
    (Benjamini-Hochberg, q < alpha) and FWE (sign-flip permutation of the scans, maximum |t| over the voxels, as FSL
    randomise; all 2^n flips if not more than n_perm, else n_perm random ones with the identity; p < alpha; stricter).
    scans: list of {'key', 'direct': file, <way>: file}. Writes per way <out_dir>/<name>_<way>_t.nii.gz (t map,
    float32, 0 outside the mask) and <out_dir>/<name>.tsv, one row per way: n, voxels, pct_q / pct_fwe (voxels with a
    bias, FDR / FWE, %), pct_q_pos / pct_q_neg, pct_fwe_pos / pct_fwe_neg (of them way > direct / way < direct), t_fdr /
    t_fwe (smallest |t| with a bias), pct_p / t_p (uncorrected p < alpha: voxels, %; |t| threshold), n_perm (sign flips), mean_abs_t, mean_abs_d (mean |Cohen's d| = |mean| / SD of the
    differences, independent of n), mean_bias (mean over the voxels of the mean difference). Per scan and way
    (<out_dir>/<name>_scans.tsv; the mean over the scans is the group value, except pct_bias_*): mean_diff (mean
    difference over the voxels; -> mean_bias), d (mean over the voxels of the difference / SD of the group, in the
    direction of the group mean; -> mean_abs_d), pct_bias_fdr / pct_bias_fwe (voxels with a bias, FDR / FWE, where the
    scan differs in the direction of the group, % of the mask; <= pct_q / pct_fwe). Returns the table."""
    ref = nib.load(mni_template(mni_dir)['mask'])
    tm = np.squeeze(np.asanyarray(ref.dataobj)) > 0
    load = lambda f: np.squeeze(np.asarray(nib.load(f).dataobj, dtype=np.float32))[tm]
    diff = {w: np.empty((len(scans), int(tm.sum())), np.float32) for w in ways}  # scans x voxels
    for i, v in enumerate(scans):
        d = load(v['direct'])
        for w in ways:
            diff[w][i] = load(v[w]) - d
    return _bias_stats(diff, [v['key'] for v in scans], ref, tm, out_dir, name, alpha, n_perm, seed)


def _bias_stats(diff, keys, ref, tm, out_dir, name, alpha=0.05, n_perm=5000, seed=0):
    """The statistics and files of logjd_bias from the differences way - direct, {way: scans x voxels of the mask tm}
    (float32); keys: one per scan, ref: the image of the mask."""
    from scipy.stats import t as t_dist
    n, nv = len(keys), int(tm.sum())
    if 2 ** n <= n_perm:  # every sign flip (the first: the identity)
        flips = 1 - 2 * ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1)
    else:
        flips = np.vstack([np.ones((1, n)), np.random.default_rng(seed).choice([-1, 1], (n_perm - 1, n))])
    flips = flips.astype(np.float32)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, per_scan = [], []
    for w in diff:
        x = diff[w]
        mean = x.mean(0, dtype=np.float64)
        ss = np.einsum('ij,ij->j', x, x, dtype=np.float64)  # sum of squares: the same for every sign flip
        sd = np.sqrt(np.maximum(ss / n - mean ** 2, 0) * n / (n - 1))
        t = np.divide(mean, sd / np.sqrt(n), out=np.zeros_like(mean), where=sd > 0)
        p = 2 * t_dist.sf(np.abs(t), n - 1)
        o = np.argsort(p)  # Benjamini-Hochberg
        q = np.empty_like(p)
        q[o] = np.minimum(np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1], 1)
        sig = q < alpha
        max_t = np.empty(len(flips))  # FWE: maximum |t| over the voxels per sign flip
        ss32 = (ss / n).astype(np.float32)
        for k in range(0, len(flips), 50):
            m = flips[k:k + 50] @ x / n
            sd_k = np.sqrt(np.maximum(ss32 - m ** 2, 0) * (n / (n - 1)))
            max_t[k:k + 50] = np.abs(np.divide(m, sd_k / np.sqrt(n), out=np.zeros_like(m), where=sd_k > 0)).max(1)
        p_fwe = (len(max_t) - np.searchsorted(np.sort(max_t), np.abs(t), side='left')) / len(max_t)
        fwe = p_fwe < alpha
        full = np.zeros(tm.shape, dtype=np.float32)
        full[tm] = t
        nib.save(nib.Nifti1Image(full, ref.affine), out_dir / f'{name}_{w}_t.nii.gz')
        rows.append({'way': w, 'n': n, 'voxels': nv, 'pct_q': 100 * sig.mean(),
                     'pct_q_pos': 100 * (sig & (t > 0)).mean(), 'pct_q_neg': 100 * (sig & (t < 0)).mean(),
                     't_fdr': float(np.abs(t[sig]).min()) if sig.any() else np.nan, 'pct_fwe': 100 * fwe.mean(),
                     'pct_fwe_pos': 100 * (fwe & (t > 0)).mean(), 'pct_fwe_neg': 100 * (fwe & (t < 0)).mean(),
                     't_fwe': float(np.abs(t[fwe]).min()) if fwe.any() else np.nan, 'n_perm': len(flips),
                     'pct_p': 100 * (p < alpha).mean(), 't_p': float(t_dist.isf(alpha / 2, n - 1)),
                     'mean_abs_t': float(np.abs(t).mean()),
                     'mean_abs_d': float(np.abs(np.divide(mean, sd, out=np.zeros_like(mean), where=sd > 0)).mean()),
                     'mean_bias': float(mean.mean())})
        sign = np.sign(mean)
        for i, key in enumerate(keys):  # each scan against the group
            per_scan.append({'key': key, 'way': w, 'mean_diff': float(x[i].mean(dtype=np.float64)),
                              'd': float((sign * np.divide(x[i], sd, out=np.zeros(nv), where=sd > 0)).mean()),
                              'pct_bias_fdr': float(100 * (sig & (np.sign(x[i]) == sign)).mean()),
                              'pct_bias_fwe': float(100 * (fwe & (np.sign(x[i]) == sign)).mean())})
    pd.DataFrame(per_scan).to_csv(out_dir / f'{name}_scans.tsv', sep='\t', index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f'{name}.tsv', sep='\t', index=False)
    return table


def submit_logjd_bias(groups, ways, out_dir, setup=''):
    """logjd_bias of each group ({name: scans}) as one Slurm job (BIAS_JOB; job bias_<name>): <out_dir>/<name>.tsv,
    <name>_scans.tsv and <name>_<way>_t.nii.gz, the scans in <out_dir>/logs/<name>.json, script and output <out_dir>/logs/<name>.sh / .out.
    Returns one dict per group: name, n, job_id."""
    return [{'name': name, 'n': len(v), 'job_id': _submit_python(f'bias_{name}', name, Path(out_dir) / 'logs', 'logjd_bias',
                                                                  {'scans': v, 'ways': list(ways), 'out_dir': str(out_dir),
                                                                   'name': name}, BIAS_JOB, setup)}
            for name, v in groups.items()]


BIAS_EDGE_JOB = {'cpus': 4, 'mem': '32G', 'time': '12:00:00'}  # Slurm resources of one edge_bias (up to about 100 scans)


def _edge_logjd_errors(a, b, scans, ways, xfm_root):
    """The error of one template edge a -> b for each scan used for it (as edge_bias): the log Jacobian determinant at
    template b (one field, CreateJacobianDeterminantImage, inside the template mask of b) of scan -> a (its direct
    registration) + the edge, minus that of scan -> b (its direct registration). ways: 'tpl2tpl' (the registration of
    the templates) and 'avgsubjl1o' (the average without the scans of the scan's child, avgsubj_field_without).
    scans: list of {'key', 'normalize_json', 'child'}. Returns ({way: scans x voxels of the mask, float32}, the image
    of the mask of b, the mask)."""
    if n_threads():
        os.environ.setdefault('ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS', str(n_threads()))  # ANTs threads
    tpl = template_by_name(b)
    ref = nib.load(tpl['mask'])
    tm = np.squeeze(np.asanyarray(ref.dataobj)) > 0
    diff = {w: np.empty((len(scans), int(tm.sum())), np.float32) for w in ways}  # scans x voxels
    with tempfile.TemporaryDirectory() as tmp:
        field, jd = os.path.join(tmp, 'field.nii'), os.path.join(tmp, 'logjd.nii')

        def logjd(tx):
            run_ants('antsApplyTransforms', '-d', 3, '-r', tpl['t1'], '-o', f'[{field},1]', *[x for t in tx for x in ('-t', t)])
            run_ants('CreateJacobianDeterminantImage', 3, field, jd, *JACOBIAN_ARGS)
            return np.squeeze(np.asarray(nib.load(jd).dataobj, dtype=np.float32))[tm]

        for i, v in enumerate(scans):
            _section(f"{a} -> {b}: scan {i + 1} of {len(scans)}, {v['key']}")
            reg = json.loads(Path(v['normalize_json']).read_text())['normalize']
            direct = logjd([reg[b]['warp'], reg[b]['affine']])
            for w in ways:
                edge = (chain_transforms([a, b], Path(xfm_root) / 'tpl2tpl') if w == 'tpl2tpl' else
                        [avgsubj_field_without(a, b, v['child'], os.path.join(tmp, 'edge.nii'), Path(xfm_root) / 'avgsubj')['field']])
                diff[w][i] = logjd(edge + [reg[a]['warp'], reg[a]['affine']]) - direct
    return diff, ref, tm


def edge_bias(a, b, scans, ways, out_dir, name, xfm_root, alpha=0.05, n_perm=5000, seed=0):
    """Systematic bias of one template edge a -> b, as the bias evaluation of depreciated/1.tpl_xfm_build.ipynb, 7: per
    scan used for the edge the log Jacobian determinant at template b (one field, CreateJacobianDeterminantImage, template
    mask of b) of scan -> a (its direct registration) + the edge minus that of scan -> b (its direct registration); then
    the statistics of logjd_bias. ways: 'tpl2tpl' (the registration of the templates) and 'avgsubjl1o' (the average
    without the scans of the scan's child, avgsubj_field_without). scans: list of {'key', 'normalize_json', 'child'}.
    Direct is here the registration to the next template, usable also in the youngest scans. Keeps only what
    logjd_bias writes: <out_dir>/<name>.tsv, <name>_scans.tsv, <name>_<way>_t.nii.gz (template b). Returns the table."""
    diff, ref, tm = _edge_logjd_errors(a, b, scans, ways, xfm_root)
    return _bias_stats(diff, [v['key'] for v in scans], ref, tm, out_dir, name, alpha, n_perm, seed)


def submit_edge_bias(edges, ways, out_dir, xfm_root, setup=''):
    """edge_bias of each edge ({name: {'a', 'b', 'scans'}}) as one Slurm job (BIAS_EDGE_JOB; job ebias_<name>); the
    arguments, script and output in <out_dir>/logs/<name>.json / .sh / .out. Returns one dict per edge: name, n, job_id."""
    return [{'name': name, 'n': len(e['scans']),
             'job_id': _submit_python(f'ebias_{name}', name, Path(out_dir) / 'logs', 'edge_bias',
                                      {**e, 'ways': list(ways), 'out_dir': str(out_dir), 'name': name, 'xfm_root': str(xfm_root)},
                                      BIAS_EDGE_JOB, setup)}
            for name, e in edges.items()]


EDGE_RMSE_JOB = {'cpus': 4, 'mem': '32G', 'time': '12:00:00'}  # Slurm resources of one edge_rmse (as edge_bias)


def edge_rmse(a, b, scans, ways, out_dir, name, xfm_root, alpha=0.05, n_perm=5000, seed=0):
    """Prediction error of one template edge a -> b: how well the edge of each way predicts the deformation of a scan
    that was not used to make it. Per scan and way the error e of _edge_logjd_errors (logJD at template b of scan -> a
    + edge minus that of scan -> b); for avgsubjl1o the edge is the average without the scans of the scan's child, so
    every error is out of sample. edge_bias tests the mean of e against 0, which for avgsubjl1o is about 0 by
    construction (e_i = x_i - mean of the others, and the mean of these is 0); the mean of e^2 is not 0. Per voxel
        MSE = mean_i e_i^2 = bias2 + spread,  bias2 = (mean_i e_i)^2,  spread = mean_i (e_i - mean_i e_i)^2,
    so a way pays both for a systematic error (bias2: tpl2tpl) and for the noise of an average of few scans
    (avgsubjl1o: about n / (n - 1) times the variance of the scans). Writes per way <out_dir>/<name>_<way>_rmse.nii.gz
    (square root of the MSE per voxel, template b, float32); <name>_rmse.tsv, one row per way: n, voxels, rmse (square
    root of mse), mse, bias2, spread (means over the voxels, mse = bias2 + spread); <name>_rmse_scans.tsv, one row per
    scan and way: key, way, rmse (over the voxels), mean_error. With two ways also the paired voxelwise test of their
    squared errors (e_way1^2 - e_way2^2 of each scan; one-sample t, FDR and FWE as logjd_bias; t > 0: way1 has the
    larger error) -> <name>_sqerr.tsv, <name>_sqerr_scans.tsv, <name>_sqerr_<way1>-<way2>_t.nii.gz. Returns the
    table of the ways."""
    diff, ref, tm = _edge_logjd_errors(a, b, scans, ways, xfm_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = [v['key'] for v in scans]
    rows, per_scan = [], []
    for w, e in diff.items():
        mse = np.einsum('ij,ij->j', e, e, dtype=np.float64) / len(e)  # per voxel
        bias = e.mean(0, dtype=np.float64)
        full = np.zeros(tm.shape, dtype=np.float32)
        full[tm] = np.sqrt(mse)
        nib.save(nib.Nifti1Image(full, ref.affine), out_dir / f'{name}_{w}_rmse.nii.gz')
        rows.append({'way': w, 'n': len(e), 'voxels': int(tm.sum()), 'rmse': float(np.sqrt(mse.mean())),
                     'mse': float(mse.mean()), 'bias2': float((bias ** 2).mean()), 'spread': float((mse - bias ** 2).mean())})
        per_scan += [{'key': k, 'way': w, 'rmse': float(np.sqrt(np.mean(x.astype(np.float64) ** 2))),
                       'mean_error': float(x.mean(dtype=np.float64))} for k, x in zip(keys, e)]
    pd.DataFrame(per_scan).to_csv(out_dir / f'{name}_rmse_scans.tsv', sep='\t', index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / f'{name}_rmse.tsv', sep='\t', index=False)
    if len(diff) == 2:
        (w1, e1), (w2, e2) = diff.items()
        _bias_stats({f'{w1}-{w2}': e1 ** 2 - e2 ** 2}, keys, ref, tm, out_dir, f'{name}_sqerr', alpha, n_perm, seed)
    return table


def submit_edge_rmse(edges, ways, out_dir, xfm_root, setup=''):
    """edge_rmse of each edge ({name: {'a', 'b', 'scans'}}) as one Slurm job (EDGE_RMSE_JOB; job ermse_<name>); the
    arguments, script and output in <out_dir>/logs/<name>.json / .sh / .out. Returns one dict per edge: name, n, job_id."""
    return [{'name': name, 'n': len(e['scans']),
             'job_id': _submit_python(f'ermse_{name}', name, Path(out_dir) / 'logs', 'edge_rmse',
                                      {**e, 'ways': list(ways), 'out_dir': str(out_dir), 'name': name, 'xfm_root': str(xfm_root)},
                                      EDGE_RMSE_JOB, setup)}
            for name, e in edges.items()]


# ---------------------------------------------------------------------------
# The scans at MNI with their brain mask and reference cerebellum (QC, evaluation)
# ---------------------------------------------------------------------------

TO_MNI_JOB = {'cpus': 4, 'mem': '16G', 'time': '04:00:00'}  # Slurm resources of one scan, all of its ways (scan_to_mni)


def brain_cerebellum_files(scan_dir, prefix):
    """Files of brain_to_cerebellum of one scan: 'dseg' (the reference cerebellum, in the scan folder), 'json', 'qc'
    (figure) and the folder of the runs, 'runs' (cerebellum_suitpy/)."""
    d = Path(scan_dir)
    stem = f'{prefix}_cerebellum_suitpy_from-brain-N4'
    return {'dseg': d / f'{stem}_dseg.nii.gz', 'json': d / 'cerebellum_suitpy' / f'{stem}.json',
            'qc': d / 'cerebellum_suitpy' / f'{stem}_qc.png', 'runs': d / 'cerebellum_suitpy'}


FOLD_LOGJD = float(np.log(0.001)) + 1e-4  # CreateJacobianDeterminantImage sets J below 0.001 to 0.001 before the log:
                                          # logJD at this floor = folded (J <= 0) or collapsed voxel


def _dice(a, b):
    return 2 * (a & b).sum() / (a.sum() + b.sum())


def _hd95(a, b, spacing):
    """95th percentile Hausdorff distance (mm) between the surfaces of two boolean masks on the same grid (voxel size
    spacing): the larger of the two directed 95th percentiles (as medpy.metric.hd95). NaN if a mask is empty."""
    from scipy import ndimage
    if not (a.any() and b.any()):
        return float('nan')
    box = tuple(slice(max(int(i.min()) - 2, 0), int(i.max()) + 3) for i in np.nonzero(a | b))  # faster on the crop
    surface = lambda m: m & ~ndimage.binary_erosion(m)
    sa, sb = surface(a[box]), surface(b[box])
    to = lambda s: ndimage.distance_transform_edt(~s, sampling=spacing)  # distance to the nearest voxel of surface s
    return float(max(np.percentile(to(sb)[sa], 95), np.percentile(to(sa)[sb], 95)))


def mni_metrics(files, mni_dir=None):
    """Evaluation values of one scan at MNI from the files of scan_to_mni ('t1', 'brain_mask', 'cerebellum',
    'logjd'), as registration_qc: correlation of the T1 with the MNI T1 inside the MNI brain mask (t1_corr); Dice, HD95
    (mm) and log10(HD95) of the brain mask with the MNI brain mask and of the cerebellum with the MNI cerebellum
    (<...>_res-1_cerebellum_mask; NaN if a file is missing); mean and minimum of the log Jacobian determinant inside the
    MNI brain mask (logjd_mean, logjd_min; finite values) and the share of folded voxels (logjd_fold_pct, % of the MNI
    brain mask at the floor FOLD_LOGJD). Returns a dict."""
    mni = mni_template(mni_dir)
    img = lambda f: np.squeeze(np.asanyarray(nib.load(f).dataobj))
    tm = img(mni['mask']) > 0
    spacing = nib.load(mni['mask']).header.get_zooms()[:3]
    res = {'t1_corr': float(np.corrcoef(img(files['t1']).astype(np.float32)[tm], img(mni['t1']).astype(np.float32)[tm])[0, 1])}
    for name, f, ref in (('brain', files.get('brain_mask'), mni['mask']), ('cerebellum', files.get('cerebellum'), mni['cerebellum'])):
        res.update({f'{name}_dice': np.nan, f'{name}_hd95': np.nan, f'{name}_log10_hd95': np.nan})
        if f and ref and Path(f).exists():
            m, r = img(f) > 0, img(ref) > 0
            res[f'{name}_dice'] = float(_dice(m, r))
            res[f'{name}_hd95'] = _hd95(m, r, spacing)
            with np.errstate(divide='ignore'):  # HD95 0 (less than one voxel): -inf, as registration_qc
                res[f'{name}_log10_hd95'] = float(np.log10(res[f'{name}_hd95']))
    jd = img(files['logjd']).astype(np.float32)[tm]
    jd = jd[np.isfinite(jd)]
    res.update(logjd_mean=float(jd.mean()), logjd_min=float(jd.min()), logjd_fold_pct=float(100 * (jd <= FOLD_LOGJD).mean()))
    return res


def scan_to_mni_eval(normalize_json, way, path=(), child=None, xfm_root=None, mni_dir=None):
    """neonorm.scan_to_mni with the brain mask of step 1 and the reference cerebellum of the QC moved to MNI too
    (nearest neighbour, the same field; the QC tutorial, section 4, and the evaluation, notebooks 4-6):
    <stem>_brain_mask.nii.gz and <stem>_cerebellum_dseg.nii.gz (uint8) and their overlap with MNI in the metrics. The
    cerebellum: <prefix>_cerebellum_suitpy_from-brain-N4_dseg.nii.gz of brain_to_cerebellum if it exists, else
    t1_cerebellum of <prefix>_direct_normalize_qc.json; neither (before the QC): no cerebellum, its metrics NaN.
    Also the values at MNI (mni_metrics) in the json ('metrics'). Arguments as neonorm.scan_to_mni. Returns the json."""
    nj = Path(normalize_json)
    norm = json.loads(nj.read_text())
    prefix = norm['inputs']['prefix']
    qc_file = nj.with_name(nj.name.replace('_direct_normalize.json', '_direct_normalize_qc.json'))
    cereb = brain_cerebellum_files(nj.parent, prefix)['dseg']
    cereb = (str(cereb) if cereb.exists() else
             json.loads(qc_file.read_text())['t1_cerebellum'] if qc_file.exists() else None)
    extra = {'cerebellum': (cereb, 'cerebellum_dseg.nii.gz', 'NearestNeighbor', 'uchar'),
             'brain_mask': (norm['inputs']['brain_mask'], 'brain_mask.nii.gz', 'NearestNeighbor', 'uchar')}
    stem_json = nj.parent / (f'{prefix}_{way}' + (f'-{neonorm.path_months(list(path))}' if path else '') +
                             f'_to-{neonorm.MNI_NAME}.json')
    t2_brain = (norm.get('head2brain') or {}).get('t2_brain')
    if (t2_brain and Path(t2_brain).exists() and stem_json.exists()
            and json.loads(stem_json.read_text()).get('files', {}).get('t2')):  # the T2 of the pipeline: kept
        extra['t2'] = (t2_brain, 'T2w.nii.gz', 'Linear', 'float')
    res = neonorm.scan_to_mni(nj, way, path, child, xfm_root, mni_dir, extra=extra)
    res['metrics'] = mni_metrics(res['files'], mni_dir)
    Path(res['files']['t1'].replace('_T1w.nii.gz', '.json')).write_text(json.dumps(res, indent=2, default=str))
    return res


def submit_scans_to_mni(scans, run_dir, xfm_root, setup='', max_running=50, log_name='to_mni', use_slurm=True,
                        local_parallel=1):
    """scan_to_mni_eval of many scans as one job array (TO_MNI_JOB; array to_mni), one task per scan with all of its
    ways in turn. scans: one dict per scan with normalize_json, child and ways ({way: path}, e.g. {'direct': [],
    'tpl2tpl': [...], 'avgsubj': [...]}, or a list of (way, path) for several paths of one way); per scan the job
    script and output <scan folder>/log/<prefix>_<log_name>.sh / .out. run_dir: the task list, the array script and the
    Slurm output per task. use_slurm, local_parallel: as neonorm._submit_array.
    Returns {'job_id', 'run_dir', 'visits': the dicts with task, script, log}."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, v in enumerate(scans, 1):
        nj = Path(v['normalize_json'])
        prefix = json.loads(nj.read_text())['inputs']['prefix']
        cmds = [['python', '-c', f'import sys; sys.path.insert(0, {str(HERE)!r}); import neonorm, neonorm_eval; '
                 f'neonorm.SHOW_TOOL_OUTPUT = True; neonorm_eval.scan_to_mni_eval({str(nj)!r}, {way!r}, {list(path)!r}, '
                 f'{v.get("child")!r}, {str(xfm_root)!r})']
                for way, path in (v['ways'].items() if isinstance(v['ways'], dict) else v['ways'])]
        sh = _job_script(f'to_mni_{prefix}', f'{prefix}_{log_name}', nj.parent / 'log', cmds, setup, **TO_MNI_JOB)
        rows.append({**v, 'task': i, 'script': str(sh), 'log': str(nj.parent / 'log' / f'{prefix}_{log_name}.out')})
    job_id = _submit_array([(r['script'], r['log']) for r in rows], run_dir, 'to_mni', TO_MNI_JOB, max_running,
                           use_slurm=use_slurm, local_parallel=local_parallel)
    return {'job_id': job_id, 'run_dir': str(run_dir), 'visits': rows}


# ---------------------------------------------------------------------------
# QC of step 2 as Slurm jobs (since 2026-11-26 apart from the job scripts of neonorm.py)
# ---------------------------------------------------------------------------

def direct_norm_qc_job_script(out_dir, prefix, setup='', qc_job=None):
    """Write, without submitting, the Slurm job script of direct_norm_qc of one run: <out_dir>/log/
    <prefix>_direct_normalize_qc.sh (job <number>_directqc, QC_JOB or qc_job; output <prefix>_direct_normalize_qc.out);
    it runs `python neonorm_eval.py --direct_norm_qc <out_dir>/<prefix>_direct_normalize.json`. Returns {'qc_script',
    'qc_log'}."""
    out_dir = Path(out_dir)
    log_dir = out_dir / 'log'
    sh = _job_script(f"{prefix.replace('sub-', '')}_directqc", f'{prefix}_direct_normalize_qc', log_dir,
                     [['python', Path(__file__).resolve(), '--direct_norm_qc', out_dir / f'{prefix}_direct_normalize.json']],
                     setup, **(qc_job or QC_JOB))
    return {'qc_script': str(sh), 'qc_log': str(log_dir / f'{prefix}_direct_normalize_qc.out')}


def submit_direct_normalize_qc_array(scans, run_dir, setup='', max_running=50, qc_job=None, register=True,
                                     use_slurm=True, local_parallel=1):
    """The QC of step 2 (direct_norm_qc) of many scans as one Slurm job array `directqc` (one task per scan, QC_JOB
    or qc_job, e.g. less for the QC again when the SUITPy files exist); with register=True first their registrations
    (neonorm.direct_normalize_job_scripts, array `direct`, NORM_JOB), and task i of `directqc` starts once task i of
    `direct` has finished successfully (--dependency=aftercorr; cancelled if that task failed). At most max_running
    tasks of each array at the same time. scans: one dict per scan with the arguments of
    neonorm.direct_normalize_job_scripts (t1_brain, age_months; optional out_dir, prefix, brain_mask, t2,
    rotation_init, templates, preprocess: step 1 first in the job of the registrations, resources
    neonorm.DIRECT_STEP1_JOB); with register=False <prefix>_direct_normalize.json must exist. Per scan the job scripts
    and logs in <out_dir>/log/. Returns {'job_id' (with register), 'qc_job_id', 'run_dir', 'visits': per scan the
    dict of neonorm.direct_normalize_job_scripts (with register) with 'qc_script', 'qc_log' and 'task'}. use_slurm False (no Slurm): per scan the
    registration, then its QC, with bash on this computer, local_parallel at a time (neonorm._submit_array)."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, v in enumerate(scans, 1):
        t1_brain = Path(v['t1_brain'])
        prefix = v.get('prefix') or t1_brain.name.replace('_T1w_brain_n4.nii.gz', '')
        out_dir = Path(v.get('out_dir') or t1_brain.parent)
        row = {'prefix': prefix, 'age_months': float(v['age_months']), 't1_brain': str(t1_brain), 'out_dir': str(out_dir)}
        if register:
            row.update(neonorm.direct_normalize_job_scripts(**v, setup=setup))
        elif not (out_dir / f'{prefix}_direct_normalize.json').exists():
            raise FileNotFoundError(f'{out_dir / f"{prefix}_direct_normalize.json"} missing: run the registrations '
                                    '(register=True) first')
        rows.append({**row, **direct_norm_qc_job_script(out_dir, prefix, setup, qc_job), 'task': i})
    res, after = {'run_dir': str(run_dir), 'visits': rows}, []
    if not use_slurm:  # no dependencies: per scan its registration, then its QC
        tasks = [t for r in rows for t in ([(r['script'], r['log'])] if register else []) + [(r['qc_script'], r['qc_log'])]]
        res['qc_job_id'] = _submit_array(tasks, run_dir, 'directqc', qc_job or QC_JOB, max_running, use_slurm=False,
                                         local_parallel=local_parallel)
        return res
    each = None
    if register:
        job = neonorm.DIRECT_STEP1_JOB if any(v.get('preprocess') for v in scans) else NORM_JOB
        res['job_id'] = _submit_array([(r['script'], r['log']) for r in rows], run_dir, 'direct', job, max_running,
                                      use_slurm=True)
        if len(rows) <= max_running:  # single jobs: the QC of scan i after its registration
            after, each = ['--kill-on-invalid-dep=yes'], [f'--dependency=afterok:{j}' for j in res['job_id'].split(',')]
        else:
            after = [f'--dependency=aftercorr:{res["job_id"]}', '--kill-on-invalid-dep=yes']
    res['qc_job_id'] = _submit_array([(r['qc_script'], r['qc_log']) for r in rows], run_dir, 'directqc',
                                     qc_job or QC_JOB, max_running, after, use_slurm=True, after_each=each)
    return res


# ---------------------------------------------------------------------------
# QC of the whole pipeline at MNI (pipeline_qc; since 2026-11-27 the QC of the tutorial, 1.quickstart_qc.ipynb)
# ---------------------------------------------------------------------------

PIPELINE_QC_JOB = {'cpus': 4, 'mem': '24G', 'time': '03:00:00'}  # one scan: 2-3 SUITPy runs (about 20 GB), to MNI


# Flags of the QC at MNI of new scans (mni_qc_flags) against the scans of this project at MNI by the way of the
# pipeline: per age group a linear age trend (the median at a reference age, the slope per month) and the robust scale
# around it (made by Script/make_mni_qc_reference.py of the project; the trend since 2026-12-03).
# Since 2026-12-01: the rerun with the settings of 2026-11-27 (neonorm.SETTINGS) after its visual QC (notebook 5),
# by the way of the pipeline (switch at neonorm.AVGSUBJ_BELOW_MONTHS, 6 months): below 6 months avgsubj (notebook 6,
# avgsubjl1o chain06; age groups 0-3, 3-6 months), from 6 months on direct (6-12, 12-24, 24-96, 96+ months).
MNI_QC_REFERENCE = HERE / 'data' / 'mni_qc_reference.tsv'


MNI_QC_VALUES = HERE / 'data' / 'mni_qc_reference_values.tsv'  # their values (way, age, metrics; no IDs), the figure


def only_prefix(out_dir):
    """The prefix of the only run in out_dir (<prefix>_direct_normalize.json); a ValueError with none or several."""
    found = sorted(Path(out_dir).glob('*_direct_normalize.json'))
    if len(found) != 1:
        raise ValueError(f'{out_dir}: {len(found)} runs (*_direct_normalize.json): give the prefix')
    return found[0].name.replace('_direct_normalize.json', '')


def pipeline_stem_json(out_dir, prefix):
    """The <stem>.json of the pipeline (step 2, normalize_4d) of a run in out_dir: of the way by its age
    (neonorm._way_4d: below 6 months avgsubj from the BCP template of the nearest month to BCP06M, then MNI; from 6
    months on direct); if that file is missing (a run with start_tpl), the newest <prefix>_avgsubj-...-06 json at MNI.
    None if there is none (the pipeline has not finished)."""
    out_dir = Path(out_dir)
    nj = out_dir / f'{prefix}_direct_normalize.json'
    if not nj.exists():
        return None
    way, path, *_ = neonorm._way_4d(json.loads(nj.read_text())['inputs']['age_months'], prefix=prefix)
    f = out_dir / (f'{prefix}_{way}' + (f'-{neonorm.path_months(path)}' if path else '') + f'_to-{MNI_NAME}.json')
    if f.exists():
        return f
    other = sorted(out_dir.glob(f'{prefix}_avgsubj-*-{neonorm.path_months([neonorm.EXIT_TPL])}_to-{MNI_NAME}.json'),
                   key=lambda p: p.stat().st_mtime)
    return other[-1] if other else None


def _pipeline_qc(out_dir, prefix, xfm_root=None, mni_dir=None):
    """The computation of pipeline_qc (in its job; command line --pipeline_qc): the QC of the whole pipeline of one
    run at MNI, after pipeline (or preprocess and normalize_4d); its outputs at MNI are made again with the same
    transforms, nothing else of the pipeline changes:
      1. the reference cerebellum of the scan (brain_to_cerebellum: SUITPy on the N4 T1 of step 1, with the T2 if step
         1 had one, and the brain mask; 2-3 runs, the medoid; on the grid of the scan, chosen without any
         registration); used again if it exists;
      2. the brain mask of step 1 and this cerebellum moved to MNI with the transforms of step 2 (scan_to_mni_eval,
         the way and path of the <stem>.json of the pipeline, pipeline_stem_json): <stem>_brain_mask.nii.gz,
         <stem>_cerebellum_dseg.nii.gz; the values at MNI (mni_metrics: T1 r with the MNI T1, brain and cerebellum
         Dice and HD95 with those of MNI, log Jacobian and folding) in <stem>.json;
      3. the QC figure <stem>_qc.png (registration_qc_figure: the MNI T1 above, the scan at MNI below, through the MNI
         cerebellum, as Figure 1 b, c of the paper: MNI brain outline red, MNI cerebellum shaded green; the brain
         mask (yellow) and cerebellum (blue) of the scan at MNI).
    Writes <out_dir>/<prefix>_pipeline_qc.json ('prefix', 'age_months', 'way', 'path', 'stem_json', 'metrics',
    'cerebellum': the check of brain_to_cerebellum, 'qc_figure', 'software') and returns its content."""
    out_dir = Path(out_dir)
    nj = out_dir / f'{prefix}_direct_normalize.json'
    stem_json = pipeline_stem_json(out_dir, prefix)
    if stem_json is None:
        raise FileNotFoundError(f'{prefix}: no output of the pipeline at MNI in {out_dir}: run pipeline first')
    norm, stem = json.loads(nj.read_text()), json.loads(stem_json.read_text())
    age, way, path = float(norm['inputs']['age_months']), stem['way'], list(stem.get('path') or [])
    files = brain_cerebellum_files(out_dir, prefix)
    if not files['dseg'].exists():
        _section('1. the reference cerebellum of the scan (brain_to_cerebellum, SUITPy)')
        t2 = neonorm.rigid_t2_file(out_dir, prefix)
        t2 = t2 if (norm.get('head2brain') or {}).get('t2_brain') and t2.exists() else None  # with a T2 in step 1
        brain_to_cerebellum(nj, t2=t2, head_cerebellums=sorted(
            (out_dir / 'skullstrip').glob(f'{prefix}_cerebellum_suitpy_from-T1wReorientHead*_dseg.nii.gz')))
    cereb = json.loads(files['json'].read_text()) if files['json'].exists() else {}
    _section(f'2. the brain mask and the cerebellum to MNI ({way}), the values at MNI')
    res = scan_to_mni_eval(nj, way, path, xfm_root=xfm_root or neonorm.XFM_ROOT, mni_dir=mni_dir)
    _section('3. the QC figure at MNI')
    m, f, mni = res['metrics'], res['files'], mni_template(mni_dir)
    load = lambda x: np.squeeze(np.asanyarray(nib.load(x).dataobj)).astype(np.float32)
    mask = lambda x: load(x) > 0 if x and Path(x).exists() else None
    png = Path(f['t1'].replace('_T1w.nii.gz', '_qc.png'))
    text = (f"{prefix}, {age:.2f} months -> MNI by {way} | T1 r {m['t1_corr']:.3f} | brain Dice {m['brain_dice']:.3f}, "
            f"HD95 {m['brain_hd95']:.1f} mm | cerebellum Dice {m['cerebellum_dice']:.3f}, HD95 {m['cerebellum_hd95']:.1f} mm"
            f" | folded {m['logjd_fold_pct']:.2f}%")
    registration_qc_figure(load(mni['t1']), load(f['t1']), mask(mni['mask']), mask(mni.get('cerebellum')), png, text,
                           mov_mask=mask(f.get('brain_mask')), mov_cereb=mask(f.get('cerebellum')), tpl_name='MNI')
    out = {'prefix': prefix, 'age_months': age, 'way': way, 'path': path, 'stem_json': str(stem_json), 'metrics': m,
           'cerebellum': {'dseg': f.get('cerebellum'), **{k: cereb.get(k) for k in ('input', 'n_found', 'medoid_mean_dice')},
                          'needs_visual_check': cerebellum_needs_check(cereb)},  # also for a cerebellum made before
           'qc_figure': str(png), 'software': environment_info()}
    (out_dir / f'{prefix}_pipeline_qc.json').write_text(json.dumps(out, indent=2, default=str))
    return out


def pipeline_qc_job_script(out_dir, prefix, setup='', xfm_root=None):
    """Write, without submitting, the job script of pipeline_qc of one run: <out_dir>/log/<prefix>_pipeline_qc.sh (job
    <number>_qc, PIPELINE_QC_JOB; output <prefix>_pipeline_qc.out); it runs `python neonorm_eval.py --pipeline_qc
    <out_dir> --prefix <prefix>` (and --xfm_root). Returns {'prefix', 'out_dir', 'script', 'log'}."""
    out_dir = Path(out_dir)
    cmd = (['python', Path(__file__).resolve(), '--pipeline_qc', out_dir, '--prefix', prefix] +
           (['--xfm_root', xfm_root] if xfm_root else []))
    sh = _job_script(f"{prefix.replace('sub-', '')}_qc", f'{prefix}_pipeline_qc', out_dir / 'log', [cmd], setup,
                     **PIPELINE_QC_JOB)
    return {'prefix': prefix, 'out_dir': str(out_dir), 'script': str(sh),
            'log': str(out_dir / 'log' / f'{prefix}_pipeline_qc.out')}


def pipeline_qc(out_dir, prefix=None, xfm_root=None, use_slurm=True, local_parallel=1, setup=None):
    """The QC of the whole pipeline of one scan at MNI (_pipeline_qc: SUITPy cerebellum, brain mask and cerebellum to
    MNI, the values at MNI, the QC figure) as one job, as neonorm.pipeline: use_slurm True (default) a Slurm job, False
    a job on this computer (local_parallel at a time); setup: default source $NEONORM_ENV_FILE. Returns at once; for a
    dataset call it once per scan. out_dir: the folder of the scan (that of pipeline); prefix: default the only run
    there. Checked before the job: the pipeline has finished (pipeline_stem_json). Script and log
    <out_dir>/log/<prefix>_pipeline_qc.sh / .out. Returns {'prefix', 'job_id', 'script', 'log', ...}."""
    out_dir = Path(out_dir)
    prefix = prefix or only_prefix(out_dir)
    if pipeline_stem_json(out_dir, prefix) is None:
        raise FileNotFoundError(f'{prefix}: no output of the pipeline at MNI in {out_dir} yet: the pipeline job is still '
                                f'running or failed; see its log {out_dir / "log" / (prefix + "_pipeline.out")}')
    return neonorm._submit_one(pipeline_qc_job_script(out_dir, prefix, neonorm._setup(setup), xfm_root), use_slurm,
                               local_parallel)


def mni_qc_expected(g, age_months):
    """The value of a check expected at age_months in a group of the MNI QC reference (g: a row of MNI_QC_REFERENCE):
    its median at age_ref_months plus its age trend (slope_per_month), the age clipped to the ages of the scans of the
    group (age_fit_min_months, age_fit_max_months)."""
    a = min(max(age_months, g['age_fit_min_months']), g['age_fit_max_months'])
    return g['median'] + g['slope_per_month'] * (a - g['age_ref_months'])


def mni_qc_flags(rows, reference=MNI_QC_REFERENCE):
    """Flags of the QC at MNI (pipeline_qc) of new scans against the scans of this project at MNI by the way of the
    pipeline (reference, MNI_QC_REFERENCE; frozen, so a flag does not depend on the other scans of the dataset), as
    direct_qc_flags, with the age groups of the reference (avgsubj: 0-3, 3-6 months; direct: 6-12, 12-24, 24-96, 96+
    months; within each a linear age trend, mni_qc_expected). rows: DataFrame, one row per scan, with age_months, way, the values of mni_metrics (t1_corr,
    brain_hd95, brain_log10_hd95, cerebellum_hd95, cerebellum_log10_hd95) and cerebellum_check (needs_visual_check of
    brain_to_cerebellum). A scan is flagged (to look at its QC figure, not failed) if
      - a check is an outlier: robust z = (value - expected) / scale beyond REVIEW_Z in the worse direction (T1 r: z <
        -REVIEW_Z; log10 HD95: z > REVIEW_Z), expected: the value of the group at the age of the scan
        (mni_qc_expected); an HD95 also at least HD95_MIN_EXCESS_MM['MNI'] above the expected HD95 (3 voxels); a
        missing value is flagged;
      - its cerebellum needs a look (cerebellum_check: the SUITPy runs disagree or found none; then the cerebellum
        values may be wrong, not the registration);
      - no reference group.
    Returns a copy of rows with z_<check>, flags (one text per flag) and flagged."""
    ref = pd.read_csv(reference, sep='\t')
    out = rows.copy().reset_index(drop=True)
    z = {c: np.full(len(out), np.nan) for c in DIRECT_QC_CHECKS}
    flags = [[] for _ in range(len(out))]
    for i, r in out.iterrows():
        for c, sign in DIRECT_QC_CHECKS.items():
            g = ref[(ref['metric'] == c) & (ref['age_min_months'] <= r['age_months']) & (r['age_months'] < ref['age_max_months'])]
            if g.empty:
                flags[i].append(f'{c}: no reference group')
                continue
            g = g.iloc[0]
            expected = mni_qc_expected(g, r['age_months'])
            z[c][i] = (r[c] - expected) / g['scale']
            if c == 't1_corr':
                far, text = True, f"T1 r {r[c]:.3f}"
            else:
                mm = r[c.replace('log10_', '')]
                far = not mm - 10 ** expected < HD95_MIN_EXCESS_MM['MNI']  # NaN: flagged
                text = f"{c.split('_')[0]} HD95 {mm:.1f} mm"
            if not sign * z[c][i] <= REVIEW_Z and far:
                flags[i].append(f"{text} (reference median {10 ** expected if c != 't1_corr' else expected:.3g} at "
                                f"{r['age_months']:.1f} months: {g['way']}, {g['age_min_months']:g}-"
                                f"{g['age_max_months']:g} months with its age trend, n {g['n']:g}; z {z[c][i]:+.1f}, "
                                f"{'lower' if sign < 0 else 'higher'} = worse)")
        check = r.get('cerebellum_check')
        if check is None or pd.isna(check) or bool(check):
            flags[i].append('cerebellum of the scan: the SUITPy runs disagree or found none (its figure: '
                            'cerebellum_suitpy/<prefix>_cerebellum_suitpy_from-brain-N4_qc.png)')
    for c in DIRECT_QC_CHECKS:
        out[f'z_{c}'] = z[c]
    out['flags'] = [' | '.join(f) for f in flags]
    out['flagged'] = [bool(f) for f in flags]
    return out


MNI_QC_PLOT = {  # the checks of mni_qc_flags, in this order -> panel title (what the metric means), y label (the metric)
    'brain_log10_hd95': ('Brain boundary error', 'HD95 (mm, log scale)'),
    'cerebellum_log10_hd95': ('Cerebellum boundary error', 'HD95 (mm, log scale)'),
    't1_corr': ('Overall structural alignment', 'T1 correlation (r)'),
}


def plot_mni_qc_by_age(rows, values=MNI_QC_VALUES, max_labels=None):
    """The values at MNI of new scans by age, among those of the project, as plot_direct_qc_by_age: faint grey dots
    the scans of the project (values, MNI_QC_VALUES: below 6 months avgsubj, from 6 months direct), the new ones
    flagged (mni_qc_flags) in red (with their prefix; in the panel of the check that flagged it also the reason), the
    others in blue; a dotted line where the way changes (6 months: avgsubj | direct). x: age groups (BCP template
    months, then 8-18Y), each scan at its real age. One panel per row for each check of the flags (MNI_QC_PLOT: brain
    HD95, cerebellum HD95, T1 r; Dice and folding not shown, they are in <prefix>_pipeline_qc.json). rows: the output of
    mni_qc_flags (prefix, age_months, the metrics, flagged, flags, z_<check>). max_labels: the flagged scans get their
    labels only if there are at most this many (None: always; many labels at one age cannot be read). Returns the
    figure."""
    import matplotlib.pyplot as plt
    show_labels = max_labels is None or int(rows['flagged'].sum()) <= max_labels
    d = pd.concat([pd.read_csv(values, sep='\t').assign(new=False), rows.assign(new=True)], ignore_index=True)
    groups, x = _qc_age_x(list(d['age_months']) + [neonorm.AVGSUBJ_BELOW_MONTHS])
    d['x'], switch = x[:-1], x[-1]
    new_style = {False: ('tpl2tpl', 0.55, 'ok'), True: ('avgsubj', 1.0, 'flagged')}
    mm = 1 / 25.4
    rc = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
          'pdf.fonttype': 42, 'font.size': 6, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
          'ytick.major.width': 0.6, 'xtick.major.size': 2, 'ytick.major.size': 2, 'xtick.labelsize': 5,
          'ytick.labelsize': 6, 'axes.labelsize': 6}
    n_col = 1
    n_row = len(MNI_QC_PLOT)
    with plt.rc_context(rc):
        fig, axes = plt.subplots(n_row, n_col, figsize=(183 * mm, 45 * mm * n_row), sharex=True, squeeze=False,
                                 dpi=200)  # sharp in a notebook (the small print fonts of a 183 mm figure)
        for ax, (k, (title, label)) in zip(axes.flat, MNI_QC_PLOT.items()):
            v = d[d[k].notna() & np.isfinite(d[k].astype(float))]
            p = v[~v['new']]
            ax.scatter(p['x'], p[k], s=2.5, color=WAY_COLORS['direct'], alpha=0.35, linewidths=0, zorder=1, label='Ref')
            for flagged, (way, alpha, text) in new_style.items():
                n = v[v['new'] & (v['flagged'] == flagged)]
                ax.scatter(n['x'], n[k], s=14, color=WAY_COLORS[way], alpha=alpha, edgecolors='white', linewidths=0.3,
                           zorder=3 + flagged, label=text)
                for r in n.itertuples() if flagged and show_labels else []:  # the flagged ones: prefix, here the reason too
                    ax.annotate(r.prefix + _flag_reason(r.flags, k, getattr(r, f'z_{k}', np.nan)), (r.x, getattr(r, k)),
                                xytext=(3, 2), textcoords='offset points', fontsize=5, color=WAY_COLORS[way], zorder=5)
            ax.axvline(switch, color='k', ls=':', lw=0.6, zorder=0)
            if 'hd95' in k:  # log10 mm; ticks labelled in mm
                hd95_mm_axis(ax)
            ax.set_title(title, fontsize=7, pad=4)
            ax.set_ylabel(label)
            ax.spines[['top', 'right']].set_visible(False)
        axes.flat[0].text(switch, 1.0, ' avgsubj | direct', transform=axes.flat[0].get_xaxis_transform(), fontsize=5,
                          ha='center', va='bottom')
        for ax in axes[-1]:
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels(groups, fontsize=4.2)
            ax.set_xlim(-0.6, len(groups) - 0.4)
            ax.set_xlabel('Age group')
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=6,
                   markerscale=1.5)
        fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=0.8)
    return fig


SCAN_QC_COLORS = {'MNI brain': 'red', 'MNI cerebellum': 'lime', 'brain mask of the scan': 'yellow',
                  'cerebellum of the scan': 'dodgerblue'}
SCAN_QC_REASONS = {'T1 r': 'T1r', 'brain HD95': 'brainHD95', 'cerebellum HD95': 'cerebellumHD95',
                   'cerebellum of the scan': 'cerebellum_check'}  # the reasons of mni_qc_flags, short (folder names)


def scan_qc_reasons(flags):
    """The checks that flagged a scan (flags of mni_qc_flags), short (SCAN_QC_REASONS) and joined with '+'; '' if none."""
    items = [f for f in str(flags or '').split(' | ') if f]
    found = [short for text, short in SCAN_QC_REASONS.items() if any(f.startswith(text) for f in items)]
    return '+'.join(found) or ('other' if items else '')


def scan_qc_figure(out_dir, prefix, flags='', info='', png=None, mni_dir=None):
    """The QC figure of one scan after pipeline_qc, from the source image to MNI: 3 x 4 panels, columns the source T1
    (inputs of <prefix>_preprocess.json), the T1 brain after N4 (step 1; the cerebellum of the scan in blue), the MNI
    T1 (brain outline red, cerebellum shaded green, as Figure 1 b, c) and the T1 at MNI (the MNI outlines, the brain
    mask of step 1 in yellow and the cerebellum of the scan in blue, both moved to MNI); rows sagittal through the centre of the brain, coronal and
    axial through the centre of the cerebellum. Text: 1. prefix (info: more, e.g. the dataset), age and the way to MNI;
    2. the flags (mni_qc_flags, red); 3. the QC values. The brain mask of step 1 keeps the CSF around the brain, the MNI
    mask does not: a rim of CSF between yellow and red is expected. png: saved there and closed (returns png); else
    returns the figure."""
    import textwrap
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    out_dir, views = Path(out_dir), ['sagittal', 'coronal', 'axial']
    q = json.loads((out_dir / f'{prefix}_pipeline_qc.json').read_text())
    source_t1 = json.loads((out_dir / f'{prefix}_preprocess.json').read_text())['inputs']['t1']
    at_mni = lambda suffix: q['qc_figure'].replace('_qc.png', suffix)
    mni = mni_template(mni_dir)

    def load(f):  # data in RAS (float32), voxel sizes, affine
        im = nib.as_closest_canonical(nib.load(f))
        return im.get_fdata(dtype=np.float32).squeeze(), np.array(im.header.get_zooms()[:3]), im.affine

    def center(f):  # centre of mass of a mask (> 0), mm; None if missing or empty
        if not f or not Path(f).exists():
            return None
        a, _, aff = load(f)
        ijk = np.argwhere(a > 0)
        return (aff @ np.r_[ijk.mean(0), 1])[:3] if len(ijk) else None

    def show(ax, img, contours, view, point):  # one slice through the point (mm), with the contours [(mask, colour)]
        # (the MNI cerebellum shaded below the outlines, as Figure 1 b, c and registration_qc_figure)
        a, z, aff = img
        ijk = np.clip(np.round(np.linalg.inv(aff) @ np.r_[point, 1])[:3].astype(int), 0, np.array(a.shape) - 1)
        axis = views.index(view)
        cut = lambda v: np.rot90(np.take(v, ijk[axis], axis=axis))  # superior / anterior up
        rest = [d for d in range(3) if d != axis]
        v = a[a > 0]
        lo, hi = np.percentile(v, [1, 99.5]) if v.size else (0, 1)
        ax.imshow(cut(a), cmap='gray', vmin=lo, vmax=hi, aspect=z[rest[1]] / z[rest[0]], interpolation='none')
        for (m, _, _), color in contours:
            s = cut(m) > 0
            if s.any() and color == c['MNI cerebellum']:
                ax.contourf(s.astype(float), levels=[0.5, 1.5], colors=color, alpha=QC_CEREB_ALPHA)
        for (m, _, _), color in contours:
            s = cut(m) > 0
            if s.any():
                ax.contour(s, levels=[0.5], colors=color,
                           linewidths=0.5 if color == c['MNI cerebellum'] else 0.8)
        ax.set_xticks([])
        ax.set_yticks([])

    c = SCAN_QC_COLORS
    native_cereb = brain_cerebellum_files(out_dir, prefix)['dseg']
    brain_c, cereb_c = center(out_dir / f'{prefix}_T1w_brain_mask.nii.gz'), center(native_cereb)
    native_pt = np.r_[brain_c[0], (cereb_c if cereb_c is not None else brain_c)[1:]]
    mni_pt = np.r_[center(mni['mask'])[0], (center(mni['cerebellum']) if mni['cerebellum'] else center(mni['mask']))[1:]]
    mni_outlines = [(load(mni['mask']), c['MNI brain'])] + (
        [(load(mni['cerebellum']), c['MNI cerebellum'])] if mni['cerebellum'] else [])
    scan_at_mni = [(load(f), color) for f, color in ((at_mni('_brain_mask.nii.gz'), c['brain mask of the scan']),
                                                      (q['cerebellum'].get('dseg'), c['cerebellum of the scan']))
                   if f and Path(f).exists()]
    columns = [('T1 (source image)', load(source_t1), [], native_pt),
               ('T1 brain after N4 (step 1)', load(out_dir / f'{prefix}_T1w_brain_n4.nii.gz'),
                [(load(native_cereb), c['cerebellum of the scan'])] if native_cereb.exists() else [], native_pt),
               ('MNI T1', load(mni['t1']), mni_outlines, mni_pt),
               ('T1 at MNI (warped)', load(at_mni('_T1w.nii.gz')), mni_outlines + scan_at_mni, mni_pt)]

    m, path = q['metrics'], list(q.get('path') or [])
    way = f"{q['way']}: " + ' -> '.join(['scan'] + path + ['MNI'])
    lines = [f"{prefix}{f' ({info})' if info else ''}  |  age {q['age_months']:.2f} months  |  {way}"]
    items = [f for f in str(flags or '').split(' | ') if f]
    lines += textwrap.wrap('Flags: ' + '; '.join(items), 190) if items else ['Not flagged']
    lines += [f"T1 r {m['t1_corr']:.3f}  |  brain Dice {m['brain_dice']:.3f}, HD95 {m['brain_hd95']:.1f} mm  |  "
              f"cerebellum Dice {m['cerebellum_dice']:.3f}, HD95 {m['cerebellum_hd95']:.1f} mm  |  "
              f"logJD mean {m['logjd_mean']:.2f}, min {m['logjd_min']:.2f}, folded {m['logjd_fold_pct']:.2f}%  |  "
              f"cerebellum of the scan to check: {'yes' if q['cerebellum'].get('needs_visual_check') else 'no'}"]

    height = 10.5 + 0.2 * len(lines)  # inches: the panels, and 0.2 in for each line of text
    fig, axes = plt.subplots(3, 4, figsize=(14, height), dpi=100)
    for j, (title, img, cont, pt) in enumerate(columns):
        for v, view in enumerate(views):
            show(axes[v, j], img, cont, view, pt)
        axes[0, j].set_title(title, fontsize=10)
    for v, view in enumerate(views):
        axes[v, 0].set_ylabel(view, fontsize=10)
    for k, line in enumerate(lines):
        fig.text(0.01, 1 - (0.1 + 0.2 * k) / height, line, fontsize=9, va='top', weight='bold' if k == 0 else 'normal',
                 color='firebrick' if 0 < k < len(lines) - 1 and items else 'black')
    fig.legend([plt.Rectangle((0, 0), 1, 1, fc=x, alpha=QC_CEREB_ALPHA, ec=x) if k == 'MNI cerebellum'
                else Line2D([], [], color=x, lw=1.5) for k, x in c.items()], list(c), loc='lower center', ncol=len(c),
               frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.03, right=0.99, bottom=0.04, top=1 - (0.45 + 0.2 * len(lines)) / height, wspace=0.03,
                        hspace=0.06)
    if png is None:
        return fig
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=100)
    plt.close(fig)
    return Path(png)


def main():
    p = argparse.ArgumentParser(description='neonorm_eval: the QC of the pipeline of one scan at MNI (--pipeline_qc) '
                                            'or the QC of the registrations of step 2 (--direct_norm_qc, the notebooks)')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--pipeline_qc', metavar='OUT_DIR', help='the QC of the whole pipeline at MNI of the scan folder')
    g.add_argument('--direct_norm_qc', metavar='NORMALIZE_JSON',
                   help='the QC of steps 1-2, of <out_dir>/<prefix>_direct_normalize.json')
    p.add_argument('--prefix', help='--pipeline_qc: the prefix of the run (default: the only run in OUT_DIR)')
    p.add_argument('--xfm_root', help='--pipeline_qc: the template steps of the avgsubj warp (default neonorm.XFM_ROOT)')
    p.add_argument('--threads', type=int, help='CPU threads (sets NEONORM_NTHREADS)')
    a = p.parse_args()
    neonorm.SHOW_TOOL_OUTPUT = True  # command line (e.g. a Slurm job): the full output of every tool goes to the log
    if a.threads:
        os.environ['NEONORM_NTHREADS'] = str(a.threads)
    if a.pipeline_qc:
        q = _pipeline_qc(a.pipeline_qc, a.prefix or only_prefix(a.pipeline_qc), a.xfm_root)
        _section('done: --pipeline_qc')
        print(json.dumps({k: q[k] for k in ('prefix', 'age_months', 'way', 'metrics', 'cerebellum', 'qc_figure')},
                         indent=2, default=str))
        return
    q = direct_norm_qc(a.direct_norm_qc)
    _section('done: --direct_norm_qc')
    print(json.dumps({'cerebellum': q['t1_cerebellum'], 'needs_visual_check': q['needs_visual_check'],
                      'qc': {name: {k: v for k, v in x.items() if k != 'qc_figure'} for name, x in q['qc'].items()}},
                     indent=2, default=str))


if __name__ == '__main__':
    main()
