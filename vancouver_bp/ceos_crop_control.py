"""Locate CDdata1 in the textbook CEOS data and measure the effect of its range cut.

Run from any directory with Python, NumPy, SciPy and Matplotlib. The default
inputs are CDdata1.mat and vancouver_bp/data/dat_01.001. An optional
--agc-reference MAT cross-checks every pulse against the UBC attenuation table.
"""
import argparse
import binascii
import hashlib
import json
import mmap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy import fft, signal
from scipy.io import loadmat

from ceos_vancouver import VancouverCEOS
from range_crop_audit import ROOT, RESULTS, OUT, OS, energy, matched_filter

MIRROR = ("https://github.com/highskyno1/Appendix-CD-of-Digital-Processing-of-"
          "Synthetic-Aperture-Radar-Data/tree/8a4e7d3211e5db0b6666f5eeee371c8a4e1a5889/CD_data")
UBC_READER = "https://sar.ece.ubc.ca/SAR_Book/"
PUBLISHER = "https://us.artechhouse.com/mobile/Digital-Processing-of-Synthetic-Aperture-Radar-Data-P1549.aspx"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def locate(ceos, raw):
    # UBC decoding is 2 * signed_four_bit_code + 1, with I,Q alternating.
    tests = []
    with ceos.path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for i in (0, len(raw)//2, len(raw)-1):
            block = raw[i,:128]
            iq = np.column_stack((block.real, block.imag)).astype("int16")
            needle = (((iq - 1)//2) & 15).astype('uint8').tobytes()
            pos = data.find(needle)
            if pos < 0 or data.find(needle, pos+1) >= 0:
                raise ValueError("No unique 128-complex-sample signature for MAT row %d" % i)
            line = int(np.searchsorted(ceos.echo, pos, side="right") - 1)
            delta = int(pos-ceos.echo[line])
            if line < 0 or delta % 2 or not 0 <= delta < 2*ceos.cells:
                raise ValueError("Signature outside CEOS complex echo cells")
            tests.append(dict(local_row_0based=i, ceos_line_0based=line,
                              ceos_cell_0based=delta//2))
    first, cell = tests[0]["ceos_line_0based"], tests[0]["ceos_cell_0based"]
    if any(t["ceos_line_0based"] != first+t["local_row_0based"] or
           t["ceos_cell_0based"] != cell for t in tests):
        raise ValueError("CEOS probe matches do not identify a contiguous rectangle")
    return first, cell, tests


def compare(ceos, raw, first, cell, history):
    n, nr = raw.shape
    p = history["metadata"]["parameters"]
    fs = p["sample_rate_hz"]
    length = round(p["pulse_duration_s"]*fs)
    left, right = length//2, length-1-length//2
    t = (np.arange(length) - left)/fs
    ref = np.exp(1j*np.pi*p['chirp_rate_hz_s']*t*t) * signal.windows.hamming(length, sym=False)
    kernel = ref[::-1].conj()
    full_fft = fft.next_fast_len(ceos.cells+length-1)
    local_fft = fft.next_fast_len(nr+length-1)
    ref_power, err_power = np.zeros((2, OS*nr))
    unequal = 0
    max_difference = 0.
    for row in range(0, n, 16):
        stop = min(row+16, n)
        full = ceos.read(first+row, first+stop, agc=False).astype('complex128')
        subset = full[:,cell:cell+nr]
        unequal += int(np.count_nonzero(subset != raw[row:stop]))
        max_difference = max(max_difference, float(np.max(abs(subset-raw[row:stop]))))
        truth = matched_filter(full, kernel, full_fft, right, OS)[:,cell*OS:(cell+nr)*OS]
        cut = matched_filter(raw[row:stop], kernel, local_fft, right, OS)
        ref_power += energy(truth)
        err_power += energy(cut-truth)
    if unequal:
        raise ValueError("Local MAT and corresponding decoded CEOS crop differ")
    return dict(compared_complex_samples=int(raw.size), unequal_complex_samples=unequal,
                maximum_complex_difference=max_difference), ref_power, err_power


def summarize(ref_power, err_power, geometry, k, support):
    ranges = {"near_partial": [0, support[0]-1/OS],
              "complete_reference": support,
              "far_partial": [support[1]+1/OS, k[-1]],
              "all_final_scene_paths_enclosure": [geometry['scene']['raw_bin_min'],
                                                  geometry['scene']['raw_bin_max']]}
    result = {}
    for name, (lo, hi) in ranges.items():
        mask = (k >= lo) & (k <= hi)
        stats = {}
        for label, select in (('native_centres',mask & (k == np.floor(k))),('all_4x_centres',mask)):
            stats[label] = float(np.sqrt(err_power[select].sum()/ref_power[select].sum()))
        result[name] = dict(local_k_interval=[float(lo),float(hi)], relative_complex_l2=stats)
    return result


def agc_summary(ceos, first, stop, agc_reference):
    att = ceos.attenuation_db
    selected = att[first:stop]
    values, counts = np.unique(selected, return_counts=True)
    result = dict(full_cd_min_max_db=[int(att.min()), int(att.max())],
                  crop_min_max_db=[int(selected.min()),int(selected.max())],
                  crop_histogram_pulses={str(a):int(b) for a,b in zip(values,counts)},
                  crop_mean_db=float(selected.mean()),
                  ubc_crop_amplitude_gain_min_max=(1.5*10**(np.array([selected.min(),
                       selected.max()], dtype=float)/20)).tolist())
    if agc_reference:
        reference = loadmat(agc_reference)['nom_attenuation'].ravel()
        if len(reference) != len(att):
            raise ValueError("Official AGC table has unexpected length")
        result['official_table_check'] = dict(file=agc_reference.name, sha256=sha256(agc_reference),
            ubc_reader_archive=UBC_READER+'CD_Programs.zip', compared_lines=len(reference),
            full_cd_unequal=int(np.count_nonzero(reference != att)),
            crop_compared_lines=stop-first, crop_unequal=int(np.count_nonzero(reference[first:stop] != selected)))
    return result


def plot(ceos, first, cell, shape, k, support, ref_power, err_power, geometry):
    nr = shape[1]
    fig,ax = plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    ax[0,0].add_patch(Rectangle((cell+1,first+1),nr,shape[0],color="#bd5818",alpha=.8))
    ax[0,0].set(xlim=(0,ceos.cells),ylim=(ceos.lines,0),xlabel="CEOS range cell (one-based)",
                ylabel="CEOS azimuth line (one-based)",title="Exact location of the local MAT")
    ax[0,0].annotate(f"{shape[0]:,} × {nr:,}\ncomplex samples", (cell+nr+250,first+shape[0]/2),
                     va="center")
    select = np.flatnonzero(k == np.floor(k))
    ax[0,1].plot(k[select],10*np.log10(np.maximum(err_power[select]/ref_power[select],1e-10)),
                 label="Native integer centres", lw=1)
    hn = select + OS//2
    ax[0,1].plot(k[hn],10*np.log10(np.maximum(err_power[hn]/ref_power[hn],1e-10)),
                 label="Half-sample centres", lw=.9)
    ax[0,1].axvspan(geometry['scene']['raw_bin_min'],geometry['scene']['raw_bin_max'],
                    color="#8cb9cb",alpha=.2,label="Final scene paths")
    for edge in support: ax[0,1].axvline(edge,color="#bd5818",ls="--",lw=1)
    ax[0,1].set(xlabel="Local range cell (zero-based)",ylabel="Complex error / CEOS power (dB)",
                title="Compression with 3,200 versus 9,288 cells")
    ax[0,1].set_yticks([-100,-75,-50,-25,0],['≤−100','−75','−50','−25','0'])
    ax[0,1].legend(loc="lower right",fontsize=8)
    all_lines = np.arange(ceos.lines)+1
    ax[1,0].plot(all_lines,ceos.attenuation_db,color="#497b89",lw=.45)
    ax[1,0].axvspan(first+1,first+shape[0],color="#bd5818",alpha=.28)
    ax[1,0].set(xlabel="CEOS azimuth line (one-based)",ylabel="Receiver attenuation (dB)",
                title="Recorded AGC over the entire acquisition")
    ax[1,1].plot(all_lines[first:first+shape[0]],ceos.attenuation_db[first:first+shape[0]],
                 color="#bd5818",lw=.8)
    ax[1,1].set(xlabel="CEOS azimuth line (one-based)",ylabel="Receiver attenuation (dB)",
                title="Recorded AGC over the matched aperture")
    fig.savefig(OUT/"ceos_crop_control.png",dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ceos',type=Path,default=RESULTS.parent/'data/dat_01.001')
    parser.add_argument('--mat',type=Path,default=ROOT/'CDdata1.mat')
    default_table = RESULTS.parent/'data/AGC_attenuation_values.mat'
    parser.add_argument('--agc-reference',type=Path,default=default_table if default_table.is_file() else None)
    opts = parser.parse_args()
    history = json.loads((RESULTS/'target_metrics.json').read_text())
    earlier = json.loads((OUT/'range_crop_audit.json').read_text())
    mat_sha = sha256(opts.mat)
    if mat_sha != earlier['input_sha256'] or mat_sha != history['metadata']['raw_sha256']:
        raise ValueError("The local MAT differs from the one used to define the historical scene grid")
    ceos = VancouverCEOS(opts.ceos)
    raw = loadmat(opts.mat,variable_names=["data"])["data"].astype('complex128')
    first,cell,tests = locate(ceos, raw)
    equality, ref_power, err_power = compare(ceos, raw, first, cell, history)
    n,nr = raw.shape
    k = np.arange(nr*OS)/OS
    support = earlier['filter']['full_support_inclusive_raw_bins']
    geo = earlier['geometry']
    result = dict(source=dict(textbook_reader=UBC_READER, publisher=PUBLISHER, mirror=MIRROR,
        zip_member="CD_data/scene01/DAT_01.001", ceos_bytes=opts.ceos.stat().st_size,
        ceos_sha256=sha256(opts.ceos), ceos_crc32=f'{binascii.crc32(ceos.raw):08x}',
        mat_sha256=mat_sha, documented_ceos_shape=[ceos.lines,ceos.cells]),
        rectangle=dict(azimuth_lines_one_based_inclusive=[first+1,first+n],
            range_cells_one_based_inclusive=[cell+1,cell+nr],
            extra_first_cell_slant_range_offset_m=cell*geo['range_sample_spacing_m'],
            exact_search_probes=tests, **equality), agc=agc_summary(ceos,first,first+n,opts.agc_reference),
        compression=dict(reference="Same pulses and analytic Hamming chirp, 9288 cells; no AGC on either input.",
            numerator="L2 norm of crop compression minus CEOS compression on common complex samples.",
            denominator="L2 norm of the CEOS compression on those same complex samples.",
            comparison=summarize(ref_power,err_power,geo,k,support)))
    (OUT/"ceos_crop_control.json").write_text(json.dumps(result,indent=2)+"\n")
    plot(ceos,first,cell,raw.shape,k,support,ref_power,err_power,geo)


if __name__ == "__main__":
    main()
