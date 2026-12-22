"""Audit range support and FFT boundary effects on CDdata1, using complex I/Q on CPU."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import fft, signal
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "vancouver_bp/results"
OUT = RESULTS / "crop_audit"
C = 299792458.
OS = 4


def matched_filter(raw, kernel, nfft, offset, oversampling=1, periodic=False):
    """Aligned complex correlation, with raw sample k naming the received chirp centre."""
    result = fft.ifft(fft.fft(raw, nfft, axis=1) * fft.fft(kernel, nfft), axis=1)
    if oversampling > 1:
        result = signal.resample(result, oversampling*nfft, axis=1)
    columns = (np.arange(raw.shape[1]*oversampling) + offset*oversampling)
    if periodic:
        columns %= result.shape[1]
    return result[:, columns]


def energy(z):
    return (z.real*z.real + z.imag*z.imag).sum(axis=0, dtype=np.float64)


def relative_by_region(error, reference, masks):
    return {name: float(np.sqrt(error[mask].sum()/reference[mask].sum()))
            for name, mask in masks.items()}


def audit_filter(raw, ref):
    na, nr = raw.shape
    length = len(ref)
    left, right = length//2, length-1-length//2
    kernel = ref[::-1].conj()
    nfft = fft.next_fast_len(nr+length-1)
    k = np.arange(nr)
    interior = (left <= k) & (k <= nr-1-right)
    masks = {"full_reference": interior, "near_partial": k < left,
             "far_partial": k > nr-1-right}
    # Cut 400 actual samples from each end; the full MAT is ground truth for this artificial cut.
    cut = 400
    short_k = k[cut:-cut]-cut
    short_interior = (short_k >= left) & (short_k <= len(short_k)-1-right)
    rc_power, wrap_power, pad_power, half_ref = np.zeros((4, nr))
    cut_power, cut_error = np.zeros((2, nr-2*cut))
    nfour = 1024
    psd = np.zeros(nfour)
    direct_max_rel = 0.
    for first in range(0, na, 32):
        block = raw[first:first+32]
        base = matched_filter(block, kernel, nfft, right, OS)
        wrap = matched_filter(block, kernel, nr, right, periodic=True)
        longer = matched_filter(block, kernel, 2*nfft, right, OS)
        native = base[:, ::OS]
        rc_power += energy(native)
        wrap_power += energy(wrap-native)
        # Half-sample points stress the interpolant; JSON states their coordinate explicitly.
        half = base[:, OS//2::OS]
        half_ref += energy(half)
        pad_power += energy(longer[:, OS//2::OS]-half)
        short = block[:, cut:-cut]
        cut_rc = matched_filter(short, kernel, fft.next_fast_len(short.shape[1]+length-1), right)
        cut_power += energy(native[:, cut:-cut])
        cut_error += energy(cut_rc-native[:, cut:-cut])
        if first == 0:
            for idx in (0, left, nr//2, nr-1-right, nr-1):
                lo, hi = max(0, idx-left), min(nr, idx+right+1)
                exact = block[:, lo:hi] @ ref[lo-idx+left:hi-idx+left].conj()
                direct_max_rel = max(direct_max_rel,
                    float(np.max(abs(exact-native[:,idx]))/np.max(abs(exact))))
        # Periodic Hann Welch spectra with 50% overlap; keep fast-time complex two-sided bins.
        segments = np.lib.stride_tricks.sliding_window_view(block, nfour, axis=1)[:,::nfour//2,:]
        psd += np.sum(abs(fft.fft(segments*signal.windows.hann(nfour, sym=False), axis=-1))**2,
                      axis=(0,1))
    interior_half = (k+0.5 >= left) & (k+0.5 <= nr-1-right)
    half_masks = {"full_reference": interior_half, "near_partial": k+.5 < left,
                  "far_partial": k+.5 > nr-1-right}
    metrics = dict(reference_samples=length, left_lags=left, right_lags=right,
        full_support_inclusive_raw_bins=[left, nr-1-right],
        full_support_bin_count=int(interior.sum()), full_support_fraction=float(interior.mean()),
        linear_fft_length=nfft, default_vs_direct_max_relative_error=direct_max_rel,
        circular_vs_linear_relative_l2_at_integer_centres=relative_by_region(wrap_power, rc_power, masks),
        doubled_fft_vs_default_linear_relative_l2_at_half_sample_centres=relative_by_region(
            pad_power, half_ref, half_masks),
        controlled_recrop=dict(kept_original_bins_inclusive=[cut,nr-cut-1],
            relative_l2_vs_full_mat_same_centres=relative_by_region(cut_error, cut_power,
                {"full_reference": short_interior, "near_partial": short_k < left,
                 "far_partial": short_k > len(short_k)-1-right})))
    return metrics, rc_power, wrap_power, cut_power, cut_error, fft.fftshift(psd)


def geometry_audit(history, na, valid_bins):
    meta = history["metadata"]
    p = meta["parameters"]
    fs = p["sample_rate_hz"]
    origin = C*p["first_sample_time_s"]/2
    dr = C/(2*fs)
    y = (np.arange(na)-(na-1)/2)*p["equivalent_speed_m_s"]/p["prf_hz"]
    def track(r, u):
        return (np.sqrt(r*r-2*r*u*y+y*y)-origin)/dr

    def describe(lo, hi):
        return dict(raw_bin_min=float(lo.min()), raw_bin_max=float(hi.max()),
            near_full_support_clearance_m=float((lo.min()-valid_bins[0])*dr),
            far_full_support_clearance_m=float((valid_bins[1]-hi.max())*dr),
            pulses_with_complete_reference=int(np.sum((lo >= valid_bins[0]) & (hi <= valid_bins[1]))))
    r0, r1, u0, u1 = history["scene"]["extent"]
    # Distance is monotone in r on this extent; extrema in u occur at its endpoints at each pulse.
    corners = np.array([track(r,u) for r in (r0,r1) for u in (u0,u1)])
    bounds = [corners.min(axis=0), corners.max(axis=0)]
    scene = describe(*bounds)
    scene.update(extent_requested_r_m_u=[r0, r1, u0, u1],
                 stored_scene_shape=history["scene"]["bp_timing"]["shape"],
                 conservative_four_point_lookup_margin_m=min(
                     scene['near_full_support_clearance_m'], scene['far_full_support_clearance_m'])
                     - 2*meta['compressed_spacing_m'])
    targets, tracks = {}, {}
    for row in history["targets"]:
        center = row["center"]
        path = track(center["r_m"], center["u"])
        tracks[row["id"]] = path
        targets[row["id"]] = dict(describe(path, path), center=center,
                                   range_migration_m=float(np.ptp(path)*dr))
    return dict(range_sample_spacing_m=dr, bin0_chirp_centre_slant_range_assumed_m=origin,
        single_pri_slant_range_period_m=C/(2*p['prf_hz']),
        valid_slant_range_m=[origin+i*dr for i in valid_bins], aperture_length_m=float(np.ptp(y)),
        pulses=na, scene=scene, targets=targets), bounds, tracks


def render(rc_power, wrap_power, cut_power, cut_error, freq, psd, bandwidth, edges, bounds, tracks):
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    k = np.arange(len(rc_power))
    display_floor = 1e-10
    ax[0,0].plot(k, 10*np.log10(np.maximum(wrap_power/rc_power, display_floor)), lw=1)
    ax[0,0].set(xlabel="Centre bin in original MAT", ylabel="Error / linear output (dB)",
                title="Circular versus linear compression")
    ax[0,1].plot(k[400:-400], 10*np.log10(np.maximum(cut_error/cut_power, display_floor)), lw=1)
    ax[0,1].set(xlabel="Centre bin in original MAT", ylabel="Error / original output (dB)",
                title="Deliberately removing 400 bins per edge")
    for panel in ax[0]:
        panel.set_ylim(-105, 25)
        panel.set_yticks([-100,-75,-50,-25,0,25], ['≤−100','−75','−50','−25','0','25'])
    for edge in edges:
        ax[0,0].axvline(edge, color="#bd5818", ls="--", lw=1)
    for edge in (edges[0]+400, edges[1]-400):
        ax[0,1].axvline(edge, color="#bd5818", ls="--", lw=1)
    ax[1,0].fill_between(np.arange(len(bounds[0])), *bounds, color="#bed6df", label="Final scene extent")
    for name, path in tracks.items():
        ax[1,0].plot(path, label=name, lw=1.5)
    for edge in edges:
        ax[1,0].axhline(edge,color="#bd5818",ls="--",lw=1)
    ax[1,0].set(xlabel="Pulse (zero-indexed)", ylabel="Raw chirp-centre bin", title="Per-pulse range access")
    ax[1,0].legend(ncol=3, fontsize=8)
    ax[1,1].plot(freq/1e6, 10*np.log10(psd/psd.max()), color="#27738b")
    for edge in (-bandwidth/2, bandwidth/2):
        ax[1,1].axvline(edge/1e6, color="#bd5818",ls="--",lw=1)
    ax[1,1].set(xlabel="Baseband fast-time frequency (MHz)", ylabel="Relative PSD (dB)",
                title="Raw I/Q spectrum and nominal chirp band")
    fig.savefig(OUT/"range_crop_audit.png", dpi=160)
    plt.close(fig)


def main():
    history = json.loads((RESULTS/"target_metrics.json").read_text())
    p = history["metadata"]["parameters"]
    path = ROOT/"CDdata1.mat"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != history["metadata"]["raw_sha256"]:
        raise ValueError("Input differs from the historical target geometry.")
    raw = loadmat(path, variable_names=["data"])["data"].astype(np.complex128)
    fs = p["sample_rate_hz"]
    length = round(p["pulse_duration_s"]*fs)
    t = (np.arange(length)-length//2)/fs
    ref = np.exp(1j*np.pi*p["chirp_rate_hz_s"]*t*t)*signal.windows.hamming(length, sym=False)
    metrics, rc, wrap, cut, err, psd = audit_filter(raw, ref)
    edges = metrics["full_support_inclusive_raw_bins"]
    geo, bounds, tracks = geometry_audit(history, len(raw), edges)
    bandwidth = abs(p["chirp_rate_hz_s"])*p["pulse_duration_s"]
    freq = fft.fftshift(fft.fftfreq(len(psd), 1/fs))
    spectrum = dict(sample_rate_hz=fs, nyquist_hz=fs/2, nominal_chirp_bandwidth_hz=bandwidth,
        nominal_one_sided_guard_hz=(fs-bandwidth)/2, welch_bin_width_hz=fs/len(psd),
        welch_power_fraction_beyond_nominal_chirp=float(psd[abs(freq)>bandwidth/2].sum()/psd.sum()),
        outermost_five_percent_of_nyquist_power_fraction=float(psd[abs(freq)>.95*fs/2].sum()/psd.sum()),
        convention="Complex two-sided spectrum, 1024-point periodic Hann, 50% overlap, all pulses; no demeaning.")
    results = dict(input_sha256=digest, mat_shape=list(raw.shape), filter_precision="complex128 independent audit",
        filter=metrics, geometry=geo, fast_time_spectrum=spectrum,
        interpretation=[
          "Full-support bins use the entire transmitted reference in the retained crop. Partial-support bins are boundary-corrupted even under linear zero padding.",
          "The time origin and equivalent geometry are the historical model. Original crop indices, true acquisition delay, unrecorded analogue spectrum and returns from other PRIs cannot be established by this MAT alone.",
          "The guarded scene bound encloses every physical BP pixel/target path in the requested extent. Internal FFBP interpolation-node halo pixels are not part of this physical-ray bound.",
          "The native-bin circular control isolates wrap-around. Frequency-domain upsampling interpolates periodically across its padded correlation buffer; the doubled-padding half-sample control measures sensitivity."])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"range_crop_audit.json").write_text(json.dumps(results, indent=2)+"\n")
    render(rc, wrap, cut, err, freq, psd, bandwidth, edges, bounds, tracks)


if __name__ == "__main__":
    main()
