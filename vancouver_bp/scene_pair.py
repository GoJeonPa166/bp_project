"""Whole-CD no-autofocus stripmap BP and an independent frequency-domain processor.

Images share beam-centre acquisition line and two-way-delay range-cell axes.
These are sensor coordinates, not map coordinates or Fig. 3's starting-window
coordinates. Use --scene airport etc. for denser local products.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from numba import njit, prange
from scipy import fft, signal
from scipy.ndimage import gaussian_filter

from ceos_vancouver import VancouverCEOS
from frequency_audit import C, DR, DY, F0, FS, K, KR, PRF, T0, TP, V, compare, compress

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "vancouver_bp/results/whole_scene"
R0 = C*T0/2
HALF = 352
NA = 2*HALF+1
OS = 4
FDC = -7040.1184
# Range and azimuth of requested pixels in 1-based beam-centre coordinates.
# Every pixel retains a full azimuth aperture and complete pulse compression.
SCENES = {
    "whole_scene": ((730, 8550, 12), (365, 19065, 14)),
    "airport": ((1450, 2720, 2), (5780, 7100, 2)),
    "coal_terminal": ((1480, 2550, 3), (2270, 3430, 3)),
    "mountains": ((3600, 5050, 4), (10400, 12000, 4)),
    "english_bay": ((840, 3190, 4), (7810, 9270, 4)),
}
TITLES = {
    "whole_scene": "Vancouver | full supported swath",
    "airport": "Vancouver International Airport | Sea Island",
    "coal_terminal": "Roberts Bank | coal and ferry approaches",
    "mountains": "North Shore mountains | terrain",
    "english_bay": "English Bay | ships and shoreline",
}


def cache_compressed(cd, path):
    """Build an ephemeral full-CD cache once, validating its input identity."""
    shape = (cd.lines, cd.cells*OS)
    stat = cd.path.stat()
    identity = dict(source=str(cd.path.resolve()), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                    oversample=OS, shape=list(shape), type="complex64", agc=True, recipe=1)
    meta = path.with_suffix(".json")
    if (path.exists() and meta.exists() and json.loads(meta.read_text()) == identity
            and path.stat().st_size == np.prod(shape)*8):
        return np.memmap(path, mode="r", dtype="complex64", shape=shape)
    path.parent.mkdir(parents=True,exist_ok=True)
    stage = path.with_suffix(".working")
    mm = np.memmap(stage, mode="w+", dtype="complex64", shape=shape)
    for i in range(0,cd.lines,96):
        stop=min(cd.lines,i+96)
        mm[i:stop] = compress(cd.read(i,stop), OS)
    mm.flush()
    del mm
    stage.replace(path)
    meta.write_text(json.dumps(identity))
    return np.memmap(path, mode="r", dtype="complex64", shape=shape)


def geometry(cells):
    u0 = 2*np.pi*FDC/(K*V)
    d0 = np.sqrt(1-u0**2)
    beam_range = R0+(cells-1)*DR
    return beam_range*d0, u0, d0


def bp_tables(cells):
    x,u0,d0 = geometry(cells)
    ell = np.arange(-HALF,HALF+1)*DY
    # Rationalised displacement avoids subtracting kilometre-scale distances.
    beam = x[:,None]/d0
    delta2 = ell**2-2*x[:,None]*u0/d0*ell
    delta = delta2/(np.sqrt(beam**2+delta2)+beam)
    q = (cells[:,None]-1 + delta/DR)*OS
    left = np.floor(q).astype(np.int32)
    if np.min(left)<0 or np.max(left)+1 >= VancouverCEOS.cells*OS:
        raise ValueError("Backprojection range samples outside the recorded swath")
    frac = q-left
    ref = np.exp(1j*K*delta)*signal.windows.hamming(NA)
    return left,(ref*(1-frac)).astype("complex64"),(ref*frac).astype("complex64")


@njit(parallel=True, cache=True)
def sum_bp(rc, jj, left, wl, wr):
    """Local pulse interpolation and coherent accumulation, one sum per pixel."""
    image=np.empty((len(jj),len(left)),np.complex64)
    for j in prange(len(jj)):
        for r in range(len(left)):
            total=0j
            for a in range(NA):
                pulse=jj[j]-HALF+a
                k=left[r,a]
                total += rc[pulse,k]*wl[r,a]+rc[pulse,k+1]*wr[r,a]
            image[j,r]=total
    return image


def rda_block(rc, cells, lines, fft_start, nfa):
    """Azimuth FFT, range-frequency SRC, RCMC and azimuth matched filter.

    The range-Doppler transfer is obtained from the stationary phase of the
    analytic hyperbola. The stationary pulse position supplies the window.
    All physical Doppler orders intersecting the aperture are retained.
    """
    x,u0,d0=geometry(cells)
    # Limit range FFT to a padded ROI for local products. Caches contain full-
    # swath linear convolution, including the complete replica on both sides.
    lo=max(0,int(cells[0])-100)
    hi=min(VancouverCEOS.cells,int(cells[-1])+100)
    nfr=fft.next_fast_len(hi-lo+128)
    kr=2*np.pi*fft.fftfreq(nfr,DR)
    kf=K+kr
    az_raw=np.zeros((nfa,hi-lo),np.complex64)
    start=max(0,fft_start)
    end=min(len(rc),fft_start+nfa)
    az_raw[start-fft_start:end-fft_start]=rc[start:end,lo*OS:hi*OS:OS]
    t=np.arange(nfa)/PRF
    az_raw*=np.exp(-2j*np.pi*FDC*t).astype("complex64")[:,None]
    spectrum=fft.fft(az_raw,axis=0,overwrite_x=True,workers=4)
    focused=np.zeros((nfa,len(cells)),np.complex64)
    y0=x*u0/d0
    fa=fft.fftfreq(nfa,1/PRF)
    rngref=R0+lo*DR
    for order in (-1,0,1):
        freq=FDC+fa+order*PRF
        ka=2*np.pi*freq/V
        dc=np.sqrt(1-(ka/K)**2)
        pulse=(y0[None,:]-x[None,:]*ka[:,None]/(K*dc[:,None]))/DY
        use=np.flatnonzero(np.any(np.abs(pulse)<=HALF,axis=1))
        for i in range(0,len(use),16):
            idx=use[i:i+16]
            d=dc[idx,None]
            lat=ka[idx,None]
            drf=np.sqrt(1-(lat/kf)**2)
            curve=-(lat**2)*(kr/K)**2/(d**2*(kf*drf+K*d+kr/d))
            # Secondary range compression at this range block's midpoint.
            correction=np.exp(1j*x.mean()*curve)*np.sqrt(K/kf)*(d/drf)**1.5
            fspec=fft.fft(spectrum[idx],nfr,axis=1)*correction
            up=np.zeros((len(idx),nfr*OS),np.complex64)
            ll=(nfr+1)//2
            up[:,:ll]=fspec[:,:ll]
            up[:,-(nfr-ll):]=fspec[:,ll:]
            rad=fft.ifft(up,axis=1)*OS
            q=(x[None,:]/d-rngref)*(OS/DR)
            left=np.floor(q).astype(int); frac=q-left
            if np.min(left)<0 or np.max(left)+1 >= nfr*OS:
                raise ValueError("Insufficient frequency-domain range padding")
            row=np.arange(len(idx))[:,None]
            s=rad[row,left]*(1-frac)+rad[row,left+1]*frac
            pulse_here=pulse[idx]
            weight=(.54+.46*np.cos(np.pi*pulse_here/HALF))*(abs(pulse_here)<=HALF)
            gain=PRF*np.sqrt((C/F0)*x[None,:]/(2*V**2*d**3))
            phase=K*x[None,:]*(d-d0)+2*np.pi*(freq[idx,None]-FDC)*y0[None,:]/V+np.pi/4
            focused[idx]+=s*gain*weight*np.exp(1j*phase)
    jj=lines-1-fft_start
    deramp=np.exp(2j*np.pi*FDC*jj/PRF)
    return (fft.ifft(focused,axis=0,workers=4)[jj]*deramp[:,None]).astype("complex64")


def pair(rc,cells,lines):
    left,wl,wr=bp_tables(cells)
    bp=np.empty((len(lines),len(cells)),np.complex64)
    rd=np.empty_like(bp)
    elapsed=[0.,0.]
    # Overlap-save protects each inverse FFT output against wraparound.
    # 640 pulses of guard exceeds the 352-pulse half aperture.
    nfa=2048; guard=640; core=nfa-2*guard
    for first in range(int(lines[0])-1,int(lines[-1]),core):
        take=np.flatnonzero((lines-1>=first)&(lines-1<first+core))
        if not len(take):
            continue
        jj=lines[take]-1
        t=perf_counter()
        bp[take]=sum_bp(rc,jj,left,wl,wr)
        elapsed[0]+=perf_counter()-t
        t=perf_counter()
        rd[take]=rda_block(rc,cells,lines[take],first-guard,nfa)
        elapsed[1]+=perf_counter()-t
    return bp,rd,dict(bp_seconds=elapsed[0],rda_seconds=elapsed[1])


def display(out,name,bp,rd,cells,lines):
    # Display modest multilooking on the delivered grid, in linear power
    # before taking logs. Quantile and window are common to both images.
    images=[np.sqrt(gaussian_filter(np.abs(z).astype(float)**2,.9)) for z in (bp,rd)]
    ref=float(np.quantile(images[0],.997))
    fig,axs=plt.subplots(1,2,figsize=(12.2,7.2),constrained_layout=True)
    halfx=(cells[1]-cells[0])/2; halfy=(lines[1]-lines[0])/2
    extent=(cells[0]-halfx,cells[-1]+halfx,lines[0]-halfy,lines[-1]+halfy)
    for ax,z,title in zip(axs,images,["Direct BP","Range–Doppler"]):
        im=ax.imshow(20*np.log10(np.maximum(z/ref,1e-10)),extent=extent,aspect="auto",
                     origin="lower",cmap="gray",vmin=-42,vmax=0,interpolation="nearest")
        ax.set_title(title);ax.set_xlabel("Beam-centre range cell");ax.set_ylabel("Acquisition line")
        if name == "whole_scene":
            for key,label in [("airport","Airport"),("coal_terminal","Terminals"),
                              ("mountains","Mountains"),("english_bay","English Bay")]:
                (r1,r2,_),(l1,l2,_) = SCENES[key]
                ax.add_patch(Rectangle((r1,l1),r2-r1,l2-l1,fill=False,
                                       edgecolor="#ffdc87",linewidth=.8))
                ax.text(r2+65,(l1+l2)/2,label,color="#fff0c4",fontsize=7,
                        va="center",bbox=dict(facecolor="#202734",edgecolor="none",alpha=.78,pad=1.6))
    fig.suptitle(TITLES[name]+"  |  no PGA",fontsize=15)
    fig.colorbar(im,ax=axs,label="Amplitude (dB, common reference)",shrink=.85)
    fig.savefig(out/(name+".png"),dpi=165);plt.close(fig)
    return dict(display_peak_reference=ref,relative_db_window=[-42,0],
                gaussian_power_sigma_grid_pixels=.9,reference="BP display amplitude 99.7th percentile")


def point_selfcheck():
    """Generate an independent finite-duration LFM echo at a known pixel."""
    target_cell,target_line = 1420,850
    pulse_count,cell_count = 1624,2700
    x,u,d=geometry(np.array([target_cell]))
    ell=(np.arange(pulse_count)-(target_line-1))*DY
    dist=np.hypot(x[0],x[0]*u/d-ell)
    delta=2*((R0+np.arange(cell_count)*DR)[None,:]-dist[:,None])/C
    raw=(np.exp(1j*(np.pi*KR*delta**2-K*dist[:,None]))*
         (np.abs(delta)<=TP/2)).astype("complex64")
    rc=compress(raw,OS)
    cells=target_cell+np.arange(-18,19)
    lines=target_line+np.arange(-25,26)
    bp,rd,_=pair(rc,cells,lines)
    metrics=compare(bp,rd)
    if metrics["peak_bp_rda"] != [[25,18],[25,18]] or metrics["complex_coherence"] < .995:
        raise RuntimeError(f"Analytic point check failed: {metrics}")
    ratio=rd[25,18]/bp[25,18]
    return dict(target_cell_one_based=target_cell,target_line_one_based=target_line,
                expected_peak_row_col=[25,18],pga=False,pulse_model="Rectangular LFM pulse train, stationary point and moving sensor, exact slant ranges, no noise",
                spectral_to_bp_peak=[float(ratio.real),float(ratio.imag)],metrics=metrics)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dat",type=Path)
    parser.add_argument("--scene",choices=list(SCENES)+["all"],default="all")
    parser.add_argument("--cache",type=Path,default=Path("/tmp/bp_vancouver_scene/rc4.c64"))
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    cd=VancouverCEOS(args.dat)
    with cd.path.open("rb") as source:
        identity=hashlib.file_digest(source,"sha256").hexdigest()
    args.out.mkdir(exist_ok=True,parents=True)
    (args.out/"analytic_point.json").write_text(json.dumps(point_selfcheck(),indent=2))
    rc=cache_compressed(cd,args.cache)
    for name in SCENES if args.scene=="all" else [args.scene]:
        (a,b,dx),(l,h,dy)=SCENES[name]
        cells=np.arange(a,b+1,dx);lines=np.arange(l,h+1,dy)
        print("Starting",name, (len(lines),len(cells)),flush=True)
        bp,rd,times=pair(rc,cells,lines)
        np.savez_compressed(args.out/(name+".npz"),bp=bp,rda=rd,range_cell_one_based=cells,
                            acquisition_line_one_based=lines,closest_slant_m=geometry(cells)[0])
        rendering=display(args.out,name,bp,rd,cells,lines)
        metric=compare(bp,rd)
        result=dict(product=name,input_sha256=identity,raw_shape=[cd.lines,cd.cells],
                    image_shape=list(bp.shape),range_cell_one_based=[int(cells[0]),int(cells[-1]),dx],
                    acquisition_line_one_based=[int(lines[0]),int(lines[-1]),dy],
                    range_spacing_m=DR*dx,along_spacing_m=DY*dy,fdc_hz=FDC,aperture=NA,
                    range_window="Hamming",azimuth_window="Hamming",pga=False,agc=True,
                    direct="Finite moving aperture; exact slant ranges; linear interpolation on 4x range samples.",
                    frequency="Stationary-phase range-Doppler transfer; SRC at range midpoint; RCMC; azimuth FFT overlap-save.",
                    coordinates="Beam-centre fast-time cell and acquisition line, both 1-based; no DEM, absolute geocoding or fitted image displacement.",
                    timing=times,metrics=metric,display=rendering)
        (args.out/(name+".json")).write_text(json.dumps(result,indent=2))
        print(name,times,metric,flush=True)


if __name__=="__main__":
    main()
