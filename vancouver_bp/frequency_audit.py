"""No-autofocus BP and range-Doppler comparison on identical physical pixels.

Inputs are complex raw pulses x range bins (CDdata1 MAT or a cropped NPY).
Outputs are on closest-approach range x and along-track y=y0(x)+V*t[j],
where y0=x*sin(squint)/cos(squint). The output convention removes the same
analytic reference phase in both images. Azimuth FFTs include aliased physical
Doppler orders: a fixed finite sequence can contribute to more than one order.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy import fft, signal
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter

from reference_csa import C, F0, FS, KR, PRF, T0, TP, V

ROOT = Path(__file__).resolve().parents[1]
DR = C / (2 * FS)
K = 4 * np.pi * F0 / C
DY = V / PRF


def compress(raw, oversample=4):
    """Linear Hamming matched filtering, pulse-center crop, Fourier upsampling."""
    count = round(FS * TP)
    tr = (np.arange(count) - count // 2) / FS
    ref = np.exp(1j * np.pi * KR * tr**2) * signal.windows.hamming(count, sym=False)
    nf = fft.next_fast_len(raw.shape[1] + count - 1)
    mf = fft.fft(ref[::-1].conj().astype('complex64'), nf)
    out = np.empty((len(raw), raw.shape[1] * oversample), dtype='complex64')
    start = (count - 1 - count // 2) * oversample
    for i in range(0, len(raw), 32):
        block = fft.fft(raw[i:i+32], nf, axis=1)
        block = fft.ifft(block * mf, axis=1)
        up = signal.resample(block, nf * oversample, axis=1)
        out[i:i+32] = up[:, start:start + out.shape[1]]
    return out


@njit(parallel=True)
def direct_bp(rc, weighted, positions, x, local_y, u0, rstart, dr):
    """Time-domain sum with exact geometry and linear interpolation."""
    result = np.zeros((len(local_y), len(x)), np.complex64)
    d0 = np.sqrt(1-u0*u0)
    for j in prange(len(local_y)):
        for i in range(len(x)):
            y0 = x[i]*u0/d0
            y = y0 + local_y[j]
            ref = x[i]*d0 + u0*y
            total = 0j
            for n in range(len(rc)):
                dist = np.sqrt(x[i]*x[i] + (y-positions[n])**2)
                q = (dist-rstart)/dr
                l = int(np.floor(q))
                if 0 <= l < rc.shape[1]-1:
                    s = rc[n,l] + (q-l)*(rc[n,l+1]-rc[n,l])
                    angle = K*(dist-ref)
                    total += weighted[n]*s*(np.cos(angle)+1j*np.sin(angle))
            result[j,i] = total
    return result


def range_doppler(rc, weighted, az_indices, x, rstart, fdc):
    """Range-Doppler RCMC with range-frequency secondary compression.

    For azimuth frequency f the stationary-phase range is x/D(f), with
    D=sqrt(1-(2*pi*f/(K*V))**2). The transfer function for range angular
    frequency k_r is exp(i*x*sqrt((K+k_r)**2-(2*pi*f/V)**2)).
    The constant and linear terms implement azimuth compression and RCMC.
    Apply the remaining secondary compression at the range block midpoint.
    """
    na, nr = rc.shape
    u0 = 2*np.pi*fdc/(K*V)
    d0 = np.sqrt(1-u0*u0)
    y0 = x*u0/d0
    local_y = (az_indices-(na-1)/2)*DY
    positions = (np.arange(na)-(na-1)/2)*DY
    # Bounds on every physical Doppler touched by the finite data/target
    # aperture. A small Fresnel guard includes tails at the order boundaries.
    physical = []
    for yp in [local_y[0],local_y[-1]]:
        for pos in [positions[0],positions[-1]]:
            delta = y0+yp-pos
            physical.extend(K*V/(2*np.pi)*delta/np.hypot(x,delta))
    guard = 5*np.sqrt(2*V*V/(C/F0*np.min(x)))
    flo, fhi = min(physical)-guard, max(physical)+guard
    order_min = int(np.ceil((flo-fdc)/PRF-.5))
    order_max = int(np.floor((fhi-fdc)/PRF+.5))
    # Zero padding prevents cyclic wrap from the linear delay at the outer
    # retained Doppler orders. Azimuth sampling of the data is unchanged.
    nfa = fft.next_fast_len(int(max(4*na, 2*(fhi-flo+PRF)/(2*V**2/(C/F0*np.max(x)))*PRF)))
    frequencies = fft.fftfreq(nfa,1/PRF)
    slow = positions/V
    iq = rc*(weighted*np.exp(-2j*np.pi*fdc*slow)).astype('complex64')[:,None]
    spectral = fft.fft(iq, nfa, axis=0, workers=4)
    nfr = fft.next_fast_len(nr+256)
    kappas = fft.fftfreq(nfr, DR)*2*np.pi
    xref = x.mean()
    # A complex image in range-Doppler space, retaining only requested x.
    focused = np.zeros((nfa,len(x)), dtype='complex64')
    oversample = 4
    up_nfr = oversample*nfr
    pos_count = (nfr+1)//2
    scratch = np.zeros((16,up_nfr),np.complex64)
    kfreq = K + kappas
    for order in range(order_min,order_max+1):
        fa = fdc+frequencies+order*PRF
        rows = np.flatnonzero((fa>=flo)&(fa<=fhi))
        for offset in range(0,len(rows),16):
            idx = rows[offset:offset+16]
            freq = fa[idx,None]
            lateral = 2*np.pi*freq/V
            D = np.sqrt(1-(lateral/K)**2)
            Dr = np.sqrt(1-(lateral/kfreq)**2)
            # Stable form of (sqrt((K+k_r)^2-lateral^2) - K*D - k_r/D).
            curve = -(lateral**2)*(kappas/K)**2 / (
                D**2*(kfreq*Dr + K*D + kappas/D))
            correction = np.exp(1j*xref*curve)*np.sqrt(K/kfreq)*(D/Dr)**1.5
            base = fft.fft(spectral[idx],nfr,axis=1)*correction
            buf = scratch[:len(idx)]
            buf[:,:pos_count] = base[:,:pos_count]
            buf[:,up_nfr-(nfr-pos_count):] = base[:,pos_count:]
            corrected = fft.ifft(buf,axis=1)*oversample
            q = (x/D-rstart)/DR*oversample
            left = np.floor(q).astype(int)
            valid = (left>=0)&(left+1<nr*oversample)
            left = np.clip(left,0,nr*oversample-2)
            row = np.arange(len(idx))[:,None]
            s = (corrected[row,left]*(1-(q-left)) + corrected[row,left+1]*(q-left))*valid
            phase = K*x*(D-d0)+2*np.pi*(freq-fdc)*y0/V+np.pi/4
            gain = PRF*np.sqrt((C/F0)*x/(2*V**2*D**3))
            focused[idx] += s*gain*np.exp(1j*phase)
    image = fft.ifft(focused,axis=0,workers=4)[az_indices]
    return image, dict(azimuth_fft=nfa,physical_orders=[order_min,order_max],
                       physical_frequency_hz=[flo,fhi],secondary_reference_x_m=float(xref))


def stripmap_pair(rc, x, jj, rstart, fdc, aperture=705, block=96):
    """Both operators use each block's identical, full, beam-centred aperture.

    jj are output pulse indices in the original raw crop. Keep all Hamming
    windows inside the recorded crop. The integer block midpoint differs from
    its pixels' exact beam-centre line by at most half a block. Re-reference
    each tile to the original crop centre before returning complex images.
    """
    if aperture % 2 != 1 or block < 1:
        raise ValueError('Use an odd aperture length and a positive block size')
    half = aperture//2
    na = len(rc)
    if min(jj)<half or max(jj)>=na-half:
        raise ValueError('A requested stripmap aperture falls outside recorded pulses')
    u0 = 2*np.pi*fdc/(K*V)
    pos = (np.arange(aperture)-half)*DY
    w = signal.windows.hamming(aperture,sym=True)
    pair = np.empty((2,len(jj),len(x)), np.complex64)
    geometry = []
    for first in range(int(jj[0]),int(jj[-1])+1,block):
        select = np.flatnonzero((jj>=first)&(jj<first+block))
        if not len(select):
            continue
        centre = (int(jj[select[0]])+int(jj[select[-1]]))//2
        lo = centre-half
        data = rc[lo:lo+aperture]
        jr = jj[select]-lo
        direct = direct_bp(data,w,pos,x,pos[jr],u0,rstart,DR/4)
        spectral,record = range_doppler(data[:,::4],w,jr,x,rstart,fdc)
        common = np.exp(-1j*K*u0*(centre-(na-1)/2)*DY)
        pair[0,select] = direct*common
        pair[1,select] = spectral*common
        geometry.append(dict(first_pulse=lo,last_pulse=lo+aperture-1,
                             output_pulse_range=[int(jj[select[0]]),int(jj[select[-1]])],**record))
    return pair[0],pair[1],geometry


def compare(bp,rda):
    a,b = np.abs(bp).astype(float),np.abs(rda).astype(float)
    bp64 = bp.astype(np.complex128)
    rda64 = rda.astype(np.complex128)
    coherence = abs(np.vdot(bp64,rda64))/(np.linalg.norm(bp64)*np.linalg.norm(rda64))
    amplitude = np.corrcoef(a.ravel(),b.ravel())[0,1]
    sm_a,sm_b = gaussian_filter(a,1.5),gaussian_filter(b,1.5)
    peaks = [list(map(int,np.unravel_index(z.argmax(),z.shape))) for z in (a,b)]
    mask = a>np.percentile(a,90)
    return dict(complex_coherence=float(coherence), amplitude_correlation=float(amplitude),
                smoothed_amplitude_correlation=float(np.corrcoef(sm_a.ravel(),sm_b.ravel())[0,1]),
                relative_complex_error=float(np.linalg.norm(bp-rda)/np.linalg.norm(bp)),
                amplitude_nrmse=float(np.linalg.norm(a-b)/np.linalg.norm(a)),
                bright_pixels_amplitude_nrmse=float(np.linalg.norm((a-b)[mask])/np.linalg.norm(a[mask])),
                peak_bp_rda=peaks)


def analytic_point(na,nr,rstart,fdc):
    u0 = 2*np.pi*fdc/(K*V)
    xpos = (rstart+nr*.55*DR)*np.sqrt(1-u0**2)
    j = int(.48*na)
    ypos = xpos*u0/np.sqrt(1-u0**2)+(j-(na-1)/2)*DY
    distances = np.hypot(xpos,(np.arange(na)-(na-1)/2)*DY-ypos)
    raw = np.empty((na,nr),'complex64')
    for start in range(0,na,32):
        r = distances[start:start+32,None]
        delta = 2*(rstart+np.arange(nr)*DR-r)/C
        raw[start:start+32] = np.exp(1j*(np.pi*KR*delta**2-K*r))*(np.abs(delta)<=TP/2)
    return raw,xpos,j


def airport_transect(bp,rda,x,local_y,out):
    """Measure one visually selected airport-strip segment in both unregistered images."""
    from scipy.ndimage import map_coordinates
    import matplotlib.pyplot as plt
    along_x = np.linspace(997200,998660,320)
    along_y = 1686-.581*(along_x-997108)
    offset = np.arange(-110,111,2)
    # Offsets perpendicular to a fixed, visually traced dark line. Statistics
    # compare median intensity over +/-10 m and both flanks at 55–95 m.
    norm = np.hypot(1,.581)
    xx = along_x[None,:]+offset[:,None]*.581/norm
    yy = along_y[None,:]+offset[:,None]/norm
    coords = [(yy-local_y[0])/(local_y[1]-local_y[0]),(xx-x[0])/(x[1]-x[0])]
    record = dict(selection='Manual trace on airport image, applied identically to both algorithms; uncalibrated slant-plane distance',
                  endpoints_x_y_m=[[float(along_x[0]),float(along_y[0])],[float(along_x[-1]),float(along_y[-1])]],
                  length_m=float(np.hypot(np.ptp(along_x),np.ptp(along_y))),
                  centre_half_width_m=10,flank_distances_m=[55,95])
    fig,(left,right) = plt.subplots(1,2,figsize=(10,5.5),constrained_layout=True)
    intensity = gaussian_filter(np.abs(bp.astype(np.complex128))**2,1.2)
    db = 10*np.log10(np.maximum(intensity,1e-10))
    low,high = np.percentile(db,[2,99.8])
    extent = [x[0]/1000,x[-1]/1000,local_y[0]/1000,local_y[-1]/1000]
    left.imshow(db,origin='lower',extent=extent,cmap='gray',vmin=low,vmax=high,aspect='equal')
    left.plot(along_x[[0,-1]]/1000,along_y[[0,-1]]/1000,'o',mfc='none',mec='tab:orange',ms=8,mew=1.4)
    left.set(title='Airport crop: transect endpoints',xlabel='Closest slant range (km)',ylabel='Local along track (km)')
    for name,image,style in [('BP',bp,'-'),('RDA',rda,'--')]:
        samples = map_coordinates(np.abs(image.astype(np.complex128))**2, coords,order=1,mode='constant')
        centre = np.median(samples[abs(offset)<=10])
        flank = np.median(samples[(abs(offset)>=55)&(abs(offset)<=95)])
        record[name] = dict(centre_rel_flanks_db=float(10*np.log10(centre/flank)))
        right.plot(offset,10*np.log10(np.median(samples,axis=1)/flank),style,label=name)
    right.axvspan(-10,10,color='0.85',zorder=-1)
    right.set(title='Cross-strip intensity',xlabel='Normal offset from trace (m)',
              ylabel='Median intensity relative to both flanks (dB)')
    right.grid(alpha=.2)
    right.legend()
    fig.savefig(out/'airport_transect.png',dpi=180)
    plt.close(fig)
    return record


def ambiguity_audit(raw,rstart,fdc,out):
    """Test a geometric PRF replica against fixed and beam-centred apertures."""
    from scipy.ndimage import map_coordinates, maximum_filter
    import matplotlib.pyplot as plt
    out.mkdir(exist_ok=True,parents=True)
    na,nr = raw.shape
    if (na,nr)!=(1728,3200):
        raise ValueError('The ambiguity test bands are defined for local 1728 x 3200 CDdata1')
    u0 = 2*np.pi*fdc/(K*V)
    d0 = np.sqrt(1-u0*u0)
    margin = round(FS*TP)/2*DR + 220
    x = np.arange((rstart+margin)*d0,(rstart+(nr-1)*DR-margin)*d0,2*DR)
    jj = np.arange(352,na-352,2)
    pos = (np.arange(na)-(na-1)/2)*DY
    y = pos[jj]
    rc = compress(raw)
    # All three BP images sample the identical x,y output grid.
    weights = signal.windows.hamming(na,sym=False)
    full = direct_bp(rc,weights,pos,x,y,u0,rstart,DR/4)/weights.sum()
    middle = (na-1)//2
    short_w = signal.windows.hamming(705,sym=True)
    subset = slice(middle-352,middle+353)
    short = direct_bp(rc[subset],short_w,pos[subset],x,y,u0,rstart,DR/4)/short_w.sum()
    tracked, independent,_ = stripmap_pair(rc,x,jj,rstart,fdc)
    methods = [('Fixed 1728',full),('Fixed 705',short),('Beam-centred 705',tracked/short_w.sum())]
    metrics = dict(signal='Local CDdata1 raw, no AGC correction in any arm; same range compression and grid',
                   geometry='Solve Rprime=R and uprime=u+PRF*lambda/(2V) at aperture centre; u=Y/R',
                   stripmap_pair=compare(tracked,independent))
    YY,XX = np.meshgrid(np.arange(-2800.,-2190.,10),np.arange(991900.,999400.,10),indexing='ij')
    def project(xx,yy):
        Y = xx*u0/d0+yy
        R = np.hypot(xx,Y)
        up = Y/R+2*np.pi*PRF/(K*V)
        xp = R*np.sqrt(1-up*up)
        return xp,R*up-xp*u0/d0
    dx,dy = x[1]-x[0],y[1]-y[0]
    def sample(image,xx,yy):
        return map_coordinates(image,[(yy-y[0])/dy,(xx-x[0])/dx],order=1,
                               mode='constant',cval=np.nan)
    xp,yp = project(XX,YY)
    metrics['predicted_offsets_m'] = dict( along_track=float(np.median(yp-YY)),closest_range=float(np.median(xp-XX)))
    metrics['source_band_xy_m'] = [[float(XX.min()),float(XX.max())],[float(YY.min()),float(YY.max())]]
    metrics['gaussian_sigma_m'] = 25
    # Rank real bright peaks in the tracked image alone, with no use of
    # replica intensities in the selection. Compare 90 m search boxes.
    point_power = gaussian_filter(abs(tracked)**2,1)
    ip,jp = np.nonzero((point_power==maximum_filter(point_power,size=(19,19)))&
                        (point_power>=np.percentile(point_power,99.2)))
    px,py = x[jp],y[ip]
    gx,gy = project(px,py)
    keep = (py>y[0]+70)&(py<y[-1]-70)&(gy>y[0]+70)&(gy<y[-1]-70)&(px>x[0]+100)&(px<x[-1]-100)&(gx>x[0]+70)&(gx<x[-1]-70)
    px,py,gx,gy = [a[keep] for a in (px,py,gx,gy)]
    metrics['point_selection'] = dict(count=len(px),method='Tracked image regional maxima, 19x19 cells, above 99.2 percentile; 70 m edge guard; predicted +1 PRF counterpart must lie on the common grid')
    wx,wy = np.meshgrid(np.arange(-45.,46.,10),np.arange(-45.,46.,10))
    all_images,results = [],{}
    for name,z in methods:
        power = abs(z.astype(np.complex128))**2
        log_power = 10*np.log10(gaussian_filter(power,(25/dy,25/dx)))
        panel_a,panel_b = sample(log_power,XX,YY),sample(log_power,xp,yp)
        def corr(xm,ym):
            b = sample(log_power,xm,ym)
            ok = np.isfinite(panel_a)&np.isfinite(b)
            return float(np.corrcoef(panel_a[ok],b[ok])[0,1])
        controls = {f'{axis}_{offset:+d}m':corr(xp+(offset if axis=='range' else 0),yp+(offset if axis=='azimuth' else 0))
                    for axis,size in [('range',300),('azimuth',200)] for offset in [-size,size]}
        primary = np.nanmax(sample(power,px[:,None,None]+wx,py[:,None,None]+wy),axis=(1,2))
        replica = np.nanmax(sample(power,gx[:,None,None]+wx,gy[:,None,None]+wy),axis=(1,2))
        results[name] = dict(predicted_correlation=corr(xp,yp),offset_control_correlations=controls,
                             median_replica_to_primary_db=float(np.median(10*np.log10(replica/primary))))
        all_images.extend([panel_a,panel_b])
    metrics['arms'] = results
    floor,ceil = np.percentile(np.concatenate([a.ravel() for a in all_images]),[1,99.5])
    fig,axs = plt.subplots(3,2,figsize=(12,5.8),constrained_layout=True,sharex=True,sharey=True)
    extent = [XX.min()/1000,XX.max()/1000,YY.min()/1000,YY.max()/1000]
    for i,(name,_) in enumerate(methods):
        for j in range(2):
            ax=axs[i,j]
            ax.imshow(all_images[2*i+j],vmin=floor,vmax=ceil,origin='lower',aspect='auto',extent=extent,cmap='gray')
            ax.set_title(name+('  |  reference band' if j==0 else '  |  predicted +1 PRF band'),fontsize=10)
            if i==2: ax.set_xlabel('Reference-band closest slant range (km)')
            if j==0: ax.set_ylabel('Local az. (km)')
    fig.savefig(out/'ambiguity_comparison.png',dpi=180)
    plt.close(fig)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=ROOT/'CDdata1.mat')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--range-offset',type=int,default=0,help='First raw fast-time bin, zero based')
    ap.add_argument('--x-step',type=int,default=4,help='Output range stride, raw bins')
    ap.add_argument('--y-step',type=int,default=3,help='Output azimuth stride, PRIs')
    ap.add_argument('--fdc',type=float,help='Physical Hz; default pulse-pair ambiguity -6')
    ap.add_argument('--synthetic',action='store_true')
    ap.add_argument('--stripmap',action='store_true',help='Use complete 705-pulse Hamming apertures, recentred every 96 pulses')
    ap.add_argument('--aperture',type=int,default=705)
    ap.add_argument('--block',type=int,default=96)
    ap.add_argument('--agc',type=Path,help='UBC nom_attenuation MAT for signed four-bit mirror extracts')
    ap.add_argument('--first-line',type=int,help='One-based original CEOS first line for raw extraction or AGC')
    ap.add_argument('--n-lines',type=int,help='Number of CEOS pulse lines to extract')
    ap.add_argument('--n-cells',type=int,help='Number of CEOS fast-time samples to extract')
    ap.add_argument('--ambiguity-audit',action='store_true',help='Test +1 PRF replica on local CDdata1')
    ap.add_argument('--airport-transect',action='store_true',help='Measure the fixed transect on the UBC 5561/1060 airport crop')
    args = ap.parse_args()
    rstart = C*T0/2+args.range_offset*DR
    if args.synthetic:
        fdc = args.fdc or -7040.1184
        raw, point_x, point_j = analytic_point(1024,3200,rstart,fdc)
    else:
        if args.input.suffix=='.001':
            from ceos_vancouver import VancouverCEOS
            if not all([args.first_line,args.n_lines,args.n_cells]):
                raise ValueError('CEOS input needs --first-line, --n-lines, and --n-cells')
            cd = VancouverCEOS(args.input)
            raw = cd.read(args.first_line-1,args.first_line-1+args.n_lines,args.range_offset,
                          args.range_offset+args.n_cells,agc=False)
        elif args.input.suffix=='.mat':
            raw = loadmat(args.input)['data']
        else:
            raw = np.load(args.input)
        raw = raw.astype('complex64',copy=False)
        if args.agc:
            if not args.first_line or args.first_line<1:
                raise ValueError('--agc needs a one-based --first-line')
            atten = loadmat(args.agc)['nom_attenuation'].ravel()[args.first_line-1:args.first_line-1+len(raw)]
            gain = (1.5*10.**(atten.astype(float)/20.)).astype(np.float32)
            raw = raw*gain[:,None]
        pair = np.sum(raw[1:]*raw[:-1].conj(),dtype='complex128')
        fdc = args.fdc if args.fdc is not None else np.angle(pair)*PRF/(2*np.pi)-6*PRF
    if args.ambiguity_audit:
        ambiguity_audit(raw,rstart,fdc,args.out)
        return
    na,nr = raw.shape
    u0 = 2*np.pi*fdc/(K*V)
    d0 = np.sqrt(1-u0**2)
    margin = round(FS*TP)/2*DR + 220
    if args.synthetic:
        x = point_x+np.arange(-20,21)*DR
        jj = point_j+np.arange(-25,26)
    else:
        x = np.arange((rstart+margin)*d0,(rstart+(nr-1)*DR-margin)*d0,args.x_step*DR)
        jj = np.arange(na//10,na-na//10,args.y_step)
    if args.stripmap and not args.synthetic:
        half = args.aperture//2
        jj = np.arange(half,na-half,args.y_step)
    positions = (np.arange(na)-(na-1)/2)*DY
    local_y = positions[jj]
    weight = signal.windows.hamming(na,sym=False)
    ts = time.monotonic()
    rc = compress(raw)
    t_rc = time.monotonic()-ts
    ts = time.monotonic()
    if args.stripmap:
        bp,rda,blocks = stripmap_pair(rc,x,jj,rstart,fdc,args.aperture,args.block)
        extra = dict(blocks=blocks,aperture=args.aperture,block=args.block)
        timing = dict(range=t_rc,pair_including_numba_startup=time.monotonic()-ts)
    else:
        rda,extra = range_doppler(rc[:,::4],weight,jj,x,rstart,fdc)
        t_rda = time.monotonic()-ts
        ts = time.monotonic()
        bp = direct_bp(rc,weight,positions,x,local_y,u0,rstart,DR/4)
        timing = dict(range=t_rc,bp_including_numba_startup=time.monotonic()-ts,rda=t_rda)
    args.out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(args.out/'complex_images.npz',bp=bp,rda=rda,closest_slant_m=x,
                        local_y_m=local_y,y_reference_m=x*u0/d0)
    metrics = compare(bp,rda)
    record = dict(raw_shape=[na,nr], shape=list(bp.shape), fdc_hz=float(fdc),
                  ambiguity=-6 if args.fdc is None else None, synthetic=args.synthetic,
                  input=str(args.input) if not args.synthetic else 'independent raw LFM point',
                  x_bounds_m=[float(x[0]),float(x[-1])],local_y_bounds_m=[float(local_y[0]),float(local_y[-1])],
                  grid_spacing_m=[float(x[1]-x[0]),float(local_y[1]-local_y[0])],
                  pulses_per_aperture=args.aperture if args.stripmap else na, stripmap=args.stripmap,
                  first_range_bin_zero_based=args.range_offset, first_line_one_based=args.first_line, autofocus=False, range_compression='periodic Hamming; 4x range samples',
                  seconds=timing,rda=extra,metrics=metrics)
    if args.synthetic:
        expected = [len(jj)//2,len(x)//2]
        record['point_expected_index'] = expected
        for found in metrics['peak_bp_rda']:
            if found!=expected: raise RuntimeError(f'Analytic point peak {found} != {expected}')
    else:
        with args.input.open('rb') as stream: record['input_sha256'] = hashlib.file_digest(stream,'sha256').hexdigest()
    if args.agc:
        record['agc'] = dict(file=str(args.agc),sha256=hashlib.sha256(args.agc.read_bytes()).hexdigest(),
                             first_line_one_based=args.first_line,attenuation_db_min=int(atten.min()),
                             attenuation_db_max=int(atten.max()),formula='1.5 * 10^(attenuation_dB / 20)')
    if args.airport_transect:
        record['airport_transect'] = airport_transect(bp,rda,x,local_y,args.out)
    (args.out/'metrics.json').write_text(json.dumps(record,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs = plt.subplots(1,3,figsize=(14,5),constrained_layout=True)
    ref = float(np.max(np.abs(bp)))
    extent = [x[0]/1000,x[-1]/1000,local_y[0]/1000,local_y[-1]/1000]
    for ax,z,title in zip(axs,(bp,rda,rda-bp),('Direct BP','Range–Doppler','Complex difference')):
        zdb = 20*np.log10(np.maximum(abs(z)/ref,1e-8))
        im = ax.imshow(zdb,origin='lower',aspect='auto',extent=extent,cmap='gray',vmin=-48,vmax=0)
        ax.set(title=title,xlabel='Closest slant range (km)',ylabel='Local along track (km)')
    fig.colorbar(im,ax=axs,label='Amplitude relative to BP peak (dB)',shrink=.8)
    fig.savefig(args.out/'comparison.png',dpi=180)
    plt.close(fig)
    # Shared robust scale and mild intensity averaging reveal distributed
    # terrain when bright point scatterers dominate the peak-referenced view.
    fig,axs = plt.subplots(1,2,figsize=(10,6),constrained_layout=True)
    displayed = [10*np.log10(np.maximum(gaussian_filter(np.abs(z.astype(np.complex128))**2,1.2),1e-20))
                 for z in (bp,rda)]
    lo,hi = np.percentile(displayed[0],[2,99.8])
    for ax,z,title in zip(axs,displayed,('Direct BP','Range–Doppler')):
        im = ax.imshow(z-hi,origin='lower',aspect='equal',extent=extent,cmap='gray',vmin=lo-hi,vmax=0)
        ax.set(title=title,xlabel='Closest slant range (km)',ylabel='Local along track (km)')
    fig.colorbar(im,ax=axs,label='Smoothed intensity (dB, shared reference)',shrink=.8)
    fig.savefig(args.out/'terrain_comparison.png',dpi=180)
    plt.close(fig)
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    main()
