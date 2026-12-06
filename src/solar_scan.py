"""Solar-centered great-circle offsets and exposure-weighted point power."""
import math
import numpy as np


def _basis(az,el):
    a,e=np.radians([az,el])
    return (np.array([np.cos(e)*np.sin(a),np.cos(e)*np.cos(a),np.sin(e)]),
            np.array([np.cos(a),-np.sin(a),0.]),
            np.array([-np.sin(e)*np.sin(a),-np.sin(e)*np.cos(a),np.cos(e)]))


def offset_azel(az,el,x_deg,y_deg):
    v,east,up=_basis(az,el)
    r=math.hypot(x_deg,y_deg)
    if r:
        v=v*math.cos(math.radians(r))+(east*x_deg+up*y_deg)/r*math.sin(math.radians(r))
    return math.degrees(math.atan2(v[0],v[1]))%360,math.degrees(math.asin(np.clip(v[2],-1,1)))


def relative_offset(az,el,actual_az,actual_el):
    center,east,up=_basis(az,el);actual,_,_=_basis(actual_az,actual_el)
    x,y=float(actual@east),float(actual@up)
    tangent=math.hypot(x,y)
    if tangent<1e-15:return 0.,0.
    r=math.degrees(math.atan2(tangent,float(actual@center)))
    return r*x/tangent,r*y/tangent


def scan_grid(mode,half_x,half_y,nx,ny):
    if mode not in ('raster','cross') or not all(np.isfinite(v) and 0<v<=60 for v in (half_x,half_y)):
        raise ValueError('扫描半宽须为 (0,60] 度')
    if any(not np.isfinite(v) or int(v)!=v or not 3<=v<=41 or int(v)%2!=1 for v in (nx,ny)):
        raise ValueError('每轴点数须为3～41的奇数')
    if nx*ny>1024:raise ValueError('栅格最多1024点，请减少点数')
    xs,ys=np.linspace(-half_x,half_x,int(nx)),np.linspace(-half_y,half_y,int(ny))
    if mode=='cross':
        return [dict(x_deg=float(x),y_deg=0.,ix=i,iy=int(ny)//2) for i,x in enumerate(xs)]+[
            dict(x_deg=0.,y_deg=float(y),ix=int(nx)//2,iy=i) for i,y in enumerate(ys) if abs(y)>1e-12]
    return [dict(x_deg=float(xs[ix]),y_deg=float(y),ix=ix,iy=iy)
            for iy,y in enumerate(ys) for ix in (range(int(nx)) if iy%2==0 else range(int(nx)-1,-1,-1))]


class PointPower:
    """Raw scientific PSD only: no background, fitted baseline or display gain."""
    def __init__(self,low_mhz,high_mhz,*,retain_spectrum=False):
        if not np.isfinite([low_mhz,high_mhz]).all() or high_mhz<=low_mhz:
            raise ValueError('请选择有效总功率频带')
        self.low,self.high=low_mhz,high_mhz
        self.seconds=self.sum=self.squared=self.x=self.y=0.
        self.frames=0
        self.first=None;self.last=None
        self.retain_spectrum=retain_spectrum
        self._frequency=self._spectrum_sum=None

    def add(self,frequency,power_db,seconds,metadata):
        f,p=np.asarray(frequency),np.asarray(power_db)
        if seconds<=0 or not np.isfinite(seconds) or f.ndim!=1 or f.shape!=p.shape:return False
        selected=(f>=self.low)&(f<=self.high)
        if np.count_nonzero(selected)<2 or not np.all(np.isfinite(p[selected])):return False
        if self.retain_spectrum:
            if not np.isfinite(f).all() or not np.all(np.diff(f)>0) or not np.isfinite(p).all():return False
            if self._frequency is not None and not np.array_equal(f,self._frequency):return False
        with np.errstate(over='ignore',invalid='ignore'):
            linear=10.**(p.astype(float)/10)
        if self.retain_spectrum and not np.isfinite(linear).all():return False
        value=float(np.mean(linear[selected]))
        if not np.isfinite(value) or value<=0:return False
        if self.retain_spectrum:
            if self._frequency is None:
                self._frequency=f.copy();self._spectrum_sum=np.zeros(f.size,dtype=np.float64)
            self._spectrum_sum+=linear*seconds
        self.seconds+=seconds;self.sum+=value*seconds;self.squared+=value*value*seconds;self.frames+=1
        self.x+=float(metadata.get('x_deg',0))*seconds;self.y+=float(metadata.get('y_deg',0))*seconds
        if self.first is None:self.first=dict(metadata)
        self.last=dict(metadata)
        return True

    def spectrum(self):
        if self._spectrum_sum is None or not self.seconds:return None
        return dict(frequency_mhz=self._frequency.copy(),mean_psd_linear=self._spectrum_sum/self.seconds,
                    effective_seconds=self.seconds,frame_count=self.frames,power_unit='dBFS/Hz')

    def result(self):
        mean=self.sum/self.seconds if self.seconds else None
        return dict(frame_count=self.frames,effective_seconds=self.seconds,mean_psd_linear=mean,
            mean_psd_db=None if mean is None else 10*math.log10(mean),
            variance_of_frame_band_mean=None if mean is None else max(0.,self.squared/self.seconds-mean*mean),
            mean_actual_x_deg=self.x/self.seconds if self.seconds else None,
            mean_actual_y_deg=self.y/self.seconds if self.seconds else None,
            first_sample_metadata=self.first,last_sample_metadata=self.last)


def half_power_width(x,power):
    x,y=np.asarray(x,dtype=float),np.asarray(power,dtype=float)
    valid=np.isfinite(x)&np.isfinite(y);x,y=x[valid],y[valid]
    if x.size<5:return None
    order=np.argsort(x);x,y=x[order],y[order]
    peak=int(np.argmax(y));baseline=(y[0]+y[-1])/2;amplitude=y[peak]-baseline
    if peak in (0,len(y)-1) or amplitude<=0:return None
    half=baseline+amplitude/2
    left=next((i for i in range(peak-1,-1,-1) if y[i]<=half<y[i+1]),None)
    right=next((i for i in range(peak,len(y)-1) if y[i]>=half>y[i+1]),None)
    if left is None or right is None:return None
    a=x[left]+(half-y[left])*(x[left+1]-x[left])/(y[left+1]-y[left])
    b=x[right]+(half-y[right])*(x[right+1]-x[right])/(y[right+1]-y[right])
    return dict(center_sample_deg=float(x[peak]),fwhm_deg=float(b-a),background_linear=float(baseline),
                method='edge_background_linear_half_power_interpolation',independent_resolution_claim=False)


class TimedSpectrumFrame(tuple):
    """Preserve the four-item integration contract while retaining host arrival times."""
    def __new__(cls,frequency,power,nfft,samples,received_begin,received_end,epoch,
                *,rfi_valid_mask=None,raw_power_db=None,discontinuity=False,analysis_frame_id=None):
        obj=super().__new__(cls,(frequency,power,nfft,samples))
        obj.received_begin=received_begin;obj.received_end=received_end;obj.epoch=epoch
        obj.rfi_valid_mask=rfi_valid_mask
        obj.raw_power_db=raw_power_db
        obj.discontinuity=bool(discontinuity)
        obj.analysis_frame_id=analysis_frame_id
        return obj
