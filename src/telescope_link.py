"""UI-thread adapter from astronomy clients to the existing calibrated PTZ loop."""
from datetime import datetime,timezone
import time
import astro_math as am
from telescope_coordinates import j2000_to_date,date_to_j2000


class TelescopeAppAdapter:
    def __init__(self,host,*,utc=lambda:datetime.now(timezone.utc)):
        self.host=host;self.utc=utc;self.owned_selection=None;self.owned_thread=None

    def _reading(self):
        h=self.host;ptz=h.ptz
        if ptz is None or not ptz.connected or not h._calibrated():
            raise RuntimeError('云台未连接或未完成标定')
        reading=ptz.latest
        # datetime.now and time.time use different Windows clock primitives;
        # tolerate sub-tick rounding, but never accept materially future data.
        if reading is None or not -.1<=self.utc().timestamp()-reading.get('t',0)<=1.5:
            raise RuntimeError('云台反馈过期，拒绝外部转向')
        return reading

    def position(self):
        try:
            reading=self._reading();h=self.host
            az,el=h._az_el_from_pan_tilt(reading['pan'],reading['tilt'])
            at=self.utc();jd=am.julian_day(at)
            ra,dec=am.alt_az_to_ra_dec(az,el,h._site_lat(),am.lst_deg(jd,h._site_lon()))
            ra,dec=date_to_j2000(ra,dec,at)
            return dict(ra_deg=ra,dec_deg=dec,frame='J2000',encoder_time=reading['t'])
        except (RuntimeError,ValueError,TypeError):
            return None

    def goto(self,ra,dec,*,track=False):
        from star_ptz_window import pointing_snapshot,reachable_pan_tilt
        h=self.host;reading=self._reading()
        jog=getattr(h,'_jog_thread',None)
        if h._goto_busy() or h._survey is not None or h._jog_mask or jog is not None and jog.is_alive():
            raise RuntimeError('App 正在转向、微调或扫描，拒绝外部目标')
        own_tracking=self.owned_selection is not None and h._selected is self.owned_selection
        if h.track_var.get() and not own_tracking:
            raise RuntimeError('App 正在跟踪其他目标，请先停止')
        at=self.utc();r,d=j2000_to_date(ra,dec,at)
        jd=am.julian_day(at);az,el=am.ra_dec_to_alt_az(r,d,h._site_lat(),am.lst_deg(jd,h._site_lon()))
        if el<=0:raise ValueError('外部目标位于地平线下')
        reachable_pan_tilt(pointing_snapshot(h._cfg),az,el,reading,h._pan_limits)
        selection=dict(kind='point',name=f'天文软件 RA {ra/15:.4f}h Dec {dec:+.3f}°',
                       ra=r,dec=d,coordinate_epoch='J2000',external_j2000=[ra,dec])
        h.chart.set_selection(selection);h._on_sky_select(selection)
        if not h._goto_selected(quiet=True):raise RuntimeError('云台闭环拒绝启动，请查看App状态')
        self.owned_selection=selection
        self.owned_thread=h._goto_thread
        if track:
            h.track_var.set(True);h._tracking_changed()
        elif own_tracking:
            h.track_var.set(False);h._tracking_changed()
        h._log('已接受天文软件目标；原校准、限位与闭环继续生效')

    def snapshot(self):
        h=self.host;position=self.position();at=self.utc()
        state=dict(connected=position is not None,sitelatitude=h._site_lat(),sitelongitude=h._site_lon(),
            siteelevation=float(h._cfg.get('alt',0)),siderealtime=am.lst_deg(am.julian_day(at),h._site_lon())/15.,
            utcdate=at.astimezone(timezone.utc).isoformat().replace('+00:00','Z'),
            tracking=bool(h.track_var.get()),slewing=bool(h._goto_busy()))
        outcome=getattr(h,'_goto_state',None)
        if outcome is not None:
            state.update(last_slew_arrived=bool(outcome.get('arrived')),
                last_slew_message=str(outcome.get('message','')))
        if position is not None:
            reading=h.ptz.latest;az,el=h._az_el_from_pan_tilt(reading['pan'],reading['tilt'])
            state.update(position,azimuth=az,altitude=el)
        return state

    def set_tracking(self,enabled):
        h=self.host
        self._reading()
        if not enabled:
            self.abort_owned();return
        if h._survey is not None or h._jog_mask or h._goto_busy():
            raise RuntimeError('App仍有运动或扫描，不能开启外部跟踪')
        if h._selected is not self.owned_selection or self.owned_selection is None:
            # Enter sidereal mode on the measured current direction. Do not
            # accidentally track a target previously selected in the local UI.
            position=self.position();ra,dec=position['ra_deg'],position['dec_deg']
            r,d=j2000_to_date(ra,dec,self.utc())
            selection=dict(kind='point',name='天文软件跟踪目标',ra=r,dec=d,
                coordinate_epoch='J2000',external_j2000=[ra,dec])
            h.chart.set_selection(selection);h._on_sky_select(selection);self.owned_selection=selection
        h.track_var.set(True);h._tracking_changed()
        # Enable the tracking mode on the measured current direction without
        # launching a redundant go-to before NINA sends its actual target.
        reading=h.ptz.latest
        h._last_track_azel=h._az_el_from_pan_tilt(reading['pan'],reading['tilt'])
        h._last_track_attempt=time.monotonic()

    def abort_owned(self):
        h=self.host
        own_thread=self.owned_thread is not None and h._goto_thread is self.owned_thread and h._goto_busy()
        if own_thread or self.owned_selection is not None and h._selected is self.owned_selection:
            h._stop_all()
        self.owned_selection=None;self.owned_thread=None
