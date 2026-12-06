"""Actual worker exposure and full-stream background regression tests."""
from collections import deque
import queue
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

from dsp import FrequencyAxis, IQChunkReader, blackman_harris_window, compute_power_spectrum, compute_hann_psd
from integration import BackgroundReference
from spectrum_window import SpectrumWindow
from rtl_sdr_receiver import IQSampleBlock


class BackgroundFullStreamTests(unittest.TestCase):
    def test_every_frame_contributes_with_its_exposure_in_linear_power(self):
        frequency=np.arange(8,dtype=float)
        reference=BackgroundReference(3.)
        reference.start({},[])
        self.assertTrue(reference.add(frequency,np.zeros(8),1.,{}))
        self.assertTrue(reference.add(frequency,np.full(8,10.),2.,{}))
        np.testing.assert_allclose(reference.reference_linear(),7.,rtol=1e-12)
        self.assertEqual(reference.frame_count,2)
        self.assertTrue(reference.finished)

    def test_one_minute_background_reduces_noise_as_all_ffts_are_averaged(self):
        rng=np.random.default_rng(20261115)
        dt=16384/2e6
        frames=int(np.ceil(60/dt))
        frequency=np.linspace(1419.5,1421.5,512)
        reference=BackgroundReference(60)
        reference.start({},[])
        for _ in range(frames):
            power=rng.exponential(1.,frequency.size)
            reference.add(frequency,10*np.log10(power),dt,{})
        corrected=reference.corrected_db(frequency,np.ones(frequency.size),1.)[0]
        self.assertLess(float(np.std(corrected)),.09)
        self.assertEqual(reference.frame_count,frames)
        self.assertTrue(reference.finished)

    def test_protected_bins_interpolate_and_saved_reference_roundtrips(self):
        frequency=np.arange(5,dtype=float)
        reference=BackgroundReference(2)
        reference.start({'nfft':5},[(2,2)])
        for _ in range(2):
            reference.add(frequency,10*np.log10([1,2,100,4,5]),1,{'nfft':5})
        np.testing.assert_allclose(reference.reference_linear(),[1,2,3,4,5],rtol=1e-12)
        payload=reference.to_json()
        self.assertEqual(payload['reference_method'],'time_weighted_linear_mean')
        restored=BackgroundReference()
        restored.load_json(payload)
        np.testing.assert_array_equal(restored.reference_linear(),reference.reference_linear())

    def test_invalid_exposure_never_advances_capture(self):
        reference=BackgroundReference(1)
        reference.start({},[])
        for seconds in (0.,-1.,float('nan')):
            self.assertFalse(reference.add(np.arange(5),np.zeros(5),seconds,{}))
        self.assertEqual(reference.frame_count,0)
        self.assertEqual(reference.elapsed_seconds,0)


class RtlContinuousWorkerTests(unittest.TestCase):
    def test_gap_discards_partial_fft_without_changing_tuple_queue_contract(self):
        source=queue.Queue()
        for first,count in ((0,300),(1000,400),(1400,300)):
            i=np.arange(first,first+count,dtype=np.int16)
            item=IQSampleBlock(i,-i,first)
            self.assertEqual(len(item),2)
            self.assertIs(item[0],i)
            source.put(item)
        reader=IQChunkReader(source,threading.Event(),None)
        frame=np.empty(512,dtype=np.complex64)
        self.assertTrue(reader.read_into(frame,512))
        expected=np.arange(1000,1512,dtype=np.float32)*(1-1j)/32512.
        np.testing.assert_allclose(frame,expected,atol=1e-7)
        self.assertEqual(reader.discontinuities,1)
        self.assertEqual(reader.discarded_partial_samples,300)

    def test_actual_rtl_worker_integrates_every_complete_fft_in_stream(self):
        nfft,frames=16384,12
        rng=np.random.default_rng(20261115)
        i=rng.integers(-8000,8000,nfft*frames,dtype=np.int16)
        q=rng.integers(-8000,8000,nfft*frames,dtype=np.int16)
        chunks=queue.Queue()
        for first in range(0,i.size,21001):
            chunks.put((i[first:first+21001],q[first:first+21001]))
        worker=SimpleNamespace(
            receiver=SimpleNamespace(continuous_fft=False,initialized=True,last_error='',dropped_chunks=0),
            iq_queue=chunks,analysis_stop=threading.Event(),analysis_epoch=0,
            analysis_nfft=nfft,analysis_fft_rate=23.,sample_rate_hz=2e6,center_hz=1420.5e6,
            iq_balancer=SimpleNamespace(enabled=False,reset=lambda:None),frequency_axis=FrequencyAxis(),
            rfi_excise_enabled=False,analysis_lock=threading.Lock(),integration_pending=deque(),
            analysis_frames=0,analysis_samples=0,_append_iq=lambda a,b:None)
        errors=[]
        def run():
            try: SpectrumWindow._analysis_loop(worker)
            except Exception as error: errors.append(error)
        thread=threading.Thread(target=run)
        thread.start()
        deadline=time.monotonic()+.5
        while worker.analysis_frames<frames and time.monotonic()<deadline:
            time.sleep(.005)
        worker.analysis_stop.set();thread.join(timeout=2)
        self.assertFalse(errors,errors)
        self.assertEqual(worker.analysis_frames,frames)
        self.assertEqual(worker.analysis_samples,i.size)
        self.assertAlmostEqual(sum(x[3] for x in worker.integration_pending)/2e6,i.size/2e6)
        for index,(_,power,_,exposure_samples) in enumerate(worker.integration_pending):
            frame=(i[index*nfft:(index+1)*nfft].astype(np.float32)+
                   1j*q[index*nfft:(index+1)*nfft].astype(np.float32))/32512.
            expected=compute_hann_psd(frame,2e6,remove_dc=True)
            np.testing.assert_allclose(power,expected,atol=2e-5)
            self.assertEqual(exposure_samples,nfft)
