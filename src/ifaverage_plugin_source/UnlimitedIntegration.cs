// Local extension to Daniel M. Kaminski's IF Average plugin: all-frame power mean.
using System;
using System.Globalization;
using System.IO;
using System.Text.Json;

namespace SDRSharp.Average
{
    public unsafe partial class IFProcessor
    {
        private double[] _unlimitedMeanPower;
        private long _unlimitedFrames;
        private double _unlimitedSeconds;
        private long _unlimitedInputGaps;
        private bool _unlimitedIsBackground;
        private volatile bool _unlimitedStopped;
        public long UnlimitedFrameCount { get { lock(_lock)return _unlimitedFrames; } }
        public double UnlimitedEffectiveSeconds { get { lock(_lock)return _unlimitedSeconds; } }
        public long UnlimitedStorageBytes { get { lock(_lock)return (_unlimitedMeanPower?.LongLength??0)*8; } }
        public bool UnlimitedStopped => _unlimitedStopped;
        public long UnlimitedInputGaps { get { lock(_lock)return _unlimitedInputGaps; } }

        public void SetUnlimitedMode(bool enabled)
        {
            lock(_lock)
            {
                if(Flags.UnlimitedAverage==enabled)return;
                QueueUnlimitedCheckpoint("mode_changed", true);
                Flags.UnlimitedAverage=enabled;
                Flags.Average=BoundedHistoryFrames(Flags.Average,Flags.Max_BufferSize);
                Flags.multiple_save=false;
                Flags.background_recorded=Flags.background_recording=false;
                Flags.BackgroundFileName="";
                if(enabled)Flags.boolUseMedianFilter=false;
                _frameHistoryFlat=null;_ringSize=0;
                Reset();
                Flags.start_stop=true;
            }
            _IFAverageWindow?.RefreshGraph();
        }

        public void SetIntegrationPaused(bool paused)
        {
            lock(_lock)
            {
                if(Flags.UnlimitedAverage && _unlimitedStopped)return;
                Flags.start_stop=!paused;
                ResetInputContinuity();
                if(paused)NotifyScanPaused();
            }
            _IFAverageWindow?.RefreshGraph();
        }

        public void StopUnlimitedIntegration()
        {
            lock(_lock)
            {
                if(!Flags.UnlimitedAverage)return;
                _unlimitedStopped=true;Flags.start_stop=false;
                Flags.background_recording=false;
                ResetInputContinuity();
                QueueUnlimitedCheckpoint("manual_stop", true);
            }
            _IFAverageWindow?.RefreshGraph();
        }

        public void BeginBackgroundCapture()
        {
            lock(_lock)
            {
                ResetBackground();Reset();
                Flags.background_recording=true;Flags.background_recorded=false;Flags.start_stop=true;
            }
        }

        public void DiscardIncompleteInput()
        {
            lock(_lock)
            {
                ResetInputContinuity();
                if(Flags.UnlimitedAverage)_unlimitedInputGaps++;
            }
        }

        private void ResetUnlimitedState()
        {
            QueueUnlimitedCheckpoint("reset", true);
            _unlimitedFrames=0;_unlimitedSeconds=0;_unlimitedStopped=false;
            _unlimitedInputGaps=0;
            _unlimitedIsBackground=false;
            _unlimitedMeanPower=null;
        }

        private void AddUnlimitedPower(int n)
        {
            if(_unlimitedMeanPower==null)_unlimitedMeanPower=new double[n];
            if(_unlimitedFrames==0)
            {
                _unlimitedIsBackground=Flags.background_recording;
                BeginUnlimitedCheckpointRun();
            }
            _unlimitedFrames=checked(_unlimitedFrames+1);
            // raw |FFT|^2/N has the square of the original plugin amplitude scale.
            // The online mean has fixed storage and does not grow a long-running sum.
            double weight=1.0/_unlimitedFrames;
            for(int i=0;i<n;i++)
            {
                double value=_rawPowerFrame[i]/n;
                _unlimitedMeanPower[i]+=(value-_unlimitedMeanPower[i])*weight;
                _movingAverageBuffer[i]=Math.Sqrt(Math.Max(_unlimitedMeanPower[i],0));
            }
            if(SampleRate>0)_unlimitedSeconds+=n/SampleRate;
            _avgCount=1; // Existing graph availability flag; progress uses the 64-bit count.
            for(int i=0;i<n;i++)ProcessBin(i);
            CaptureScanCompatible();
            if(Flags.UseSavitzkyGolay)ApplySavitzkyGolay(_PostProcPtr,n);
            _IFAverageWindow?.RefreshGraph();
            if(Flags.background_recording && _unlimitedFrames>=(long)Math.Max(1,Flags.Average)*Math.Max(1,Flags.Intermediate_average))
            {
                Flags.background_recording=false;Flags.background_recorded=true;
                Flags.BackgroundFileName="Internal Buffer (power mean)";
                QueueUnlimitedCheckpoint("background_complete", true);
                ResetAccumulator(); // Preserve the completed reference; target starts empty.
            }
            else QueueUnlimitedCheckpoint("periodic");
        }

        public void SaveUnlimitedSpectrum(string path)
        {
            object snapshot;
            lock(_lock)
            {
                if(!Flags.UnlimitedAverage || _unlimitedFrames==0 || SampleRate<=0)
                    throw new InvalidOperationException("No unlimited spectrum with a known sample rate");
                snapshot=UnlimitedSpectrumSnapshot("manual_export");
            }
            string temporary=path+"."+Guid.NewGuid().ToString("N")+".tmp";
            File.WriteAllText(temporary,JsonSerializer.Serialize(snapshot));File.Move(temporary,path,true);
        }
    }
}
