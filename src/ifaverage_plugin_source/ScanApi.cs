using System;
using System.Diagnostics;
using System.Collections.Generic;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace SDRSharp.Average
{
    public unsafe partial class IFProcessor
    {
        private readonly string _scanInstance=Guid.NewGuid().ToString("N");
        private long _scanCenter;
        private double _scanRate;
        private bool _scanPlaying;
        private long _scanLastFft;
        private long _scanPausedObserved;
        private bool _scanFrameAccepted;
        public void NotifyScanPaused()
        {
            System.Threading.Interlocked.Exchange(ref _scanPausedObserved,1);
            lock(_lock)FailScan("integration_paused");
        }
        private ScanPointState _scanPoint;
        private readonly HashSet<string> _scanUsedIds=new HashSet<string>();
        private class ScanPower
        {
            public readonly double[] Sum;
            public long Frames;
            public double FirstUtc, LastUtc;

            public ScanPower(int size) { Sum = new double[size]; }

            public void RecordFrame(double utc)
            {
                if (Frames == 0) FirstUtc = utc;
                LastUtc = utc;
                Frames++;
            }

            public double[] Mean()
            {
                if (Frames == 0) return null;
                var mean = new double[Sum.Length];
                for (int i = 0; i < mean.Length; i++) mean[i] = Sum[i] / Frames;
                return mean;
            }
        }

        private sealed class ScanPointState : ScanPower
        {
            public string Id,Config,State="collecting",Reason="";
            public long StartTick,EndTick,DroppedAtStart;
            public long FinalDropped;
            public double[] Compatible;
            public object Configuration;
            public double Rate;
            public DateTime StartedUtc;
            public readonly ScanPower[] Segments;
            public long BoundaryExcludedFrames;

            public ScanPointState(int size, int segmentCount) : base(size)
            {
                if (segmentCount == 1) return;
                Segments = new ScanPower[segmentCount];
                for (int i = 0; i < segmentCount; i++) Segments[i] = new ScanPower(size);
            }

            public int SegmentAt(long tick) => (int)Math.Min(Segments.Length - 1,
                (tick - StartTick) * Segments.Length / (EndTick - StartTick));
        }
        public void SetScanMetadata(long center,double rate,bool playing)
        {
            lock(_lock)
            {
                if(_scanCenter!=center || _scanRate!=rate || _scanPlaying!=playing)FailScan("source_configuration_changed");
                _scanCenter=center;_scanRate=rate;_scanPlaying=playing;
            }
        }
        private string ScanConfigId => $"{_scanInstance}:{_scanCenter}:{_scanRate:R}:{Flags.Max_BufferSize}:{Flags.Intermediate_average}:{Flags.Average}:{Flags.boolUseMedianFilter}:{Flags.UseSavitzkyGolay}:{Flags.UnlimitedAverage}:{Flags.RemoveDC}";
        private void FailScan(string reason)
        {
            if(_scanPoint!=null && _scanPoint.State=="collecting")
            { _scanPoint.State="failed";_scanPoint.Reason=reason;_scanPoint.FinalDropped=DroppedSamples-_scanPoint.DroppedAtStart; }
        }
        private void CheckScan()
        {
            var p=_scanPoint;if(p==null || p.State!="collecting")return;
            long now=Stopwatch.GetTimestamp();
            if(p.Config!=ScanConfigId || !_scanPlaying || !Enabled || !Flags.start_stop || _disposed)
                FailScan("configuration_changed_or_paused");
            else if(System.Threading.Interlocked.Read(ref _scanPausedObserved)!=0)FailScan("integration_paused");
            else if(DroppedSamples!=p.DroppedAtStart)FailScan("input_queue_loss");
            else if((_scanLastFft==0 ? now-p.StartTick : now-_scanLastFft)>2*Stopwatch.Frequency)FailScan("input_stalled");
            else if(now>=p.EndTick)
            {
                long oldest=0,worker=System.Threading.Interlocked.Read(ref _scanWorkerReceiptTick);
                if(worker>=p.StartTick && worker<=p.EndTick)oldest=worker;
                foreach(var block in _dataQueue)
                    if(block.ReceiptTick>=p.StartTick && block.ReceiptTick<=p.EndTick && (oldest==0 || block.ReceiptTick<oldest))oldest=block.ReceiptTick;
                if(oldest>0)
                {
                    if(now-oldest>Stopwatch.Frequency*.75)FailScan("processing_backlog");
                    return;
                }
                if(now<p.EndTick+(long)(.85*Stopwatch.Frequency))return;
                if (p.Frames == 0) { FailScan("no_complete_fft"); return; }
                if (p.Segments != null && Array.Exists(p.Segments, x => x.Frames == 0))
                { FailScan("empty_segment"); return; }
                p.State="complete";
                p.FinalDropped=DroppedSamples-p.DroppedAtStart;
            }
        }
        private void OnScanFrame(double[] raw,int n,long begin,long end)
        {
            _scanFrameAccepted=false;
            long now=Stopwatch.GetTimestamp();var before=_scanPoint;
            if(before!=null && before.State=="collecting")
            {
                if(_scanLastFft>0 && now-_scanLastFft>2*Stopwatch.Frequency)FailScan("input_stalled");
                if(begin>=before.StartTick && end<=before.EndTick && now-begin>Stopwatch.Frequency*.75)FailScan("processing_backlog");
            }
            CheckScan();_scanLastFft=now;var p=_scanPoint;
            if(p==null || p.State!="collecting")return;
            if(begin<p.StartTick || end>p.EndTick || end<begin)return;
            if(_scanLastFft-begin>Stopwatch.Frequency*.75){FailScan("processing_backlog");return;}
            ScanPower segment = null;
            if (p.Segments != null)
            {
                int index = p.SegmentAt(begin);
                if (index != p.SegmentAt(end)) { p.BoundaryExcludedFrames++; return; }
                segment = p.Segments[index];
            }
            double scale = 1.0 / (n * _scanRate);
            for(int i=0;i<n;i++)
            {
                if(!double.IsFinite(raw[i]) || raw[i]<0){FailScan("invalid_fft_power");return;}
                double power = raw[i] * scale;
                p.Sum[i] += power;
                if (segment != null) segment.Sum[i] += power;
            }
            double utc=p.StartedUtc.Subtract(DateTime.UnixEpoch).TotalSeconds+(end-p.StartTick)/(double)Stopwatch.Frequency;
            p.RecordFrame(utc);
            segment?.RecordFrame(utc);
            _scanFrameAccepted = segment == null;
        }
        private void CaptureScanCompatible()
        {
            var p=_scanPoint;
            if(!_scanFrameAccepted || p==null || p.State!="collecting")return;
            p.Compatible ??= new double[p.Sum.Length];
            for(int i=0;i<p.Sum.Length;i++)p.Compatible[i]=_movingAverageBuffer[i]*_movingAverageBuffer[i]/p.Rate;
        }
        private object ScanConfiguration() => new {source_mode="SDRSharp IF Average",center_frequency_hz=_scanCenter,
            sample_rate_hz=_scanRate,nfft=Flags.Max_BufferSize,intermediate_frames=Flags.Intermediate_average,
            dynamic_groups=Flags.Average,fft_window="rectangular",spectrum_backend="sdrsharp_ifaverage_rectangular_v1",
            power_unit="dBFS/Hz",unlimited_average=Flags.UnlimitedAverage,dc_removal=Flags.RemoveDC,
            excluded_bins=Flags.RemoveDC?new[]{Flags.Max_BufferSize/2}:Array.Empty<int>(),
            rf_gain_authority="external_fixed_gain_user_confirmation"};
        public string HandleScanRequest(string text)
        {
            try
            {
                using var json=JsonDocument.Parse(text);var r=json.RootElement;
                string command=r.GetProperty("command").GetString();
                if(r.TryGetProperty("protocol",out var ver) && ver.GetInt32()!=1)throw new ArgumentException("unsupported_protocol");
                lock(_lock)
                {
                    CheckScan();long now=Stopwatch.GetTimestamp();
                    if(command=="status")
                    {
                        bool fresh=_scanLastFft>0 && now-_scanLastFft<2*Stopwatch.Frequency;
                        return JsonSerializer.Serialize(new {ok=true,protocol=1,instance_id=_scanInstance,config_id=ScanConfigId,
                            config=ScanConfiguration(),playing=_scanPlaying,enabled=Enabled && Flags.start_stop,
                            fresh,ready=fresh && _scanPlaying && Enabled && Flags.start_stop && !Flags.multiple_save && !Flags.background_recording,
                            input_age_seconds=_scanLastFft==0 ? (double?)null:(now-_scanLastFft)/(double)Stopwatch.Frequency,
                            dropped_samples=DroppedSamples,queued_samples=QueuedSamples,max_segments=8});
                    }
                    string id=r.GetProperty("point_id").GetString();
                    if(id==null || !Regex.IsMatch(id,"^[A-Za-z0-9_-]{1,100}$"))throw new ArgumentException("invalid_point_id");
                    if(command=="begin")
                    {
                        if(_scanPoint!=null && _scanPoint.Id==id)return ScanReply();
                        if(_scanUsedIds.Contains(id))throw new InvalidOperationException("point_id_reused");
                        if(_scanUsedIds.Count>=4096)throw new InvalidOperationException("restart_plugin_session_after_4096_points");
                        if(_scanPoint!=null && _scanPoint.State=="collecting")throw new InvalidOperationException("point_busy");
                        double duration=r.GetProperty("duration_seconds").GetDouble();
                        if(!double.IsFinite(duration) || duration<1 || duration>120)throw new ArgumentException("duration_out_of_range");
                        int segmentCount = r.TryGetProperty("segment_count", out var count) ? count.GetInt32() : 1;
                        if (segmentCount < 1 || segmentCount > 8 || duration < segmentCount
                            || (segmentCount > 1 && Flags.Max_BufferSize > 8192))
                            throw new ArgumentException("segment_count_or_duration_out_of_range");
                        if(r.GetProperty("expected_config_id").GetString()!=ScanConfigId)throw new InvalidOperationException("configuration_mismatch");
                        if(!_scanPlaying || !Enabled || !Flags.start_stop || _disposed || _IFAverageWindow==null || _IFAverageWindow.IsDisposed
                            || Flags.multiple_save || Flags.background_recording || _scanLastFft==0 || now-_scanLastFft>2*Stopwatch.Frequency)
                            throw new InvalidOperationException("receiver_or_ifaverage_not_ready");
                        if(_scanRate<=0 || _scanCenter<=0 || Flags.Max_BufferSize>65536)throw new InvalidOperationException("invalid_or_oversized_fft_configuration");
                        if(!Flags.UnlimitedAverage && (long)Flags.Max_BufferSize*Math.Max(1,Flags.Average)*8>128L*1024*1024)
                            throw new InvalidOperationException("IF_average_history_exceeds_128_MiB");
                        // Receipt timestamps isolate segmented power without clearing the live spectrum or IQ queue.
                        if (segmentCount == 1) Reset();
                        System.Threading.Interlocked.Exchange(ref _scanPausedObserved,0);
                        long startTick = Stopwatch.GetTimestamp();
                        _scanPoint=new ScanPointState(Flags.Max_BufferSize, segmentCount) {Id=id,Config=ScanConfigId,StartTick=startTick,
                            EndTick=startTick+(long)(duration*Stopwatch.Frequency),DroppedAtStart=DroppedSamples,
                            StartedUtc=DateTime.UtcNow,Rate=_scanRate,Configuration=ScanConfiguration()};
                        _scanUsedIds.Add(id);
                    }
                    else if(command!="poll" && command!="cancel")throw new ArgumentException("unknown_command");
                    if(_scanPoint==null || _scanPoint.Id!=id)throw new InvalidOperationException("point_id_mismatch");
                    if(command=="cancel" && _scanPoint.State=="collecting")
                    { _scanPoint.State="cancelled";_scanPoint.FinalDropped=DroppedSamples-_scanPoint.DroppedAtStart; }
                    return ScanReply();
                }
            }
            catch(Exception e) when(e is JsonException || e is ArgumentException || e is InvalidOperationException || e is KeyNotFoundException || e is FormatException)
            {return JsonSerializer.Serialize(new {ok=false,protocol=1,error_code=e.Message,message=e.Message});}
        }
        private string ScanReply()
        {
            var p=_scanPoint;
            bool complete = p.State == "complete";
            object[] segments = null;
            if (complete && p.Segments != null)
            {
                segments = Array.ConvertAll(p.Segments, segment => (object)new {
                    frame_count = segment.Frames,
                    effective_seconds = segment.Frames * segment.Sum.Length / p.Rate,
                    first_callback_utc_unix = segment.FirstUtc, last_callback_utc_unix = segment.LastUtc,
                    mean_power_linear = segment.Mean()
                });
            }
            return JsonSerializer.Serialize(new {ok=true,protocol=1,instance_id=_scanInstance,point_id=p.Id,
                state=p.State,reason=p.Reason,config_id=p.Config,config=p.Configuration,frame_count=p.Frames,
                effective_seconds=p.Frames*p.Sum.Length/p.Rate,started_utc=p.StartedUtc,
                first_callback_utc_unix=p.Frames==0?(double?)null:p.FirstUtc,last_callback_utc_unix=p.Frames==0?(double?)null:p.LastUtc,
                mean_power_linear=complete?p.Mean():null,if_average_power_linear=p.Compatible,
                segments, boundary_excluded_frames = p.BoundaryExcludedFrames,
                dropped_samples=p.State=="collecting"?DroppedSamples-p.DroppedAtStart:p.FinalDropped,
                timing_reference="host_SDRSharp_callback_not_ADC_timestamp",power_unit="dBFS/Hz"});
        }
    }
}
