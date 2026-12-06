using System;
using System.Collections.Concurrent;
using System.IO;
using System.Text.Json;
using System.Threading;

namespace SDRSharp.Average
{
    public unsafe partial class IFProcessor
    {
        private UnlimitedCheckpointWriter _checkpointWriter;
        private string _checkpointRun;
        private long _checkpointAfter, _checkpointFrames;
        private bool _checkpointStopped;
        private long _checkpointInputEpoch;
        private string _inputKind;
        private double? _inputScale;
        private JsonElement? _receiverConfig;
        private double _runRate;
        private long _runCenter;
        private bool _runRemoveDc;

        public object CheckpointStatus => _checkpointWriter?.Status;

        public void EnableCheckpoints(string directory)
        {
            lock (_lock) _checkpointWriter ??= new UnlimitedCheckpointWriter(directory);
        }

        public void SetCheckpointInput(long epoch, string kind, double scale, JsonElement? config)
        {
            lock (_lock)
            {
                _checkpointInputEpoch = epoch; _inputKind = kind; _inputScale = scale; _receiverConfig = config;
            }
        }

        public void CheckpointReceiverStopped()
        {
            lock (_lock) QueueUnlimitedCheckpoint("receiver_stopped", true);
        }

        private void BeginUnlimitedCheckpointRun()
        {
            _runRate = SampleRate;
            _runCenter = _control.CenterFrequency;
            _runRemoveDc = Flags.RemoveDC;
            _checkpointRun = DateTime.UtcNow.ToString("yyyyMMddTHHmmss") + "_" + Guid.NewGuid().ToString("N");
            _checkpointAfter = 0;
            _checkpointFrames = 0;
            _checkpointStopped = false;
        }

        private void QueueUnlimitedCheckpoint(string reason, bool force = false)
        {
            if (_checkpointWriter == null || _unlimitedFrames <= 0 || _runRate <= 0 ||
                (_checkpointFrames == _unlimitedFrames && _checkpointStopped == _unlimitedStopped && reason != "background_complete"))
                return;
            long now = Environment.TickCount64;
            if (!force && now < _checkpointAfter) return;
            var snapshot = UnlimitedSpectrumSnapshot(reason);
            if (_checkpointWriter.Submit("ifaverage_" + _checkpointRun + ".json", snapshot, _unlimitedFrames))
            {
                _checkpointFrames = _unlimitedFrames;
                _checkpointStopped = _unlimitedStopped;
            }
            _checkpointAfter = now + 60_000;
        }

        private object UnlimitedSpectrumSnapshot(string reason)
        {
            int n = _unlimitedMeanPower.Length;
            double[] frequency = new double[n], power = new double[n];
            for (int i = 0; i < n; i++)
            {
                frequency[i] = _runCenter - _runRate / 2 + i * _runRate / n;
                power[i] = _unlimitedMeanPower[i] / _runRate;
            }
            double[] background = !_unlimitedIsBackground && Flags.background_recorded && background_buffer?.Length == n
                ? (double[])background_buffer.Clone() : null;
            string kind = _unlimitedIsBackground
                ? (reason == "background_complete" ? "background" : "background_incomplete") : "target";
            return new {format_version = 1, mode = "unlimited_linear_power", frame_count = _unlimitedFrames,
                effective_seconds = _unlimitedSeconds, stopped = _unlimitedStopped, paused = !Flags.start_stop && !_unlimitedStopped,
                input_gap_events = _unlimitedInputGaps, capture_kind = kind,
                duration_seconds = (double?)null, fft_size = n, fft_window = "rectangular", sample_rate_hz = _runRate,
                center_frequency_hz = _runCenter, power_unit = _inputKind == "rsa_float32" ? "relative_API_IQ_unit_squared_per_Hz" : "dBFS/Hz",
                frequency_hz = frequency, mean_psd_linear = power, dc_removal = _runRemoveDc,
                excluded_bins = _runRemoveDc ? new[] {n / 2} : Array.Empty<int>(),
                background_applied_to_raw_psd = false, timing_reference = "accepted_samples_over_Fs_not_wall_time",
                accepted_scope = "since_last_reset; incomplete_FFT_and_paused_input_excluded",
                checkpoint_scope = "cumulative_since_run_start", run_id = _checkpointRun, reason,
                input_epoch = _checkpointInputEpoch, input_kind = _inputKind, iq_normalization_scale = _inputScale,
                receiver_config = _receiverConfig, background_display_amplitude = background, saved_utc = DateTime.UtcNow };
        }
    }

    internal sealed class UnlimitedCheckpointWriter
    {
        private readonly BlockingCollection<(string Name, object Snapshot, long Count)> _pending = new(4);
        private readonly Thread _thread;
        private readonly string _directory;
        private sealed record Outcome(string path, DateTime? saved_utc, long? frame_count, string error);
        private volatile Outcome _status = new(null, null, null, null);
        public object Status => _status;

        public UnlimitedCheckpointWriter(string directory)
        {
            _directory = directory;
            _thread = new Thread(Write) { IsBackground = true, Name = "IF Average checkpoint writer" };
            _thread.Start();
        }

        public bool Submit(string name, object snapshot, long count)
        {
            if (_pending.TryAdd((name, snapshot, count))) return true;
            _status = _status with { error = "Checkpoint writer queue is full" };
            return false;
        }

        private void Write()
        {
            foreach (var item in _pending.GetConsumingEnumerable())
            {
                try
                {
                    Directory.CreateDirectory(_directory);
                    string path = Path.Combine(_directory, item.Name), temp = path + ".tmp";
                    using (var stream = new FileStream(temp, FileMode.Create, FileAccess.Write, FileShare.None))
                    {
                        JsonSerializer.Serialize(stream, item.Snapshot);
                        stream.Flush(flushToDisk: true);
                    }
                    ReplaceCheckpoint(temp, path);
                    _status = new(path, DateTime.UtcNow, item.Count, null);
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
                {
                    _status = _status with { error = ex.Message };
                }
            }
        }

        private static void ReplaceCheckpoint(string temp, string path)
        {
            for (int attempt = 0; ; attempt++)
            {
                try { File.Move(temp, path, overwrite: true); return; }
                catch (Exception ex) when (attempt < 4 && (ex is IOException or UnauthorizedAccessException)
                    && (ex.HResult & 0xffff) is 5 or 32 or 33)
                {
                    Thread.Sleep(80);
                }
            }
        }

        public void Finish()
        {
            _pending.CompleteAdding();
            _thread.Join(900);
        }
    }
}
