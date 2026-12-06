// Local input safeguards shared by the author controls and App host.
using System;
using System.Threading;

namespace SDRSharp.Average
{
    public unsafe partial class IFProcessor
    {
        public const long HistoryByteLimit = 128L * 1024 * 1024;
        public static int MaximumHistoryFrames(int fftSize) =>
            (int)Math.Max(1, Math.Min(10000, HistoryByteLimit / (8L * fftSize)));

        private static int BoundedHistoryFrames(int count, int fftSize) =>
            Math.Clamp(count, 1, Flags.UnlimitedAverage ? 10000 : MaximumHistoryFrames(fftSize));

        public void SetAverageFrames(int count)
        {
            lock (_lock)
            {
                count = BoundedHistoryFrames(count, Flags.Max_BufferSize);
                if (count == Flags.Average) return;
                Flags.Average = count;
                _frameHistoryFlat = null; _ringSize = 0;
                ResetBackground(); Reset();
            }
        }

        public void SetIntermediateFrames(int count)
        {
            lock (_lock)
            {
                count = Math.Clamp(count, 1, 10000);
                if (count == Flags.Intermediate_average) return;
                Flags.Intermediate_average = count;
                ResetBackground(); Reset();
            }
        }

        public void SetDcRemoval(bool enabled)
        {
            lock (_lock)
            {
                if (Flags.RemoveDC == enabled) return;
                Flags.RemoveDC = enabled;
                ResetBackground(); Reset();
            }
            _IFAverageWindow?.RefreshGraph();
        }

        public void SetMedianFilter(bool enabled)
        {
            lock (_lock)
            {
                enabled = enabled && !Flags.UnlimitedAverage;
                if (Flags.boolUseMedianFilter == enabled) return;
                Flags.boolUseMedianFilter = enabled;
                ResetBackground(); Reset();
            }
        }

        // A busy FFT worker must never hold the WinForms timer waiting for its lock.
        public bool TryReadUnlimitedProgress(out long frames, out double seconds)
        {
            frames = 0; seconds = 0;
            if (!Monitor.TryEnter(_lock)) return false;
            try { frames = _unlimitedFrames; seconds = _unlimitedSeconds; return true; }
            finally { Monitor.Exit(_lock); }
        }
    }
}
