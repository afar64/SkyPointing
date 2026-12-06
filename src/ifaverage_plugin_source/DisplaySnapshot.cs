namespace SDRSharp.Average
{
    public sealed class DisplaySnapshot
    {
        public double[] Values;
        public int CurrentSampleCount;
        public int TargetSampleCount;
        public int BufferFrameSize;
        public double MeasuredFrameTime;
        public long ReceivedSamples, ProcessedSamples, DroppedSamples, ProcessedFfts, QueueDroppedBlocks;
        public int PendingSamples;
        public long ResetDiscardedSamples;
        public string InputStatus = "";
        public bool UnlimitedAverage,UnlimitedStopped;
        public bool RemoveDC;
        public long UnlimitedFrameCount;
        public double UnlimitedEffectiveSeconds;
    }
}
