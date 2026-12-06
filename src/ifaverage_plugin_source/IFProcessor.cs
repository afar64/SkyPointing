/****************************************************************************** 
 * * PROGRAM NAME:  SDR AVE 
 * CLASS:           IFProcessor 
 * VERSION:         3.x.x 
 * DESCRIPTION:   Advanced Signal Averaging Plugin for #SDR (SDRSharp) 
 * AUTHOR:        Daniel M. Kamiński 
 * LOCATION:      Lublin 2026, Poland 
 * ------------------------------------------------------------------------ 
 * Copyright (c) 2026 Daniel M. Kamiński. All rights reserved. 
 ******************************************************************************/

using SDRSharp.Common;
using SDRSharp.Radio;
using System;
using System.Buffers;
using System.Diagnostics;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using System.Windows.Forms;

namespace SDRSharp.Average
{
    public unsafe partial class IFProcessor : IIQProcessor, IDisposable
    {
        private DateTime _lastSaveTime = DateTime.MinValue;

        public delegate void MyEventHandler(bool value);
        public static event MyEventHandler Recording;

        private ISharpControl _control;
        public IFAverageWindow _IFAverageWindow;
        private readonly object _lock = new object();
        private volatile bool _isReconfiguring;


        private volatile bool _enabled;
        private volatile bool _disposed;
        public bool Enabled
        {
            get => _enabled;
            set
            {
                lock (_lock)
                {
                    if (_enabled == value || _disposed) return;
                    _enabled = value;
                    ResetInputContinuity();
                }
            }
        }
        public double SampleRate { get; set; }

        private UnsafeBuffer _PostProcBuffer;
        private double* _PostProcPtr;
        private UnsafeBuffer _FFTWorkBuffer;
        private Complex* _FFTWorkPtr;
        private UnsafeBuffer ExportBuffer;
        private double* _ExportPtr;

        private double[] background_buffer;
        private int _avgCount = 0;
        private double[] _intermediateSumBuffer;
        private int _intermediateCounter = 0;

        // ZAMIENIAMY jagged na flat + prosty ring
        private double[] _frameHistoryFlat;     // rozmiar: Average * len
        private double[] _sumBuffer;
        private double[] _movingAverageBuffer;
        private int _ringSize = 0;
        private int _historyWriteIndex = 0;
        private int _currentHistoryCount = 0;

        // Median – ręczny, bez Sort
        private double[][] _medianHistory;      // zostawiamy na razie (można później spłaszczyć)
        private double[] _medianSortBuffer;     // niepotrzebne przy ręcznym medianie
        private int _medianBufferSize = 5;
        private int _medianIndex = 0;

        private double[] _currentFrame;         // prealokowana

        private DateTime _lastProcessTime = DateTime.MinValue;


        private double[] _rawPowerFrame;        // po FFT, przed jakimkolwiek uśrednianiem

        public FFT mFFT;


        // Savitzky-Golay coefficients
        private static readonly double[] SG_Coeffs = { -3.0 / 35.0, 12.0 / 35.0, 17.0 / 35.0, 12.0 / 35.0, -3.0 / 35.0 };


        // Kolejka do przekazywania danych między wątkami
        private sealed class InputBlock
        {
            public Complex[] Buffer;
            public int Length;
            public long First;
            public long Epoch;
            public long ReceiptTick;
        }
        private const int QueueSampleLimit = 2 * 1024 * 1024;
        private readonly BlockingCollection<InputBlock> _dataQueue =
            new BlockingCollection<InputBlock>(new ConcurrentQueue<InputBlock>(), 256);
        private readonly object _inputGate = new object();
        private readonly ArrayPool<Complex> _pool = ArrayPool<Complex>.Shared;
        private Complex[] _fftInput;
        private int _frameFill;
        private long _frameReceiptBeginTick,_frameReceiptEndTick;
        private long _scanWorkerReceiptTick;
        private long _nextSample = -1;
        private long _inputEpoch;
        private long _sourcePosition;
        private long _receivedSamples, _processedSamples, _droppedSamples, _processedFfts;
        private long _queueDroppedBlocks, _resetDiscardedSamples;
        private int _queuedSamples;
        public long ReceivedSamples => Interlocked.Read(ref _receivedSamples);
        public long ProcessedSamples => Interlocked.Read(ref _processedSamples);
        public long DroppedSamples => Interlocked.Read(ref _droppedSamples);
        public long ProcessedFfts => Interlocked.Read(ref _processedFfts);
        public long QueueDroppedBlocks => Interlocked.Read(ref _queueDroppedBlocks);
        public long ResetDiscardedSamples => Interlocked.Read(ref _resetDiscardedSamples);
        public int PendingSamples => Volatile.Read(ref _frameFill);
        public int QueuedSamples => Volatile.Read(ref _queuedSamples);
        private Thread _workerThread;
        private volatile bool _running;


        double ave_estimated_time;
        private List<double> _etaHistory = new List<double>();
        private double _stableMeasuredTime;

        private DateTime _lastFpsUpdate = DateTime.MinValue;
        private int _fftFramesThisSecond = 0;
        private double _currentFps = 0.0;

        // === STATYSTYKI WEJŚCIA SDR# ===
        private long _lastInputStatTick = Stopwatch.GetTimestamp();
        private long _totalProcessCalls = 0;
        private long _totalSamplesReceived = 0;
        private readonly string _diagnosticsPath = Environment.GetEnvironmentVariable("IFAVERAGE_DIAGNOSTICS_PATH");
        private readonly string _bridgeStatusPath = Environment.GetEnvironmentVariable("IFAVERAGE_BRIDGE_STATUS_PATH");
        private long _lastInputTimestamp;
        private long _lastBridgeStatusRead;
        private string _bridgeFailure = "";
        private readonly object _bridgeStatusGate = new object();

        // ===================================================================
        // Constructor
        // ===================================================================
        public IFProcessor(ISharpControl control)
        {
            _control = control;
            mFFT = new FFT();
            SetBuffers(Flags.Max_BufferSize);
            Reset();
            ClearBuffers();

            // URUCHAMIAMY OSOBNY WĄTEK OBLICZENIOWY
            _running = true;
            _workerThread = new Thread(CalculationLoop) { IsBackground = true, Priority = ThreadPriority.AboveNormal,
                Name = "IF Average FFT worker" };
            _workerThread.Start();


        }

        // ===================================================================
        // SetBuffers – alokujemy stały ring buffer RAZ
        // ===================================================================
        // ===================================================================
        // SetBuffers – zoptymalizowana wersja pod wydajność
        // ===================================================================
        public void SetBuffers(int size)
        {
            lock (_lock)
            {
                _isReconfiguring = true;
                try
                {
                    if (size < 64 || (size & (size - 1)) != 0 || size > 1048576)
                        throw new ArgumentOutOfRangeException(nameof(size), "FFT must be a power of two, 64..1048576.");
                    QueueUnlimitedCheckpoint("fft_size_changed", true);
                    ResetInputContinuity();
                    Flags.Max_BufferSize = size;
                    Flags.Average = BoundedHistoryFrames(Flags.Average, size);
                    Flags.background_recorded = Flags.background_recording = false;
                    Flags.BackgroundFileName = "";
                    _frameHistoryFlat = null;
                    _fftInput = new Complex[size];
                    mFFT.InitBuffers(size);
                    mFFT.PrepareFFT();

                    _rawPowerFrame = new double[size];

                    // Buffery UnsafeBuffer
                    if (_PostProcBuffer != null) _PostProcBuffer.Dispose();
                    _PostProcBuffer = UnsafeBuffer.Create(size, sizeof(double));
                    _PostProcPtr = (double*)_PostProcBuffer;

                    if (_FFTWorkBuffer != null) _FFTWorkBuffer.Dispose();
                    _FFTWorkBuffer = UnsafeBuffer.Create(size, sizeof(Complex));
                    _FFTWorkPtr = (Complex*)_FFTWorkBuffer;

                    if (ExportBuffer != null) ExportBuffer.Dispose();
                    ExportBuffer = UnsafeBuffer.Create(size, sizeof(double));
                    _ExportPtr = (double*)ExportBuffer;

                    // Podstawowe bufory
                    _intermediateSumBuffer = new double[size];
                    background_buffer = new double[size];
                    _currentFrame = new double[size];

                    _avgCount = 0;
                    _intermediateCounter = 0;
                    ResetUnlimitedState();

                    // SumBuffer i MovingAverageBuffer (używane przy ring bufferze)
                    if (_sumBuffer == null || _sumBuffer.Length != size)
                    {
                        _sumBuffer = new double[size];
                        _movingAverageBuffer = new double[size];
                    }

                    // Reset ring buffera – wymusimy ponowną alokację przy pierwszej zmianie Average
                    _ringSize = 0;
                    _historyWriteIndex = 0;
                    _currentHistoryCount = 0;

                    // Median filter buffers
                    if (_medianHistory == null || _medianHistory.Length != _medianBufferSize ||
                        (_medianHistory.Length > 0 && _medianHistory[0].Length != size))
                    {
                        _medianHistory = new double[_medianBufferSize][];
                        for (int i = 0; i < _medianBufferSize; i++)
                            _medianHistory[i] = new double[size];
                    }
                    else
                    {
                        // Tylko czyszczenie, jeśli rozmiar się zgadza
                        for (int i = 0; i < _medianBufferSize; i++)
                            Array.Clear(_medianHistory[i], 0, size);
                    }

                    _medianIndex = 0;

                    // Wyczyść główne bufory
                    Array.Clear(_intermediateSumBuffer, 0, size);
                    Array.Clear(_sumBuffer, 0, size);
                    Array.Clear(_movingAverageBuffer, 0, size);
                    Array.Clear(_currentFrame, 0, size);

                    //  _isFirstFrame = true;
                }
                finally
                {
                    _isReconfiguring = false;
                }
            }
        }

        // ===================================================================
        // UpdateMovingAverage – prawdziwa średnia z ostatnich N ramek
        // ===================================================================
        private void UpdateMovingAverage(double[] newFrame, int len)
        {
            int avg = BoundedHistoryFrames(Flags.Average, len);
            Flags.Average = avg;

            // Re-alokacja tylko gdy zmieni się rozmiar Average
            if (_ringSize != avg)
            {
                _frameHistoryFlat = new double[checked(avg * len)];
                Array.Clear(_sumBuffer, 0, len);
                Array.Clear(_movingAverageBuffer, 0, len);

                _ringSize = avg;
                _historyWriteIndex = 0;
                _currentHistoryCount = 0;
            }

            int offset = _historyWriteIndex * len;   // start bieżącej ramki w flat array

            bool isFull = (_currentHistoryCount >= avg);

            for (int i = 0; i < len; i++)
            {
                if (isFull)
                    _sumBuffer[i] -= _frameHistoryFlat[offset + i];

                _sumBuffer[i] += newFrame[i];
                _frameHistoryFlat[offset + i] = newFrame[i];
            }

            _historyWriteIndex = (_historyWriteIndex + 1) % _ringSize;

            if (!isFull)
                _currentHistoryCount++;

            double divisor = _currentHistoryCount;
            for (int i = 0; i < len; i++)
                _movingAverageBuffer[i] = _sumBuffer[i] / divisor;
        }

        // Clear only incomplete IQ and queued data at an explicit configuration
        // boundary. Completed power-spectrum averaging has its own reset.
        private void ResetInputContinuity()
        {
            FailScan("input_reset");
            _scanLastFft=0;
            lock (_inputGate)
            {
                Interlocked.Increment(ref _inputEpoch);
                while (_dataQueue.TryTake(out InputBlock old))
                {
                    Interlocked.Add(ref _queuedSamples, -old.Length);
                    Interlocked.Add(ref _resetDiscardedSamples, old.Length);
                    _pool.Return(old.Buffer);
                }
            }
            Interlocked.Add(ref _resetDiscardedSamples, _frameFill);
            _frameFill = 0;
            _nextSample = -1;
        }

        public void Process(Complex* buffer_, int length)
        {
            long receiptTick=Stopwatch.GetTimestamp();
            if (length <= 0 || buffer_ == null) return;
            long epoch = Interlocked.Read(ref _inputEpoch);
            long first = Interlocked.Add(ref _sourcePosition, length) - length;
            if (!Enabled || _isReconfiguring || !_running || !Flags.start_stop || _disposed || _unlimitedStopped)
            {
                if(!Flags.start_stop)System.Threading.Interlocked.Exchange(ref _scanPausedObserved,1);
                return;
            }
            Interlocked.Exchange(ref _lastInputTimestamp, Stopwatch.GetTimestamp());
            Interlocked.Add(ref _receivedSamples, length);
            Interlocked.Increment(ref _totalProcessCalls);
            Interlocked.Add(ref _totalSamplesReceived, length);
            lock (_inputGate)
            {
                if (_disposed || _dataQueue.IsAddingCompleted || epoch != Interlocked.Read(ref _inputEpoch))
                {
                    Interlocked.Add(ref _resetDiscardedSamples, length);
                    return;
                }
                if (length > QueueSampleLimit || _queuedSamples > QueueSampleLimit - length
                    || _dataQueue.Count >= _dataQueue.BoundedCapacity)
                {
                    Interlocked.Add(ref _droppedSamples, length);
                    Interlocked.Increment(ref _queueDroppedBlocks);
                    return;
                }
                Complex[] storage = _pool.Rent(length);
                fixed (Complex* dest = storage)
                    Buffer.MemoryCopy(buffer_, dest, (long)storage.Length * sizeof(Complex),
                                      (long)length * sizeof(Complex));
                InputBlock block = new InputBlock { Buffer = storage, Length = length,
                    First = first, Epoch = epoch, ReceiptTick=receiptTick };
                Interlocked.Add(ref _queuedSamples, length);
                if (!_dataQueue.TryAdd(block))
                {
                    Interlocked.Add(ref _queuedSamples, -length);
                    Interlocked.Add(ref _droppedSamples, length);
                    Interlocked.Increment(ref _queueDroppedBlocks);
                    _pool.Return(storage);
                }
            }
        }

        private void CalculationLoop()
        {
            try
            {
                while (_running)
                {
                    if (!_dataQueue.TryTake(out InputBlock block, 100))
                    {
                        if (_dataQueue.IsCompleted) break;
                        continue;
                    }
                    Interlocked.Add(ref _queuedSamples, -block.Length);
                    Interlocked.Exchange(ref _scanWorkerReceiptTick,block.ReceiptTick);
                    int offset = 0;
                    try
                    {
                        lock (_lock)
                        {
                            if (block.Epoch != Interlocked.Read(ref _inputEpoch) || !Enabled || !Flags.start_stop)
                            {
                                Interlocked.Add(ref _resetDiscardedSamples, block.Length);
                                Interlocked.Add(ref _resetDiscardedSamples, _frameFill);
                                _frameFill = 0;
                                _nextSample = -1;
                                continue;
                            }
                            if (_nextSample >= 0 && block.First != _nextSample)
                            {
                                // A dropped callback or a pause must not splice
                                // the two sides of a gap into one complex FFT.
                                Interlocked.Add(ref _resetDiscardedSamples, _frameFill);
                                _frameFill = 0;
                            }
                            long before = ProcessedFfts;
                            while (offset < block.Length)
                            {
                                if(_frameFill==0)_frameReceiptBeginTick=block.ReceiptTick;
                                _frameReceiptEndTick=block.ReceiptTick;
                                int count = Math.Min(_fftInput.Length - _frameFill, block.Length - offset);
                                Array.Copy(block.Buffer, offset, _fftInput, _frameFill, count);
                                _frameFill += count;
                                offset += count;
                                if (_frameFill == _fftInput.Length)
                                {
                                    int frameSize = _frameFill;
                                    _frameFill = 0;
                                    long prior = ProcessedSamples;
                                    try
                                    {
                                        fixed (Complex* input = _fftInput) Process_(input, frameSize);
                                    }
                                    finally
                                    {
                                        if (prior == ProcessedSamples)
                                            Interlocked.Add(ref _resetDiscardedSamples, frameSize);
                                    }
                                }
                            }
                            _nextSample = block.First + block.Length;
                            Flags.LastBlockSizeReceived = block.Length;
                            Flags.LastBlockFullFFTs = (int)(ProcessedFfts - before);
                            // Kept for source compatibility; this is retained IQ,
                            // not discarded data. The UI labels it as Tail.
                            Flags.LastBlockDiscardedSamples = _frameFill;
                            long tick = Stopwatch.GetTimestamp();
                            double seconds = (tick - _lastInputStatTick) / (double)Stopwatch.Frequency;
                            if (seconds >= 1)
                            {
                                Flags.SamplesPerSecond = Interlocked.Exchange(ref _totalSamplesReceived, 0) / seconds;
                                Flags.ProcessCallsPerSecond = Interlocked.Exchange(ref _totalProcessCalls, 0) / seconds;
                                _lastInputStatTick = tick;
                                WriteDiagnostics();
                            }
                        }
                    }
                    catch (Exception error)
                    {
                        // Stop this accumulator visibly instead of silently
                        // terminating the worker or losing unaccounted blocks.
                        Flags.ProcessingError = error.Message;
                        _enabled = false;
                        lock (_lock)
                        {
                            Interlocked.Add(ref _resetDiscardedSamples, block.Length - offset + _frameFill);
                            _frameFill = 0;
                            _nextSample = -1;
                        }
                        _IFAverageWindow?.RefreshGraph();
                    }
                    finally { Interlocked.Exchange(ref _scanWorkerReceiptTick,0);_pool.Return(block.Buffer); }
                }
            }
            finally
            {
                while (_dataQueue.TryTake(out InputBlock pending))
                {
                    Interlocked.Add(ref _queuedSamples, -pending.Length);
                    Interlocked.Add(ref _resetDiscardedSamples, pending.Length);
                    _pool.Return(pending.Buffer);
                }
            }
        }

        public double[] CopyAverageSpectrum()
        {
            lock (_lock) return (double[])_movingAverageBuffer.Clone();
        }

        public (long Frames, double Seconds) ReadSlidingProgress()
        {
            lock (_lock)
            {
                long frames = Flags.UnlimitedAverage ? 0 : (long)_currentHistoryCount * Flags.Intermediate_average;
                return (frames, SampleRate > 0 ? frames * (double)_fftInput.Length / SampleRate : 0);
            }
        }

        private void WriteDiagnostics()
        {
            if (string.IsNullOrWhiteSpace(_diagnosticsPath)) return;
            try
            {
                var entry = new { utc = DateTime.UtcNow, received_samples = ReceivedSamples,
                    processed_samples = ProcessedSamples, processed_ffts = ProcessedFfts,
                    queue_dropped_samples = DroppedSamples, queue_dropped_blocks = QueueDroppedBlocks,
                    reset_discarded_samples = ResetDiscardedSamples, pending_samples = PendingSamples,
                    queued_samples = QueuedSamples, fft_size = _fftInput?.Length ?? 0,
                    sample_rate_hz = SampleRate, dynamic_groups = Flags.Average,
                    intermediate_frames = Flags.Intermediate_average, current_groups = _avgCount,
                    processing_error = Flags.ProcessingError };
                File.AppendAllText(_diagnosticsPath, System.Text.Json.JsonSerializer.Serialize(entry) + Environment.NewLine);
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }

        public DisplaySnapshot TryCopyDisplaySnapshot()
        {
            string inputStatus = ReadInputStatus(); // optional file I/O stays outside processing lock
            if (_disposed || !Monitor.TryEnter(_lock)) return null;
            try
            {
                if (_disposed) return null;
                return new DisplaySnapshot {
                    Values = _avgCount > 0 ? new ReadOnlySpan<double>(_PostProcPtr, _fftInput.Length).ToArray() : null,
                    CurrentSampleCount = _avgCount, TargetSampleCount = Flags.Average,
                    BufferFrameSize = _fftInput.Length, MeasuredFrameTime = _stableMeasuredTime,
                    ReceivedSamples = ReceivedSamples, ProcessedSamples = ProcessedSamples,
                    DroppedSamples = DroppedSamples, ProcessedFfts = ProcessedFfts,
                    QueueDroppedBlocks = QueueDroppedBlocks, PendingSamples = PendingSamples,
                    ResetDiscardedSamples = ResetDiscardedSamples, InputStatus = inputStatus,
                    RemoveDC=Flags.RemoveDC,UnlimitedAverage=Flags.UnlimitedAverage,UnlimitedStopped=_unlimitedStopped,
                    UnlimitedFrameCount=_unlimitedFrames,UnlimitedEffectiveSeconds=_unlimitedSeconds };
            }
            finally { Monitor.Exit(_lock); }
        }

        private string ReadInputStatus()
        {
            long now = Stopwatch.GetTimestamp();
            if (!string.IsNullOrWhiteSpace(_bridgeStatusPath) && Monitor.TryEnter(_bridgeStatusGate))
            {
                try
                {
                    if (_lastBridgeStatusRead == 0 || now - _lastBridgeStatusRead >= Stopwatch.Frequency / 2)
                    {
                        _lastBridgeStatusRead = now;
                        try
                        {
                            using var stream = new FileStream(_bridgeStatusPath, FileMode.Open, FileAccess.Read,
                                FileShare.ReadWrite | FileShare.Delete);
                            using var json = System.Text.Json.JsonDocument.Parse(stream);
                            var root = json.RootElement;
                            string state = root.TryGetProperty("state", out var s) && s.ValueKind == System.Text.Json.JsonValueKind.String
                                ? s.GetString() : "";
                            string reason = root.TryGetProperty("reason", out var r) && r.ValueKind == System.Text.Json.JsonValueKind.String
                                ? r.GetString() : "";
                            _bridgeFailure = state == "failed" ? "INPUT STOPPED: " + reason : "";
                        }
                        catch (IOException) { }
                        catch (UnauthorizedAccessException) { }
                        catch (System.Text.Json.JsonException) { }
                    }
                }
                finally { Monitor.Exit(_bridgeStatusGate); }
            }
            long last = Interlocked.Read(ref _lastInputTimestamp);
            double age = last == 0 ? double.PositiveInfinity : (now - last) / (double)Stopwatch.Frequency;
            if (!string.IsNullOrEmpty(Flags.ProcessingError)) return "FFT ERROR: " + Flags.ProcessingError;
            // Users can switch SDR# from the bridge to another source. Fresh
            // input takes precedence over an old bridge's terminal status.
            if (Enabled && Flags.start_stop && age < 2) return "";
            if (!string.IsNullOrWhiteSpace(_bridgeFailure)) return _bridgeFailure;
            if(Flags.UnlimitedAverage && _unlimitedStopped)return "UNLIMITED INTEGRATION STOPPED";
            if (!Enabled || !Flags.start_stop) return "INTEGRATION PAUSED";
            if (last == 0) return "WAITING FOR INPUT";
            return age >= 2 ? $"NO IQ FOR {age:F1} s - check source / bridge; average retained" : "";
        }

        public void Dispose()
        {
            lock (_inputGate)
            {
                if (_disposed) return;
                _disposed = true;
                _enabled = false;
                _running = false;
                _dataQueue.CompleteAdding();
            }
            if (_workerThread != null && _workerThread != Thread.CurrentThread
                && !_workerThread.Join(5000))
                throw new InvalidOperationException("IF Average worker did not stop.");
            lock (_lock)
            {
                QueueUnlimitedCheckpoint("plugin_closed", true);
                ResetInputContinuity();
                mFFT?.Dispose();
                _PostProcBuffer?.Dispose();
                _FFTWorkBuffer?.Dispose();
                ExportBuffer?.Dispose();
                _singleSaveTimer?.Dispose();
                WriteDiagnostics();
            }
            _checkpointWriter?.Finish();
        }

        // ===================================================================
        // SingleProcess – POPRAWIONA WERSJA (reset PO zapisie)
        // ===================================================================
        private void Process_(Complex* buffer_, int length)
        {
            if (!Enabled || _isReconfiguring || _IFAverageWindow == null || _IFAverageWindow.IsDisposed)
                return;

            if (!Flags.start_stop || _unlimitedStopped) return;

            int len = Flags.Max_BufferSize;

            // 🔴 GLOBALNA BLOKADA DELAY – NA SAMYM POCZĄTKU
            if (Flags.multiple_save && _lastSaveTime != DateTime.MinValue)
            {
                double elapsed = (DateTime.Now - _lastSaveTime).TotalSeconds;

                if (elapsed < Flags.Delay)
                {
                    // tylko aktualizacja UI (countdown)
                    if (_IFAverageWindow != null && !_IFAverageWindow.IsDisposed)
                        _IFAverageWindow.LastSaveTimeForDisplay = _lastSaveTime;
                    _IFAverageWindow.RefreshGraph();
                    return; // 🔴 HARD STOP – brak akwizycji i FFT
                }
                else
                {
                    // koniec delay → start nowej akwizycji
                    _lastSaveTime = DateTime.MinValue;
                    ResetAccumulator();
                    _IFAverageWindow.RefreshGraph();
                    return; // 🔴 bardzo ważne – nie używamy starej ramki
                }
            }

            // The persistent assembled frame is stable under _lock. FFT does
            // not modify its input, so no extra stack copy is necessary.

            DateTime frameStart = DateTime.Now;

            const double epsilon = 1e-20;

            mFFT.ProcessFFT(buffer_, _FFTWorkPtr, Flags.RemoveDC);
            Interlocked.Add(ref _processedSamples, len);
            Interlocked.Increment(ref _processedFfts);

            // 1. Surowa moc
            fixed (double* pRaw = _rawPowerFrame)
            {
                Complex* src = _FFTWorkPtr;
                double* dest = pRaw;
                for (int i = 0; i < len; i++)
                {
                    double r = src[i].Real;
                    double im = src[i].Imag;
                    *dest++ = r * r + im * im;
                }
            }
            OnScanFrame(_rawPowerFrame,len,_frameReceiptBeginTick,_frameReceiptEndTick);
            if(Flags.UnlimitedAverage)
            {
                AddUnlimitedPower(len);
                return;
            }

            // 2. Median / sumowanie
            if (Flags.boolUseMedianFilter)
            {
                for (int i = 0; i < len; i++)
                {
                    double a = _medianHistory[0][i];
                    double b = _medianHistory[1][i];
                    double c = _medianHistory[2][i];
                    double d = _medianHistory[3][i];
                    double e = _medianHistory[4][i];

                    _medianHistory[_medianIndex][i] = _rawPowerFrame[i];

                    double medianVal = Median5(a, b, c, d, e);

                    if (i == len / 2 && _rawPowerFrame[i] > medianVal * 10.0)
                        Flags.RejectedFramesCount++;

                    _intermediateSumBuffer[i] += medianVal;
                }

                _medianIndex = (_medianIndex + 1) % _medianBufferSize;
            }
            else
            {
                fixed (double* pRaw = _rawPowerFrame)
                fixed (double* pSum = _intermediateSumBuffer)
                {
                    double* src = pRaw;
                    double* dest = pSum;
                    for (int i = 0; i < len; i++)
                        *dest++ += *src++;
                }
            }

            _intermediateCounter++;

            // 3. Intermediate average
            if (_intermediateCounter >= Math.Max(1, Flags.Intermediate_average))
            {
                double fftNorm = 1.0 / ((double)len);

                for (int i = 0; i < len; i++)
                {
                    _currentFrame[i] = Math.Sqrt((_intermediateSumBuffer[i] / _intermediateCounter) / len);
                }

                //Stage2
                UpdateMovingAverage(_currentFrame, len);

                if (_avgCount < Flags.Average) _avgCount++;

                // This small memory-bound loop is cheaper than scheduling
                // Parallel.For for each intermediate update.
                for (int i = 0; i < len; i++) ProcessBin(i);
                CaptureScanCompatible();

                // Background zakończenie
                if (Flags.background_recording && _avgCount >= Flags.Average)
                {
                    Flags.background_recording = false;
                    Flags.background_recorded = true;
                    Flags.BackgroundFileName = "Internal Buffer";
                    Array.Copy(background_buffer, _movingAverageBuffer, len);
                    _avgCount = 0;
                    Console.Beep(1000, 200);
                }

                // === MULTIPLE SAVE ===
                if (Flags.multiple_save && _avgCount >= Flags.Average)
                {
                    if (Flags.file_count_number >= Flags.MaxFilesToSave)
                    {
                        Flags.multiple_save = false;
                        return;
                    }

                    string filename = Path.Combine(Flags.Folder, $"{Flags.File}_{Flags.file_count_number + 1:0000}.txt");
                    DataSave(filename);
                    Flags.file_count_number++;

                    // START DELAY
                    _lastSaveTime = DateTime.Now;

                    if (_IFAverageWindow != null && !_IFAverageWindow.IsDisposed)
                        _IFAverageWindow.LastSaveTimeForDisplay = _lastSaveTime;

                    return;
                }

                if (Flags.UseSavitzkyGolay)
                    ApplySavitzkyGolay(_PostProcPtr, len);

                DateTime now = DateTime.Now;
                if (_lastProcessTime != DateTime.MinValue)
                {
                    double currentFrameInterval = (now - _lastProcessTime).TotalMilliseconds;
                    ave_estimated_time = (0.90 * ave_estimated_time) + (0.1 * currentFrameInterval);

                    _etaHistory.Add(ave_estimated_time);
                    if (_etaHistory.Count > 20) _etaHistory.RemoveAt(0); // Bufor 20 próbek

                    // Wyznaczamy medianę do wyświetlenia
                    var sorted = _etaHistory.OrderBy(x => x).ToList();
                    _stableMeasuredTime = sorted[sorted.Count / 2];
                }

                _lastProcessTime = now;
 
                // UI update
                _IFAverageWindow.RefreshGraph();

                Array.Clear(_intermediateSumBuffer, 0, len);
                _intermediateCounter = 0;
            }
 
        }

        private void ProcessBin(int i)
        {
            double displayVal = _movingAverageBuffer[i];

            _ExportPtr[i] = displayVal;

            if (Flags.background_recording)
                background_buffer[i] = Math.Max(displayVal, 1e-20);

            double dB_background = Flags.background_recorded && !Flags.background_recording
                ? 20.0 * Math.Log10(Math.Max(background_buffer[i], 1e-20))
                : 0.0;

            double final_dB = 20.0 * Math.Log10(displayVal + 1e-20) - dB_background;

            _PostProcPtr[i] = (float)(final_dB + Flags.SignalOffset);
        }

        private static double Median5(double a, double b, double c, double d, double e)
        {
            // Prosty, bardzo szybki median dla 5 wartości
            if (a > b) { double t = a; a = b; b = t; }
            if (c > d) { double t = c; c = d; d = t; }
            if (a > c) { double t = a; a = c; c = t; }
            if (b > d) { double t = b; b = d; d = t; }
            if (b > c) { double t = b; b = c; c = t; }

            double m1 = Math.Max(a, Math.Min(b, e));
            return Math.Max(m1, Math.Min(c, Math.Max(d, e))); // uproszczone – działa dobrze dla mediany
        }

        // ===================================================================
        // ClearBuffers / ResetAccumulator / Reset – poprawione
        // ===================================================================
        public void ClearBuffers()
        {
            lock (_lock)
            {
                ResetInputContinuity();
                ResetUnlimitedState();
                if (_intermediateSumBuffer != null) Array.Clear(_intermediateSumBuffer, 0, _intermediateSumBuffer.Length);
                if (_sumBuffer != null) Array.Clear(_sumBuffer, 0, _sumBuffer.Length);
                if (_movingAverageBuffer != null) Array.Clear(_movingAverageBuffer, 0, _movingAverageBuffer.Length);
                if (_rawPowerFrame != null) Array.Clear(_rawPowerFrame, 0, _rawPowerFrame.Length);
                _intermediateCounter = 0;
                _avgCount = 0;
                _historyWriteIndex = 0;
                _currentHistoryCount = 0;

                ave_estimated_time = 1.025 * Flags.Intermediate_average / 10;
            }
        }

        public void ResetAccumulator()
        {
            lock (_lock)
            {
                ResetUnlimitedState();
                _avgCount = 0;
                _intermediateCounter = 0;
                _historyWriteIndex = 0;
                _currentHistoryCount = 0;


                if (_intermediateSumBuffer != null) Array.Clear(_intermediateSumBuffer, 0, _intermediateSumBuffer.Length);
                if (_sumBuffer != null) Array.Clear(_sumBuffer, 0, _sumBuffer.Length);
                if (_movingAverageBuffer != null) Array.Clear(_movingAverageBuffer, 0, _movingAverageBuffer.Length);
            }
        }

        public void Reset()
        {
            lock (_lock)
            {
                ResetAccumulator();


                Flags.RejectedFramesCount = 0;
                Flags.multiple_save = false;
                Flags.single_save_active = false;
                Flags.file_count_number = 0;

                if (_medianHistory != null)
                    for (int i = 0; i < _medianBufferSize; i++)
                        Array.Clear(_medianHistory[i], 0, _medianHistory[i].Length);


                ClearBuffers();
                Flags.background_reset = true;
                Flags.ProcessingError = "";
                if(Flags.UnlimitedAverage)Flags.start_stop=true;
            }
        }

        // ===================================================================
        // Reszta metod bez zmian (Save, BackgroundRead, BackgroundSave itd.)
        // ===================================================================
        private System.Windows.Forms.Timer _singleSaveTimer;


        /// <summary>
        /// Loads background (noise floor) from a text file.
        /// The file must contain exactly the same number of data lines as the current FFT size.
        /// </summary>
        /// <summary>
        /// Loads background (noise floor) from a text file.
        /// Automatically handles extra empty lines at the end of the file.
        /// </summary>
        public void BackgroundRead()
        {
            OpenFileDialog ofd = new OpenFileDialog
            {
                Filter = "Text files|*.txt",
                Title = "Load Background File"
            };

            if (ofd.ShowDialog() != DialogResult.OK) return;

            try
            {
                string[] lines = File.ReadAllLines(ofd.FileName);

                if (lines.Length < 2)
                {
                    MessageBox.Show("The background file is empty or corrupted.", "Error",
                                    MessageBoxButtons.OK, MessageBoxIcon.Error);
                    return;
                }
                bool powerReference=lines[0].Contains("Mode:unlimited_linear_power");
                if(powerReference!=Flags.UnlimitedAverage)
                    throw new InvalidOperationException("Background averaging mode differs; acquire a new matching background.");
                if(lines[0].Contains("DCRemoval:True")!=Flags.RemoveDC)
                    throw new InvalidOperationException("Background DC removal differs; acquire a new matching background.");

                // === Poprawne liczenie linii danych (pomijamy nagłówek i puste linie na końcu) ===
                int fileDataSize = 0;
                for (int i = 1; i < lines.Length; i++)   // zaczynamy od linii 1 (pomijamy nagłówek)
                {
                    string trimmed = lines[i].Trim();
                    if (!string.IsNullOrWhiteSpace(trimmed))
                    {
                        fileDataSize++;
                    }
                }

                lock (_lock)
                {
                    // Check for size mismatch
                    if (fileDataSize != Flags.Max_BufferSize)
                    {
                        throw new InvalidOperationException($"Background has {fileDataSize} bins; select a matching FFT size before loading. Current spectrum retained.");
                    }

                    var culture = CultureInfo.InvariantCulture;
                    int dataIndex = 0;

                    // Wczytujemy dane – pomijamy nagłówek i puste linie
                    for (int i = 1; i < lines.Length && dataIndex < Flags.Max_BufferSize; i++)
                    {
                        string line = lines[i].Trim();
                        if (string.IsNullOrWhiteSpace(line)) continue;

                        string[] parts = line.Split(new[] { ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);

                        if (parts.Length >= 2)
                        {
                            background_buffer[dataIndex] = double.Parse(parts[1], culture);
                            dataIndex++;
                        }
                        else
                        {
                            background_buffer[dataIndex] = 1e-9;
                            dataIndex++;
                        }
                    }

                    // Wypełniamy resztę bufora bezpieczną wartością (jeśli plik miał mniej linii)
                    while (dataIndex < Flags.Max_BufferSize)
                    {
                        background_buffer[dataIndex] = 1e-9;
                        dataIndex++;
                    }

                    Flags.background_recorded = true;
                    Flags.BackgroundFileName = Path.GetFileName(ofd.FileName);
                    _avgCount = 0;
                    Flags.background_reset = true;
                }

                Console.Beep(1500, 100);
                MessageBox.Show($"Background loaded successfully!\n" +
                                $"File : {Flags.BackgroundFileName}\n" +
                                $"Size : {Flags.Max_BufferSize} bins",
                                "Success", MessageBoxButtons.OK, MessageBoxIcon.Information);
            }
            catch (Exception ex)
            {
                MessageBox.Show("Error while loading background file:\n\n" + ex.Message,
                                "Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }

        public void SaveBackground()
        {
            if (background_buffer == null || !Flags.background_recorded) return;

            SaveFileDialog sfd = new SaveFileDialog
            {
                Filter = "Text|*.txt",
                FileName = "background.txt"
            };

            if (sfd.ShowDialog() != DialogResult.OK) return;

            try
            {
                var culture = new CultureInfo("en-US");
                using (TextWriter tw = new StreamWriter(sfd.FileName))
                {
                    int bufferSize = Flags.Max_BufferSize;

                    tw.WriteLine($"{DateTime.Now.ToString(culture)}  Counts:{_avgCount * Flags.Intermediate_average}"
                        +(Flags.UnlimitedAverage?" Mode:unlimited_linear_power":" Mode:sliding_amplitude")
                        +$" DCRemoval:{Flags.RemoveDC}");

                    for (int i = 0; i < bufferSize; i++)
                    {
                        double freq = (_control.CenterFrequency - _control.RFBandwidth / 2.0) +
                                      (double)i / bufferSize * _control.RFBandwidth;

                        tw.WriteLine($"{(freq / 1_000_000.0).ToString("F9", culture)}  {background_buffer[i].ToString("F9", culture)}");
                    }
                    tw.WriteLine("");
                }

                Flags.BackgroundFileName = Path.GetFileName(sfd.FileName);
                Flags.background_save_active = true;
                Console.Beep(2000, 50);

                System.Threading.Tasks.Task.Delay(3000).ContinueWith(_ => Flags.background_save_active = false);
            }
            catch (Exception ex)
            {
                MessageBox.Show("Błąd zapisu background:\n" + ex.Message);
            }
        }

        public void SaveMultiple()
        {
            if(Flags.UnlimitedAverage)throw new InvalidOperationException("Unlimited integration uses manual single save; automatic resets are disabled.");
            lock (_lock)
            {
                Flags.file_count_number = 0;
                Flags.multiple_save = true;

                _lastSaveTime = DateTime.MinValue; // 🔴 brak delay na starcie

                if (_IFAverageWindow != null && !_IFAverageWindow.IsDisposed)
                    _IFAverageWindow.LastSaveTimeForDisplay = DateTime.MinValue;

                ResetAccumulator();
            }

            Console.Beep(500, 200);
        }

        public void Save()
        {
            if (_IFAverageWindow == null || _IFAverageWindow.IsDisposed) return;
            if(Flags.UnlimitedAverage && UnlimitedFrameCount==0)
            {
                MessageBox.Show("No complete FFT has been accumulated yet.","IF Average");return;
            }
            var culture = CultureInfo.InvariantCulture;
            SaveFileDialog sfd = new SaveFileDialog { Filter = "Text|*.txt", FileName = "Data.txt" };

            if (sfd.ShowDialog() == DialogResult.OK)
            {
                DataSave(sfd.FileName);
                if (_singleSaveTimer == null)
                {
                    _singleSaveTimer = new System.Windows.Forms.Timer { Interval = 3000 };
                    _singleSaveTimer.Tick += (s, e) => { Flags.single_save_active = false; _singleSaveTimer.Stop(); };
                }
                _singleSaveTimer.Stop(); _singleSaveTimer.Start();
            }
        }



        void DataSave(string FileName)
        {
            if(Flags.UnlimitedAverage)
            {
                lock(_lock)
                {
                    string jsonPath=Path.ChangeExtension(FileName,".json");
                    if(string.Equals(jsonPath,FileName,StringComparison.OrdinalIgnoreCase))jsonPath=FileName+".raw.json";
                    SaveUnlimitedSpectrum(jsonPath);
                    using(var output=new StreamWriter(FileName))
                    {
                        output.WriteLine($"{DateTime.UtcNow:O} Counts:{_unlimitedFrames} EffectiveSeconds:{_unlimitedSeconds.ToString("R",CultureInfo.InvariantCulture)} Mode:unlimited_linear_power DCRemoval:{Flags.RemoveDC} ExcludedCenterBin:{(Flags.RemoveDC?Flags.Max_BufferSize/2:-1)}");
                        for(int i=0;i<Flags.Max_BufferSize;i++)
                        {
                            double frequency=_control.CenterFrequency-SampleRate/2+i*SampleRate/Flags.Max_BufferSize;
                            double amplitude=Flags.background_recorded?_ExportPtr[i]/Math.Max(background_buffer[i],1e-20):_ExportPtr[i];
                            output.WriteLine($"{(frequency/1e6).ToString("F9",CultureInfo.InvariantCulture)} {amplitude.ToString("R",CultureInfo.InvariantCulture)}");
                        }
                    }
                }
                Flags.LastSavedFileName=Path.GetFileName(FileName);Flags.single_save_active=true;
                return;
            }
            var culture = new CultureInfo("en-US");
            using (TextWriter tw = new StreamWriter(FileName))
            {
                //   double totalDuration = _averageFrameDuration * Flags.Average;
                tw.WriteLine($"{DateTime.Now.ToString(culture)}  Counts:{_avgCount * Flags.Intermediate_average} DCRemoval:{Flags.RemoveDC} ExcludedCenterBin:{(Flags.RemoveDC?Flags.Max_BufferSize/2:-1)}");

                int bufferSize = Flags.Max_BufferSize;   // ZAWSZE używaj aktualnego rozmiaru!

                for (int i = 0; i < bufferSize; i++)
                {
                    double freq = (_control.CenterFrequency - _control.RFBandwidth / 2.0) +
                                  (double)i / bufferSize * _control.RFBandwidth;

                    double ds = Flags.background_recorded
                        ? _ExportPtr[i] / background_buffer[i]
                        : _ExportPtr[i];

                    tw.WriteLine($"{(freq / 1000000.0).ToString("F9", culture)}  {ds.ToString("F9", culture)}");
                }
                tw.WriteLine("");
            }

            Flags.LastSavedFileName = Path.GetFileName(FileName);
            Flags.single_save_active = true;
            if (Flags.beep_active)
                Console.Beep(2000, 50);
        }

        public void ResetBackground()
        {
            lock (_lock)
            {
                Flags.background_recorded = false;
                Flags.background_recording = false;
                Flags.BackgroundFileName = "";
                _avgCount = 0;
                if (background_buffer != null) Array.Clear(background_buffer, 0, background_buffer.Length);
                Flags.background_reset = true;
            }
        }

        private void ApplySavitzkyGolay(double* data, int len)
        {
            double[] temp = new double[len];
            for (int i = 2; i < len - 2; i++)
            {
                if (Flags.RemoveDC && Math.Abs(i-len/2)<=2) { temp[i]=data[i]; continue; }
                temp[i] = (data[i - 2] * SG_Coeffs[0]) + (data[i - 1] * SG_Coeffs[1]) +
                          (data[i] * SG_Coeffs[2]) + (data[i + 1] * SG_Coeffs[3]) +
                          (data[i + 2] * SG_Coeffs[4]);
            }
            for (int i = 2; i < len - 2; i++)
                data[i] = temp[i];
        }

    }


}
