using System.ComponentModel;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using SDRSharp.Average;
using SDRSharp.Common;
using SDRSharp.Radio;

public class AppSharpControl : DispatchProxy
{
    public long Center = 1420655751;
    public double Rate = 40e6;
    public bool Playing;
    public IFProcessor? Processor;
    private PropertyChangedEventHandler? changed;
    public void Configure(long center,double rate,bool playing)
    {
        bool centerChanged=Center!=center,rateChanged=Rate!=rate,playingChanged=Playing!=playing;
        Center=center;Rate=rate;Playing=playing;
        if(Processor!=null)Processor.SampleRate=rate;
        if(centerChanged)changed?.Invoke(this,new PropertyChangedEventArgs("CenterFrequency"));
        if(rateChanged)changed?.Invoke(this,new PropertyChangedEventArgs("InputSampleRate"));
        if(playingChanged)changed?.Invoke(this,new PropertyChangedEventArgs("IsPlaying"));
    }
    protected override object? Invoke(MethodInfo? method,object?[]? args)
    {
        if(method==null)throw new MissingMethodException();
        string name=method.Name;
        if(name=="add_PropertyChanged"){changed+=(PropertyChangedEventHandler)args![0]!;return null;}
        if(name=="remove_PropertyChanged"){changed-=(PropertyChangedEventHandler)args![0]!;return null;}
        if(name=="RegisterStreamHook"){Processor=(IFProcessor)args![0]!;return null;}
        if(name=="UnregisterStreamHook"){Processor=null;return null;}
        object? value=name switch {
            "get_CenterFrequency" or "get_Frequency"=>Center,
            "get_InputSampleRate" or "get_RFBandwidth" or "get_RFDisplayBandwidth"=>Rate,
            "get_IsPlaying"=>Playing,_=>null};
        if(value!=null)return Convert.ChangeType(value,method.ReturnType);
        if(method.ReturnType==typeof(void))return null;
        if(method.ReturnType==typeof(string))return "";
        return method.ReturnType.IsValueType?Activator.CreateInstance(method.ReturnType):null;
    }
}

internal sealed class PluginHost : Form
{
    public static readonly Type Flags=typeof(AveragePlugin).Assembly.GetType("SDRSharp.Average.Flags",true)!;
    public readonly AveragePlugin Plugin=new();
    public readonly AppSharpControl Control;
    private readonly Panel spectrum=new(){Dock=DockStyle.Fill};
    private readonly Label status=new(){Dock=DockStyle.Bottom,Height=42,Text="等待 App IQ；使用真实 IF Average DLL"};
    private readonly System.Windows.Forms.Timer timer=new(){Interval=100};
    private readonly TcpListener listener=new(IPAddress.Loopback,0);
    private readonly CancellationTokenSource stop=new();
    private readonly string token,ready;
    private readonly HashSet<TcpClient> clients=new();
    private long lastEpoch=-1,streamFrames,burstBlocks;
    private bool? lastFloatingFormat;
    private bool lastBurst, lastRtl;
    private sealed record CaptureContext(long Epoch, JsonElement Config);
    private volatile CaptureContext? captureContext;
    private int activeStream;
    public IFProcessor Processor=>Control.Processor??throw new InvalidOperationException("Plugin did not register RawIQ hook");
    public UserControl OriginalControls=>Plugin.Gui;
    public Form? OriginalSpectrum=>typeof(AveragePlugin).GetField("_averageWindow",BindingFlags.NonPublic|BindingFlags.Instance)!.GetValue(Plugin) as Form;
    public int Port=>((IPEndPoint)listener.LocalEndpoint).Port;
    public static void SetFlag(string name,object value)=>Flags.GetField(name)!.SetValue(null,value);
    public static T Flag<T>(string name)=>(T)Flags.GetField(name)!.GetValue(null)!;

    public PluginHost(string settings,string readyPath,string secret,bool hidden,string? archive)
    {
        token=secret;ready=readyPath;
        Directory.CreateDirectory(settings);
        string settingsFile=Path.Combine(settings,"SDRSharp.Average.settings.txt");
        if(!File.Exists(settingsFile))File.WriteAllText(settingsFile,"Max_BufferSize 8192\nIntermediate_average 10\nAverage 32\nGain 1\nLevel 1\n");
        SetFlag("settings_path",settingsFile);
        var proxy=DispatchProxy.Create<ISharpControl,AppSharpControl>();Control=(AppSharpControl)(object)proxy;
        Plugin.Initialize(proxy);
        if(archive!=null)Processor.EnableCheckpoints(archive);
        Text="IF Average 原插件 · App IQ";Width=1300;Height=940;MinimumSize=new(850,600);
        if(hidden){Opacity=0;ShowInTaskbar=false;}
        var left=new Panel{Dock=DockStyle.Left,Width=360,AutoScroll=true};
        OriginalControls.Dock=DockStyle.Top;left.Controls.Add(OriginalControls);
        Controls.Add(spectrum);Controls.Add(left);Controls.Add(status);
        listener.Start();_ = Task.Run(AcceptLoop);
        Shown+=(_,_)=>((CheckBox)OriginalControls.Controls.Find("enablePassiveRadarWindow",true).Single()).Checked=true;
        timer.Tick+=(_,_)=>{
            var window=OriginalSpectrum;
            if(window!=null && window.Parent!=spectrum){
                window.Hide();window.TopLevel=false;window.FormBorderStyle=FormBorderStyle.None;
                window.Dock=DockStyle.Fill;spectrum.Controls.Add(window);window.Show();
            }
            if(window!=null && !File.Exists(ready))WriteReady();
            status.Text=$"真实 DLL · FFT {Flag<int>("Max_BufferSize")} · 已处理 {Processor.ProcessedFfts:N0} FFT · 插件丢样 {Processor.DroppedSamples:N0} · {lastError}";
        };
        timer.Start();
        FormClosed+=(_,_)=>{
            timer.Stop();stop.Cancel();listener.Stop();
            lock(clients)foreach(var client in clients)client.Close();
            Plugin.Close();
        };
    }
    private string lastError="等待 App 接收";
    private void WriteReady()
    {
        var a=typeof(AveragePlugin).Assembly;
        var data=new{protocol=1,iq_formats=new[]{"int16","float32"},integration_checkpoints=true,port=Port,pid=Environment.ProcessId,plugin=a.Location,
            sha256=Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(a.Location))),
            controls_type=OriginalControls.GetType().FullName,spectrum_type=OriginalSpectrum?.GetType().FullName};
        File.WriteAllText(ready+".tmp",JsonSerializer.Serialize(data));File.Move(ready+".tmp",ready,true);
    }
    private async Task AcceptLoop()
    {
        try{while(!stop.IsCancellationRequested){var client=await listener.AcceptTcpClientAsync(stop.Token);lock(clients)clients.Add(client);_ = Task.Run(()=>Serve(client));}}
        catch(OperationCanceledException){}catch(ObjectDisposedException){}catch(SocketException) when(stop.IsCancellationRequested){}
    }
    private object Status(bool includeSpectrum=false)
    {
        var sliding=Processor.ReadSlidingProgress();
        return new{ok=true,protocol=1,
        plugin=typeof(AveragePlugin).Assembly.Location,processed_ffts=Processor.ProcessedFfts,
        processed_samples=Processor.ProcessedSamples,dropped_samples=Processor.DroppedSamples,
        frame_size=Flag<int>("Max_BufferSize"),intermediate=Flag<int>("Intermediate_average"),dynamic_groups=Flag<int>("Average"),
        display_gain=Flag<float>("Gain"),display_level=Flag<float>("Level"),
        sliding_window_ffts=sliding.Frames,sliding_window_seconds=sliding.Seconds,
        app_blocks=Interlocked.Read(ref streamFrames),burst_blocks=Interlocked.Read(ref burstBlocks),
        sample_rate_hz=Control.Rate,center_hz=Control.Center,last_error=lastError,
        unlimited_average=Flag<bool>("UnlimitedAverage"),unlimited_frame_count=Processor.UnlimitedFrameCount,
        unlimited_effective_seconds=Processor.UnlimitedEffectiveSeconds,unlimited_stopped=Processor.UnlimitedStopped,
        unlimited_storage_bytes=Processor.UnlimitedStorageBytes,integrating=Flag<bool>("start_stop"),
        unlimited_input_gaps=Processor.UnlimitedInputGaps,
        background_recording=Flag<bool>("background_recording"),background_recorded=Flag<bool>("background_recorded"),
        dc_removal=Flag<bool>("RemoveDC"),processing_error=Flag<string>("ProcessingError"),checkpoint=Processor.CheckpointStatus,
        amplitude=includeSpectrum?Processor.CopyAverageSpectrum():null};
    }
    private static void Reply(NetworkStream stream,object value)
    {var bytes=Encoding.UTF8.GetBytes(JsonSerializer.Serialize(value)+"\n");stream.Write(bytes);}
    private void OnUi(Action action)=>Invoke(action);
    private void Serve(TcpClient client)
    {
        bool streaming=false;
        try{
            client.NoDelay=true;client.ReceiveTimeout=2500;client.SendTimeout=2000;
            using var stream=client.GetStream();var hello=new List<byte>();
            while(hello.Count<4096){int b=stream.ReadByte();if(b<0)throw new EndOfStreamException();if(b==10)break;hello.Add((byte)b);}
            if(hello.Count>=4096)throw new InvalidDataException("hello_too_large");
            using var document=JsonDocument.Parse(hello.ToArray());
            var request=document.RootElement;
            if(request.GetProperty("token").GetString()!=token)throw new InvalidDataException("wrong_session_token");
            string command=request.GetProperty("command").GetString()!;
            if(command=="status"){Reply(stream,Status(request.TryGetProperty("spectrum",out var s)&&s.GetBoolean()));return;}
            if(command=="checkpoint_receiver_stopped"){Processor.CheckpointReceiverStopped();Reply(stream,new{ok=true});return;}
            if(command=="capture_context")
            {
                var config=request.GetProperty("receiver_config");
                if(config.ValueKind!=JsonValueKind.Object)throw new InvalidDataException("invalid_capture_context");
                captureContext=new CaptureContext(request.GetProperty("epoch").GetInt64(),config.Clone());
                Reply(stream,new{ok=true});return;
            }
            if(command=="shutdown"){Reply(stream,new{ok=true});BeginInvoke(Close);return;}
            if(command=="show"){OnUi(()=>{Show();WindowState=FormWindowState.Normal;Activate();});Reply(stream,new{ok=true});return;}
            if(command=="scan")
            {
                // Keep the existing plugin's point acquisition engine behind
                // this host's authenticated, loopback-only transport.
                string response=Processor.HandleScanRequest(request.GetProperty("request").GetRawText());
                Reply(stream,JsonSerializer.Deserialize<JsonElement>(response));return;
            }
            if(command=="configure")
            {
                OnUi(()=>{
                    if(request.TryGetProperty("fft_size",out var fft)) {
                        var combo=(ComboBox)OriginalControls.Controls.Find("comboBox1",true).Single();
                        string value=fft.GetInt32().ToString();
                        if(!combo.Items.Contains(value))throw new ArgumentException("unsupported_fft_size");
                        combo.SelectedItem=value;
                    }
                    if(request.TryGetProperty("dynamic_groups",out var groups)) {
                        var slider=(TrackBar)OriginalControls.Controls.Find("trackBarAverage",true).Single();
                        slider.Value=Math.Clamp(groups.GetInt32(),slider.Minimum,slider.Maximum);
                    }
                    if(request.TryGetProperty("intermediate",out var frames)) {
                        var combo=(ComboBox)OriginalControls.Controls.Find("comboBox2",true).Single();
                        string value=frames.GetInt32().ToString();
                        if(!combo.Items.Contains(value))throw new ArgumentException("unsupported_intermediate");
                        combo.SelectedItem=value;
                    }
                    if(request.TryGetProperty("dc_removal",out var dc))
                        ((CheckBox)OriginalControls.Controls.Find("checkRemoveDC",true).Single()).Checked=dc.GetBoolean();
                    if(request.TryGetProperty("display_gain",out var gain))
                    {
                        var slider=(TrackBar)OriginalControls.Controls.Find("trackBarGain",true).Single();
                        slider.Value=(int)Math.Round(Math.Clamp(gain.GetDouble(),slider.Minimum/100d,slider.Maximum/100d)*100);
                    }
                    if(request.TryGetProperty("display_level",out var level))
                    {
                        var slider=(TrackBar)OriginalControls.Controls.Find("trackBarLevel",true).Single();
                        slider.Value=Math.Clamp(level.GetInt32(),slider.Minimum,slider.Maximum);
                    }
                    if(request.TryGetProperty("statistics",out var statistics))
                        ((CheckBox)OriginalControls.Controls.Find("checkBoxStat",true).Single()).Checked=statistics.GetBoolean();
                    ((IFAverageWindow?)OriginalSpectrum)?.RefreshGraph();
                });
                Reply(stream,Status());return;
            }
            if(command=="average")
            {
                string action=request.GetProperty("action").GetString()!;
                OnUi(()=>{
                    var mode=(CheckBox)OriginalControls.Controls.Find("checkUnlimitedAverage",true).Single();
                    switch(action)
                    {
                        case "unlimited":mode.Checked=true;break;
                        case "sliding":mode.Checked=false;break;
                        case "pause":Processor.SetIntegrationPaused(true);break;
                        case "resume":Processor.SetIntegrationPaused(false);break;
                        case "stop":((Button)OriginalControls.Controls.Find("buttonStopUnlimited",true).Single()).PerformClick();break;
                        case "reset":((Button)OriginalControls.Controls.Find("button1",true).Single()).PerformClick();break;
                        case "background":Processor.BeginBackgroundCapture();break;
                        case "save":Processor.SaveUnlimitedSpectrum(request.GetProperty("path").GetString()!);break;
                        default:throw new InvalidOperationException("unknown_average_action");
                    }
                });
                Reply(stream,Status());return;
            }
            if(command!="stream")throw new InvalidDataException("unsupported_command");
            if(Interlocked.CompareExchange(ref activeStream,1,0)!=0)throw new InvalidDataException("stream_already_connected");
            streaming=true;Reply(stream,new{ok=true});byte[] header=new byte[36];
            // Sparse captures or a paused board may stay silent for seconds.
            // Closing the owned socket still interrupts this wait at shutdown.
            client.ReceiveTimeout=0;
            while(!stop.IsCancellationRequested){
                stream.ReadExactly(header);
                string format=Encoding.ASCII.GetString(header,0,4);
                bool floating=format=="IFQ2";
                if(format!="IFQ1" && !floating)throw new InvalidDataException("wrong_iq_protocol");
                int count=BitConverter.ToInt32(header,4),flags=BitConverter.ToInt32(header,8);
                long epoch=BitConverter.ToInt64(header,12);double center=BitConverter.ToDouble(header,20),rate=BitConverter.ToDouble(header,28);
                if(count<=0 || count>262144 || (flags&~7)!=0 || !double.IsFinite(center) || !double.IsFinite(rate) || center<=0 || rate<=0 || rate>61.44e6)
                    throw new InvalidDataException("invalid_iq_configuration");
                byte[] payload=new byte[count*(floating?8:4)];stream.ReadExactly(payload);
                bool burst=(flags&1)!=0;
                if(floating && (flags&4)!=0)throw new InvalidDataException("float_IQ_cannot_use_RTL_scale");
                int n=Flag<int>("Max_BufferSize");
                if(!Flag<bool>("UnlimitedAverage") && (long)n*Flag<int>("Average")*8>128L*1024*1024)throw new InvalidDataException("plugin_history_over_128MiB");
                if(burst && ((!floating && count!=8192) || n>count || count%n!=0))throw new InvalidDataException("FFT_must_fit_inside_one_independent_capture");
                bool rtl=(flags&4)!=0;
                if(epoch!=lastEpoch || Control.Center!=(long)center || Control.Rate!=rate || lastFloatingFormat!=floating || lastBurst!=burst || lastRtl!=rtl){
                    var context=captureContext;
                    OnUi(()=>{Control.Configure((long)center,rate,true);Processor.Reset();
                        Processor.SetCheckpointInput(epoch,floating?"rsa_float32":burst?"independent_int16":rtl?"rtl_int16":"rsp1_int16",
                            floating?1d:rtl?32512d:32768d,context?.Epoch==epoch?context.Config:null);
                        SetFlag("background_recorded",false);SetFlag("background_recording",false);});lastEpoch=epoch;lastFloatingFormat=floating;lastBurst=burst;lastRtl=rtl;
                }
                else if((flags&2)!=0)
                {
                    OnUi(()=>{
                        // Independent captures never share an FFT across a missing block.
                        if(burst || Flag<bool>("UnlimitedAverage"))Processor.DiscardIncompleteInput();
                        else {Processor.Reset();SetFlag("background_recorded",false);SetFlag("background_recording",false);}
                    });
                }
                if(floating)FeedFloat(payload,count);
                else Feed(payload,count,(flags&4)!=0?32512f:32768f);
                Interlocked.Increment(ref streamFrames);if(burst)Interlocked.Increment(ref burstBlocks);
                lastError=floating?"RSA float32 原始 IQ；独立记录，块间时间不计曝光":burst?"AD9361 独立捕获块；块间时间不计入有效曝光":"App 原始 IQ";
                Reply(stream,new{ok=true,processed_ffts=Processor.ProcessedFfts,dropped_samples=Processor.DroppedSamples});
            }
        }catch(Exception ex){
            lastError=ex.GetBaseException().Message;
            Console.Error.WriteLine($"{DateTime.UtcNow:O} {(streaming?"stream":"request")}: {lastError}");
            try{Reply(client.GetStream(),new{ok=false,error=lastError});}catch(IOException){}catch(SocketException){}catch(InvalidOperationException){}
        }
        finally{
            if(streaming){Interlocked.Exchange(ref activeStream,0);try{BeginInvoke(()=>Control.Configure(Control.Center,Control.Rate,false));}catch(InvalidOperationException){}}
            lock(clients)clients.Remove(client);client.Dispose();
        }
    }
    public unsafe void Feed(byte[] payload,int count,float scale)
    {
        var words=MemoryMarshal.Cast<byte,short>(payload);var samples=new Complex[count];
        for(int i=0;i<count;i++){samples[i].Real=words[2*i]/scale;samples[i].Imag=words[2*i+1]/scale;}
        fixed(Complex* p=samples)Processor.Process(p,count);
    }
    public unsafe void FeedFloat(byte[] payload,int count)
    {
        var words=MemoryMarshal.Cast<byte,float>(payload);var samples=new Complex[count];
        for(int i=0;i<count;i++){
            if(!float.IsFinite(words[2*i]) || !float.IsFinite(words[2*i+1]))throw new InvalidDataException("nonfinite_float_IQ");
            samples[i].Real=words[2*i];samples[i].Imag=words[2*i+1];
        }
        fixed(Complex* p=samples)Processor.Process(p,count);
    }
}

internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
        string Arg(string name)=>args[Array.IndexOf(args,name)+1];
        ApplicationConfiguration.Initialize();
        string? report=Array.IndexOf(args,"--selftest")>=0?Arg("--selftest"):null;
        string? archive=Array.IndexOf(args,"--archive")>=0?Arg("--archive"):null;
        using var host=new PluginHost(Arg("--settings"),Arg("--ready"),Arg("--token"),report!=null || args.Contains("--hidden"),archive);
        bool success=false;
        if(report!=null)host.Shown+=async(_,_)=>{
            try{
                await Task.Delay(1000);
                if(host.OriginalSpectrum?.GetType()!=typeof(IFAverageWindow))throw new Exception("Original plugin window not mounted");
                ((ComboBox)host.OriginalControls.Controls.Find("comboBox2",true).Single()).SelectedItem="1";
                ((TrackBar)host.OriginalControls.Controls.Find("trackBarAverage",true).Single()).Value=2;
                host.Control.Configure(1420200000,2048000,true);host.Processor.ClearBuffers();
                const int n=8192,bin=37;
                foreach(double amplitude in new[]{.01,.02,.03}){
                    var words=new short[2*n];for(int i=0;i<n;i++){words[2*i]=(short)Math.Round(32768*amplitude*Math.Cos(2*Math.PI*bin*i/n));words[2*i+1]=(short)Math.Round(32768*amplitude*Math.Sin(2*Math.PI*bin*i/n));}
                    host.Feed(MemoryMarshal.AsBytes(words.AsSpan()).ToArray(),n,32768f);
                }
                for(int retry=0;retry<100 && host.Processor.ProcessedFfts<3;retry++)await Task.Delay(20);
                var average=host.Processor.CopyAverageSpectrum();int peak=Array.IndexOf(average,average.Max());
                bool unlimited=PluginHost.Flag<bool>("UnlimitedAverage");
                double expected=(unlimited?Math.Sqrt((.01*.01+.02*.02+.03*.03)/3):.025)*Math.Sqrt(n);
                if(host.Processor.ProcessedFfts!=3 || peak!=n/2+bin || Math.Abs(average[peak]-expected)>.001)throw new Exception("Actual plugin FFT/average failed");
                if(unlimited)((Button)host.OriginalControls.Controls.Find("buttonStopUnlimited",true).Single()).PerformClick();
                await Task.Delay(300);
                using(var bitmap=new Bitmap(host.Width,host.Height)){
                    host.DrawToBitmap(bitmap,new Rectangle(0,0,host.Width,host.Height));
                    bitmap.Save(report+".png");
                }
                File.WriteAllText(report,JsonSerializer.Serialize(new{ok=true,plugin=typeof(IFProcessor).Assembly.Location,
                    sha256=Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(typeof(IFProcessor).Assembly.Location))),
                    controls_type=host.OriginalControls.GetType().FullName,spectrum_type=host.OriginalSpectrum.GetType().FullName,
                    processed_ffts=host.Processor.ProcessedFfts,peak_bin=peak,amplitude=average[peak],
                    unlimited_average=unlimited,unlimited_stopped=host.Processor.UnlimitedStopped,device_test="not_run"}));success=true;
            }catch(Exception ex){File.WriteAllText(report,JsonSerializer.Serialize(new{ok=false,error=ex.ToString()}));}
            finally{host.Close();}
        };
        Application.Run(host);return report==null || success?0:1;
    }
}
